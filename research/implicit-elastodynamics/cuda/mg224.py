"""Iteration 224 (from mg223): rediscretised 2h operator (the res-16 model at the restricted deformation, contact by
Galerkin restriction) against the Galerkin 2h operator, in the projected PCG at landing states.

Iteration 223: the two-level and three-level per-piece preconditioners on landing Newton systems with contact,
in the projected PCG onto the working set's null space (Pi M Pi), against projected block-Jacobi.

States: the gyroid at h = 1/32 (moment-fitted quadrature p = 3, as the timed device runs), run with the device solver
to the start of step 6 (state A) and to the end of step 6 (state B). At each state the reference Problem gives the
Newton matrix (elastic, mass, contact Hessians) and the active set; A is the constraint matrix of that set.
"""
import json, math, sys, time
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import contact_study as cs
from compress import compress
import jax, jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from diff_vbd.solver.implicit.grid import build_trilinear
from diff_vbd.solver.implicit.newton import Problem, NewtonOptions
from diff_vbd.solver.implicit.contact import Colliders, SurfaceContact
from diff_vbd.solver.implicit.surface import guard_points, surface_samples
from diff_vbd.solver.implicit.gpu_device import make_device_problem

res = 32
sc = cs.scene("gyroid"); d_hat, eps_v, kappa_a = cs.constants(sc)
h = float(sc["size"][0]) / res
depth = 2 if sc["subcell"] is None else max(0, int(round(math.log2(sc["subcell"] * h))))
model = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], h, depth=depth, split_pieces=sc["split"])
samples = surface_samples(sc["phi"], model, sc["lo"], h, h / 4)
guards = guard_points(sc["phi"], model, sc["lo"], h, depth=2)
contact = SurfaceContact(samples, Colliders.make(sc["colliders"]), d_hat=d_hat, kappa_area=kappa_a, guards=guards,
                         friction=cs.MU_F, eps_v=eps_v, separation=1e-4 * d_hat)
cm, _ = compress(model, 3)
N = cm.num_nodes; n3 = 3 * N; fixed = np.zeros(N, bool)
dev = make_device_problem()(cm, cs.MATERIAL, (0, 0, cs.G), fixed=fixed, dt=cs.DT, contact=contact)
ref = Problem(cm, cs.MATERIAL, (0, 0, cs.G), fixed=fixed, dt=cs.DT, contact=contact)
opts = NewtonOptions(tol=1e-8, max_newton=500, cg_max=10000)
u, v = np.zeros((N, 3)), np.zeros((N, 3))
states = {}
for step in range(7):
    if step == 6:
        states["A"] = (u.copy(), u + cs.DT * v, u.copy())
    rep = dev.solve(u, u + cs.DT * v, opts, warm_up=(step == 0), u_prev=u)
    u_new = rep.u
    if step == 6:
        states["B"] = (np.asarray(u_new), u + cs.DT * v, u.copy())
    v, u = (np.asarray(u_new) - u) / cs.DT, np.asarray(u_new)
    print(json.dumps(dict(stage="step", step=step, newton=rep.newton_iterations, active=int(rep.active))), flush=True)

# ---- fine Newton matrix: elements (distinct point_nodes rows) + contact samples
pn = np.asarray(cm.point_nodes); Q, K = pn.shape
elem_rows, elem_of = np.unique(pn, axis=0, return_inverse=True); elem_of = elem_of.reshape(-1); E = elem_rows.shape[0]
dB, B, wm = jnp.asarray(cm.grad_basis), jnp.asarray(cm.basis), ref._wm
dofs_e = (elem_rows[:, :, None] * 3 + np.arange(3)).reshape(E, K * 3)

def newton_matrix(u_, up_):
    (c, hc), dinv = ref.hessian_data(jnp.asarray(u_), jnp.asarray(up_))
    acc = jnp.zeros((E, K, 3, K, 3))
    for s0 in range(0, Q, 65536):
        sl = slice(s0, min(s0 + 65536, Q))
        ke = jnp.einsum("qkj,qijml,qnl->qkinm", dB[sl], c[sl].reshape(-1, 3, 3, 3, 3), dB[sl])
        me = (wm[sl] / cs.DT**2)[:, None, None] * B[sl][:, :, None] * B[sl][:, None, :]
        acc = acc.at[jnp.asarray(elem_of[sl])].add(ke + me[:, :, None, :, None] * jnp.eye(3)[None, None, :, None, :])
    acc = np.asarray(acc).reshape(E, K * 3, K * 3)
    r = np.repeat(dofs_e[:, :, None], K * 3, 2).reshape(-1); cc = np.repeat(dofs_e[:, None, :], K * 3, 1).reshape(-1)
    H = sp.csr_matrix((acc.reshape(-1), (r, cc)), shape=(n3, n3))
    nodes = np.asarray(ref._cdev["nodes"]); basis = np.asarray(ref._cdev["basis"]); hc = np.asarray(hc)
    Sn, Kc = nodes.shape
    blk = basis[:, :, None, None, None] * basis[:, None, :, None, None] * hc[:, None, None]  # (S,K,K,3,3)
    sd = (nodes[:, :, None] * 3 + np.arange(3)).reshape(Sn, Kc * 3)
    blk = blk.transpose(0, 1, 3, 2, 4).reshape(Sn, Kc * 3, Kc * 3)
    r = np.repeat(sd[:, :, None], Kc * 3, 2).reshape(-1); cc = np.repeat(sd[:, None, :], Kc * 3, 1).reshape(-1)
    Hc = sp.csr_matrix((blk.reshape(-1), (r, cc)), shape=(n3, n3)); Hc.sum_duplicates()
    H = (H + Hc).tocsr(); H.sum_duplicates()
    vv = np.random.default_rng(0).standard_normal((N, 3))
    err = float(np.abs(H @ vv.reshape(-1) - np.asarray(ref.hvp((c, hc), jnp.asarray(vv))).reshape(-1)).max()
                / np.abs(np.asarray(ref.hvp((c, hc), jnp.asarray(vv)))).max())
    return H, Hc, np.asarray(dinv), err

# ---- per-piece coarse transfer at factor f (cells of f*h), fine -> coarse nodes
lo = np.asarray(sc["lo"], float); rest = np.asarray(cm.rest)
emin = np.floor((rest[elem_rows].min(axis=1) - lo) / h + 0.5).astype(np.int64)
inc = sp.csr_matrix((np.ones(E * K), (np.repeat(np.arange(E), K), elem_rows.reshape(-1))), shape=(E, N))
adj = (inc @ inc.T).tocoo()
node_elem = np.full(N, -1); node_elem[elem_rows.reshape(-1)] = np.repeat(np.arange(E), K)
corners = np.array([[a, b, c_] for a in (0, 1) for b in (0, 1) for c_ in (0, 1)])

def transfer(f):
    ccell = emin // f
    ckey = ccell[:, 0] * 1_000_000 + ccell[:, 1] * 1000 + ccell[:, 2]
    same = ckey[adj.row] == ckey[adj.col]
    ncomp, comp = connected_components(sp.csr_matrix((np.ones(same.sum()), (adj.row[same], adj.col[same])), shape=(E, E)), directed=False)
    comp_cell = np.zeros((ncomp, 3), np.int64); comp_cell[comp] = ccell
    cand = (comp_cell[:, None, :] + corners[None]).reshape(-1, 3)
    nkey = cand[:, 0] * 1_000_000 + cand[:, 1] * 1000 + cand[:, 2]
    cnodes = sp.csr_matrix((np.ones(E * K), (np.repeat(comp, K), elem_rows.reshape(-1))), shape=(ncomp, N))
    share = (cnodes @ cnodes.T).tocoo()
    lookup = {(int(i // 8), int(nkey[i])): i for i in range(len(nkey))}
    pr, pc = [], []
    for a, b in zip(share.row, share.col):
        if a >= b: continue
        for kk in set(nkey[a * 8:(a + 1) * 8]) & set(nkey[b * 8:(b + 1) * 8]):
            pr.append(lookup[(a, kk)]); pc.append(lookup[(b, kk)])
    nc, cdof = connected_components(sp.csr_matrix((np.ones(len(pr)), (pr, pc)), shape=(len(nkey),) * 2), directed=False)
    xi_all = (rest - lo) / (f * h)
    rr, cc, vv = [], [], []
    for i in range(N):
        e = node_elem[i]; k = comp[e]; xi = xi_all[i] - ccell[e]
        for j, off in enumerate(corners):
            w = np.prod(np.where(off == 1, xi, 1 - xi))
            if abs(w) > 1e-14: rr.append(i); cc.append(cdof[k * 8 + j]); vv.append(w)
    Pn = sp.csr_matrix((vv, (rr, cc)), shape=(N, nc))
    transfer.last = (comp, ccell, cdof)
    return sp.kron(Pn, sp.identity(3), format="csr"), int(nc)

P2, nc2 = transfer(2); comp2, ccell2, cdof2 = transfer.last; P4, nc4 = transfer(4)
# 2h -> 4h by least squares (exact when the per-piece spaces nest)
G2 = (P2.T @ P2).tocsc(); P24 = sp.csr_matrix(spla.splu(G2).solve((P2.T @ P4).toarray()))
P24.data[np.abs(P24.data) < 1e-12] = 0; P24.eliminate_zeros()
nest_err = float(abs(P2 @ P24 - P4).max())
print(json.dumps(dict(stage="transfer", coarse2_nodes=nc2, coarse4_nodes=nc4, nest_err=nest_err)), flush=True)

# ---- res-16 model and the map from its nodes to the per-piece 2h dofs
m16 = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], 2 * h, depth=depth + 1 if sc["subcell"] is not None else depth,
                      split_pieces=sc["split"])
c16, _ = compress(m16, 3); N16 = c16.num_nodes
from scipy.spatial import cKDTree
fq = np.asarray(cm.points); fq_comp = comp2[elem_of]
tree = cKDTree(fq)
pn16 = np.asarray(c16.point_nodes); _, near = tree.query(np.asarray(c16.points))
el16, el16_of = np.unique(pn16, axis=0, return_inverse=True); el16_of = el16_of.reshape(-1)
votes = {}
for q, e in enumerate(el16_of): votes.setdefault(int(e), []).append(int(fq_comp[near[q]]))
rest16 = np.asarray(c16.rest); map16 = np.full(N16, -1); bad = 0
for e, vs in votes.items():
    k = np.bincount(vs).argmax(); bad += int(np.bincount(vs).max() != len(vs))
    for n in el16[e]:
        ijk = np.rint((rest16[n] - lo) / (2 * h)).astype(int) - ccell2[np.flatnonzero(comp2 == k)[0]]
        j = int(np.flatnonzero((corners == ijk).all(1))[0]); c_ = cdof2[k * 8 + j]
        if map16[n] not in (-1, c_): bad += 1000000
        map16[n] = c_
print(json.dumps(dict(stage="map16", n16=N16, nc2=nc2, unmapped=int((map16 < 0).sum()),
                      distinct=int(len(np.unique(map16))), mixed_votes=bad)), flush=True)
R16 = sp.kron(sp.csr_matrix((np.ones(N16), (np.arange(N16), map16)), shape=(N16, nc2)), sp.identity(3), format="csr")
ref16 = Problem(c16, cs.MATERIAL, (0, 0, cs.G), fixed=np.zeros(N16, bool), dt=cs.DT)
pn16e = el16; K16 = pn16e.shape[1]; E16 = el16.shape[0]
dofs16 = (pn16e[:, :, None] * 3 + np.arange(3)).reshape(E16, K16 * 3)
def coarse_matrix(u_, up_):
    uc = spla.splu((P2.T @ P2).tocsc()).solve(P2.T @ u_.reshape(-1))  # least-squares restriction
    u16 = (R16 @ uc).reshape(N16, 3)
    (c, hc), _ = ref16.hessian_data(jnp.asarray(u16), jnp.asarray(u16))
    dB16, B16, wm16 = jnp.asarray(c16.grad_basis), jnp.asarray(c16.basis), ref16._wm
    ke = jnp.einsum("qkj,qijml,qnl->qkinm", dB16, c.reshape(-1, 3, 3, 3, 3), dB16)
    me = (wm16 / cs.DT**2)[:, None, None] * B16[:, :, None] * B16[:, None, :]
    acc = jnp.zeros((E16, K16, 3, K16, 3)).at[jnp.asarray(el16_of)].add(ke + me[:, :, None, :, None] * jnp.eye(3)[None, None, :, None, :])
    acc = np.asarray(acc).reshape(E16, K16 * 3, K16 * 3)
    r = np.repeat(dofs16[:, :, None], K16 * 3, 2).reshape(-1); cc = np.repeat(dofs16[:, None, :], K16 * 3, 1).reshape(-1)
    H16 = sp.csr_matrix((acc.reshape(-1), (r, cc)), shape=(3 * N16, 3 * N16)); H16.sum_duplicates()
    return (R16.T @ H16 @ R16).tocsc()

def pcg(H, prec, b, rtol, proj, maxit=20000):
    x = np.zeros_like(b); r = proj(b); z = proj(prec(r)); p = z.copy(); rz = r @ z; bn = np.linalg.norm(r)
    for k in range(maxit):
        if np.linalg.norm(r) <= rtol * bn: return k
        ap = proj(H @ p); a = rz / (p @ ap); x += a * p; r -= a * ap
        z = proj(prec(r)); rz2 = r @ z; p = z + (rz2 / rz) * p; rz = rz2
    return maxit

out = []
for name, (u_, ut_, up_) in states.items():
    H, Hc, Dinv, herr = newton_matrix(u_, up_)
    g = np.asarray(ref.gradient(jnp.asarray(u_), jnp.asarray(ut_), jnp.asarray(up_))).reshape(-1)
    pairs, normals = ref._active_set(jnp.asarray(u_), g.reshape(N, 3))[:2]
    pairs = np.asarray(pairs)
    if len(pairs):
        idx, qpad, _ = ref._projector(pairs, np.asarray(normals))
        idx = np.asarray(idx); qpad = np.asarray(qpad); t = int(np.count_nonzero(np.abs(qpad).sum(1)))
        keepc = np.abs(qpad).sum(0) > 0; qm = qpad[:, keepc]
        def proj(x, idx=idx, qm=qm):
            y = x.copy(); y[idx] -= qm @ (qm.T @ x[idx]); return y
        rank = int(qm.shape[1])
    else:
        proj = lambda x: x; rank = 0
    A2 = (P2.T @ H @ P2).tocsc(); lu2 = spla.splu(A2)
    A4 = (P24.T @ A2 @ P24).tocsc(); lu4 = spla.splu(A4)
    A2r = (coarse_matrix(u_, up_) + P2.T @ Hc @ P2).tocsc(); lu2r = spla.splu(A2r)
    A4r = (P24.T @ A2r @ P24).tocsc(); lu4r = spla.splu(A4r)
    rel_diff = float(abs(A2r - A2).max() / abs(A2).max())
    def bj(r): return np.einsum("nij,nj->ni", Dinv, r.reshape(N, 3)).reshape(-1)
    om = 0.6
    def v2(r):  # V(1,1), exact coarse solve on 2h
        x = om * bj(r); x = x + P2 @ lu2.solve(P2.T @ (r - H @ x)); return x + om * bj(r - H @ x)
    D2inv = 1.0 / A2.diagonal()
    def coarse3(rc):  # V(1,1) on 2h with an exact 4h solve: Jacobi smoothing on A2
        y = om * D2inv * rc; y = y + P24 @ lu4.solve(P24.T @ (rc - A2 @ y)); return y + om * D2inv * (rc - A2 @ y)
    def v3(r):
        x = om * bj(r); x = x + P2 @ coarse3(P2.T @ (r - H @ x)); return x + om * bj(r - H @ x)
    def v2r(r):
        x = om * bj(r); x = x + P2 @ lu2r.solve(P2.T @ (r - H @ x)); return x + om * bj(r - H @ x)
    D2rinv = 1.0 / A2r.diagonal()
    def coarse3r(rc):
        y = om * D2rinv * rc; y = y + P24 @ lu4r.solve(P24.T @ (rc - A2r @ y)); return y + om * D2rinv * (rc - A2r @ y)
    def v3r(r):
        x = om * bj(r); x = x + P2 @ coarse3r(P2.T @ (r - H @ x)); return x + om * bj(r - H @ x)
    row = dict(stage="pcg", state=name, active=len(pairs), rank=rank, hvp_rel_err=herr, a2_rel_diff=rel_diff)
    b = -g
    for rtol in (0.5, 1e-2):
        for pname, prec in (("bj", bj), ("v2", v2), ("v3", v3), ("v2r", v2r), ("v3r", v3r)):
            row[f"{pname}_{rtol:g}"] = pcg(H, prec, b, rtol, proj)
    print(json.dumps(row), flush=True)
