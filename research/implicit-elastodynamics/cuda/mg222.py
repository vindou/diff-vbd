"""Iteration 222: two-level geometric preconditioning on the trilinear Newton matrix (offline, CPU solves).

Fine: the gyroid model at h (split pieces, duplicated nodes). Coarse: trilinear on 2h, defined per piece: in each coarse
cell, the fine elements (cell pieces: distinct point_nodes rows) connected through shared fine nodes form components;
each (coarse corner, component) is a coarse dof, merged across coarse cells when the components share a fine node.
P maps coarse to fine by the coarse trilinear basis at the fine node's rest position. Duplicated fine nodes of
different pieces therefore never share a coarse dof unless their pieces are connected within a coarse cell.
Compares PCG iteration counts: block-Jacobi, additive two-level, symmetric multiplicative two-level (V(1,1)).
"""
import json, math, sys, time
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
import contact_study as cs
import jax, jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from diff_vbd.solver.implicit.grid import build_trilinear
from diff_vbd.solver.implicit.newton import Problem

res = int(sys.argv[1]) if len(sys.argv) > 1 else 32
sc = cs.scene("gyroid")
h = float(sc["size"][0]) / res
depth = 2 if sc["subcell"] is None else max(0, int(round(math.log2(sc["subcell"] * h))))
t0 = time.perf_counter()
model = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], h, depth=depth, split_pieces=sc["split"])
N = model.num_nodes; n3 = 3 * N
pn = np.asarray(model.point_nodes); Q = pn.shape[0]
print(json.dumps(dict(stage="model", nodes=N, points=Q, s=time.perf_counter() - t0)), flush=True)

# ---- fine Hessian at rest (elastic, PSD-projected, + mass / dt^2), assembled per element (unique point_nodes rows)
prob = Problem(model, cs.MATERIAL, (0, 0, cs.G), fixed=np.zeros(N, bool), dt=cs.DT)
(c, _), dinv = prob.hessian_data(jnp.zeros((N, 3)))
elem_rows, elem_of = np.unique(pn, axis=0, return_inverse=True); elem_of = elem_of.reshape(-1); E = elem_rows.shape[0]
dB = jnp.asarray(model.grad_basis); B = jnp.asarray(model.basis)
wm = jnp.asarray(model.mass_weight) * float(cs.MATERIAL.density) if hasattr(cs.MATERIAL, "density") else None
wm = prob._wm
K = pn.shape[1]
acc = jnp.zeros((E, K, 3, K, 3))
chunk = 65536
for s0 in range(0, Q, chunk):
    sl = slice(s0, min(s0 + chunk, Q))
    c4 = c[sl].reshape(-1, 3, 3, 3, 3)
    ke = jnp.einsum("qkj,qijml,qnl->qkinm", dB[sl], c4, dB[sl])           # (q, k, i, n, m)
    me = (wm[sl] / cs.DT**2)[:, None, None] * B[sl][:, :, None] * B[sl][:, None, :]  # (q, k, n)
    ke = ke + me[:, :, None, :, None] * jnp.eye(3)[None, None, :, None, :]
    acc = acc.at[jnp.asarray(elem_of[sl])].add(ke)
acc = np.asarray(acc).reshape(E, K * 3, K * 3)
dofs = (elem_rows[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(E, K * 3)
rows = np.repeat(dofs[:, :, None], K * 3, axis=2).reshape(-1); cols = np.repeat(dofs[:, None, :], K * 3, axis=1).reshape(-1)
H = sp.csr_matrix((acc.reshape(-1), (rows, cols)), shape=(n3, n3)); H.sum_duplicates()
# check against the solver's own product
v = np.random.default_rng(0).standard_normal((N, 3))
hv = np.asarray(prob.hvp((c, None), jnp.asarray(v))).reshape(-1)
herr = float(np.abs(H @ v.reshape(-1) - hv).max() / np.abs(hv).max())
print(json.dumps(dict(stage="hessian", elements=E, nnz=int(H.nnz), hvp_rel_err=herr, s=time.perf_counter() - t0)), flush=True)

# ---- per-piece coarse space on 2h
lo = np.asarray(sc["lo"], float)
rest = np.asarray(model.rest)
emin = np.floor((rest[elem_rows].min(axis=1) - lo) / h + 0.5).astype(np.int64)   # fine cell index of each element
ccell = emin // 2                                                                 # coarse cell
# components of elements within each coarse cell, through shared fine nodes
from scipy.sparse.csgraph import connected_components
ckey = ccell[:, 0] * 1_000_000 + ccell[:, 1] * 1000 + ccell[:, 2]
order = np.argsort(ckey, kind="stable")
# element-node incidence restricted to same coarse cell: connect elements sharing a node AND a coarse cell
inc = sp.csr_matrix((np.ones(E * K), (np.repeat(np.arange(E), K), elem_rows.reshape(-1))), shape=(E, N))
adj = (inc @ inc.T).tocoo()
same = ckey[adj.row] == ckey[adj.col]
g = sp.csr_matrix((np.ones(same.sum()), (adj.row[same], adj.col[same])), shape=(E, E))
ncomp, comp = connected_components(g, directed=False)
# candidate coarse dofs: (component, corner 0..7); corner grid node = ccell + offset
corners = np.array([[a, b, c_] for a in (0, 1) for b in (0, 1) for c_ in (0, 1)])
comp_cell = np.zeros((ncomp, 3), np.int64); comp_cell[comp] = ccell
cand_node = (comp_cell[:, None, :] + corners[None]).reshape(-1, 3)              # (ncomp*8, 3) coarse grid node
cand_comp = np.repeat(np.arange(ncomp), 8)
# merge: candidates at the same coarse grid node whose components share a fine node
comp_nodes = sp.csr_matrix((np.ones(E * K), (np.repeat(comp, K), elem_rows.reshape(-1))), shape=(ncomp, N))
share = (comp_nodes @ comp_nodes.T).tocoo()
nkey = cand_node[:, 0] * 1_000_000 + cand_node[:, 1] * 1000 + cand_node[:, 2]
pairs_r, pairs_c = [], []
cand_index = {}
for i, kk in enumerate(nkey):
    cand_index.setdefault(kk, []).append(i)
lookup = {(int(cand_comp[i]), int(nkey[i])): i for i in range(len(nkey))}
for a, b in zip(share.row, share.col):
    if a >= b: continue
    # shared coarse grid nodes of the two components' cells
    na = set(nkey[a * 8:(a + 1) * 8]); nb = set(nkey[b * 8:(b + 1) * 8])
    for kk in na & nb:
        pairs_r.append(lookup[(a, kk)]); pairs_c.append(lookup[(b, kk)])
M = len(nkey)
mg = sp.csr_matrix((np.ones(len(pairs_r)), (pairs_r, pairs_c)), shape=(M, M))
nc, cdof = connected_components(mg, directed=False)
# P: fine node -> coarse dofs of the component of (one of) its elements
node_elem = np.full(N, -1); node_elem[elem_rows.reshape(-1)] = np.repeat(np.arange(E), K)
pr, pc, pv = [], [], []
xi_all = (rest - lo) / (2 * h)
for i in range(N):
    e = node_elem[i]; k = comp[e]; cc = ccell[e]
    xi = xi_all[i] - cc
    for j, off in enumerate(corners):
        w = np.prod(np.where(off == 1, xi, 1 - xi))
        if abs(w) > 1e-14:
            pr.append(i); pc.append(cdof[k * 8 + j]); pv.append(w)
Pn = sp.csr_matrix((pv, (pr, pc)), shape=(N, nc))
part = np.asarray(Pn.sum(axis=1)).reshape(-1)
P = sp.kron(Pn, sp.identity(3), format="csr")
Ac = (P.T @ H @ P).tocsc()
print(json.dumps(dict(stage="coarse", components=int(ncomp), coarse_nodes=int(nc), coarse_dofs=3 * int(nc),
                      partition_of_unity_err=float(np.abs(part - 1).max()), s=time.perf_counter() - t0)), flush=True)
lu = spla.splu(Ac)

# ---- preconditioners and PCG
Dinv = np.asarray(dinv)                       # (N, 3, 3) block-Jacobi inverse from the solver
def bj(r): return np.einsum("nij,nj->ni", Dinv, r.reshape(N, 3)).reshape(-1)
def coarse(r): return P @ lu.solve(P.T @ r)
def add2(r): return bj(r) + coarse(r)
omega = 0.6
def mult2(r):
    x = omega * bj(r)
    x = x + coarse(r - H @ x)
    return x + omega * bj(r - H @ x)

def pcg(prec, b, rtol, maxit=20000):
    x = np.zeros_like(b); r = b.copy(); z = prec(r); p = z.copy(); rz = r @ z; bn = np.linalg.norm(b)
    for k in range(maxit):
        if np.linalg.norm(r) <= rtol * bn: return x, k
        ap = H @ p; a = rz / (p @ ap); x += a * p; r -= a * ap
        z = prec(r); rz2 = r @ z; p = z + (rz2 / rz) * p; rz = rz2
    return x, maxit

rng = np.random.default_rng(1)
grav = np.asarray(prob._gradient(jnp.zeros((N, 3)), jnp.zeros((N, 3)), jnp.zeros((N, 3)))).reshape(-1) * -1.0
for name, b in (("gravity", grav), ("random", rng.standard_normal(n3))):
    for rtol in (0.5, 1e-2, 1e-6):
        row = dict(stage="pcg", rhs=name, rtol=rtol)
        for pname, prec in (("bj", bj), ("add2", add2), ("mult2", mult2)):
            t = time.perf_counter(); _, k = pcg(prec, b, rtol); row[pname] = k; row[pname + "_s"] = round(time.perf_counter() - t, 3)
        print(json.dumps(row), flush=True)
