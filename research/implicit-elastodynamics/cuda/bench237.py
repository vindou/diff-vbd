"""Iteration 237 (from bench236): the fused V-cycle PCG variants, selected by environment (DIFF_VBD_PCGP_GRP,
DIFF_VBD_PCGP_MG_SYNC5, DIFF_VBD_IMPLICIT_MG_INV32), against the JAX pcg_mg on the same coarse data; adds the setup time.

At the starts of steps 5-7 of the gyroid (same states as bench229/233), with the three-level V-cycle set up at u:
  * one iteration (maxiter 1): x1 = alpha P V P b, so the kernel's V-cycle is checked directly;
  * to rtol 1e-6, unprojected and projected on a random working set (T touched dofs, R orthonormal columns):
    iteration counts and the relative difference of the solutions;
  * per-iteration time at rtol 0 with a fixed iteration count: fused MG, JAX MG, and block-Jacobi tri_pcgp.
Prints one JSON line per state and a line with the GPU apps seen (timings are indicative unless gpu_apps is 0)."""
import json, math, os, subprocess, sys, time
os.environ.setdefault("DIFF_VBD_IMPLICIT_MG", "1"); os.environ.setdefault("DIFF_VBD_IMPLICIT_RESTORE", "1")
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import contact_study as cs
from compress import compress
import jax, jax.numpy as jnp
import numpy as np
from diff_vbd.solver.implicit.grid import build_trilinear
from diff_vbd.solver.implicit.newton import NewtonOptions
from diff_vbd.solver.implicit.contact import Colliders, SurfaceContact
from diff_vbd.solver.implicit.surface import guard_points, surface_samples
from diff_vbd.solver.implicit.gpu_device import make_device_problem

res = int(sys.argv[1]) if len(sys.argv) > 1 else 32
steps = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "5,6,7").split(",")]
sc = cs.scene("gyroid"); d_hat, eps_v, kappa_a = cs.constants(sc)
h = float(sc["size"][0]) / res
dep = lambda hh: 2 if sc["subcell"] is None else max(0, int(round(math.log2(sc["subcell"] * hh))))
model = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], h, depth=dep(h), split_pieces=sc["split"])
samples = surface_samples(sc["phi"], model, sc["lo"], h, h / 4)
guards = guard_points(sc["phi"], model, sc["lo"], h, depth=2)
contact = SurfaceContact(samples, Colliders.make(sc["colliders"]), d_hat=d_hat, kappa_area=kappa_a, guards=guards,
                         friction=cs.MU_F, eps_v=eps_v, separation=1e-4 * d_hat)
cm, _ = compress(model, 3)
m2 = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], 2 * h, depth=dep(2 * h), split_pieces=sc["split"])
c2, _ = compress(m2, 3)
prob = make_device_problem()(cm, cs.MATERIAL, (0, 0, cs.G), fixed=np.zeros(cm.num_nodes, bool), dt=cs.DT, contact=contact)
prob.enable_multigrid(c2, sc["lo"], h)
setup, apply = prob._mg_holder["setup"], prob._mg_holder["apply"]
assert hasattr(apply, "fused_args"), "three levels with the explicit inverse are needed"
op = prob.gpu
n = op.n
n3 = 3 * n
opts = NewtonOptions(tol=1e-8, max_newton=500, cg_max=10000)


def gpu_apps():
    """Compute apps on the GPU other than this process."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        return sum(1 for l in out.splitlines() if l.strip() and int(l) != os.getpid())
    except Exception:
        return -1


def timeit(f, reps=10):
    jax.block_until_ready(f())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); jax.block_until_ready(f()); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def make_project(idx, q, T):
    tmask = jnp.arange(idx.shape[0]) < T

    def project(x):
        xt = jnp.where(tmask, x.reshape(-1)[idx], 0.0)
        return x - jnp.zeros(n3).at[idx].add(jnp.where(tmask, q @ (q.T @ xt), 0.0)).reshape(n, 3)
    return project


def pcg_mg_jax(vals, mgd, dinv, b, rtol, project, maxiter):
    """gpu_device.pcg_mg, verbatim."""
    precond = lambda r: project(apply(mgd, vals, dinv, project(r)))
    r0 = project(b); z0 = precond(r0); bnorm = jnp.linalg.norm(r0)

    def cond(st):
        _, r, _, _, rz, k = st
        return (jnp.linalg.norm(r) > rtol * bnorm) & (k < maxiter) & (rz > 0)

    def body(st):
        x, r, z, p_, rz, k = st
        ap = project(op.matvec(vals, p_))
        pap = jnp.sum(p_ * ap)
        alpha = jnp.where(pap > 0, rz / jnp.where(pap > 0, pap, 1.0), 0.0)
        x = x + alpha * p_; r = r - alpha * ap
        z = precond(r)
        rz_new = jnp.where(pap > 0, jnp.sum(r * z), 0.0)
        beta = jnp.where(rz > 0, rz_new / jnp.where(rz > 0, rz, 1.0), 0.0)
        return x, r, z, z + beta * p_, rz_new, k + 1
    x, *_, k = jax.lax.while_loop(cond, body, (jnp.zeros_like(b), r0, z0, z0, jnp.sum(r0 * z0), jnp.int32(0)))
    return x, k


def fused(vals, mgd, dinv, b, rtol, idx, q, counts, maxiter):
    shapes = (jax.ShapeDtypeStruct((n, 3), jnp.float64), jax.ShapeDtypeStruct((1,), jnp.int32),
              jax.ShapeDtypeStruct((20 * n + 16 + 2 * q.shape[1],), jnp.float64),
              jax.ShapeDtypeStruct((6 * n + 12 * apply.sizes[1] + 6 * apply.sizes[2] + 64,), jnp.float64))
    x, k, _, mw = jax.ffi.ffi_call("tri_pcgp_mg", shapes)(
        jnp.reshape(rtol, (1,)).astype(jnp.float64), counts, b, vals, op.rowptr, op.cols, dinv, op.free, idx, q,
        *apply.fused_args(mgd), maxiter=np.int32(maxiter), omega=np.float64(apply.omega),
        n4=np.int32(apply.sizes[2]))
    return x, k[0], mw[-64:]


jfused = jax.jit(fused, static_argnums=(8,))
jsetup = jax.jit(setup)
rng = np.random.default_rng(0)
u, v = np.zeros((cm.num_nodes, 3)), np.zeros((cm.num_nodes, 3))
for step in range(max(steps) + 1):
    up = u.copy()
    if step in steps:
        uj, upj = jnp.asarray(u), jnp.asarray(up)
        vals, dinv = prob._hessian_data(uj, upj)
        mgd = jsetup(uj, upj)
        b = jnp.asarray(rng.standard_normal(u.shape))
        # a random working set: T touched dofs, R orthonormal columns, padded to (TP, RP)
        T, R, TP, RP = 256, 128, 512, 256
        idx_h = np.zeros(TP, np.int32); idx_h[:T] = np.sort(rng.choice(n3, T, replace=False))
        qh = np.zeros((TP, RP)); qh[:T, :R] = np.linalg.qr(rng.standard_normal((T, R)))[0]
        idx, q = jnp.asarray(idx_h), jnp.asarray(qh)
        cnt = jnp.asarray([T, R], jnp.int32)
        z_idx, z_q, z_cnt = jnp.zeros((1,), jnp.int32), jnp.zeros((1, 1)), jnp.zeros((2,), jnp.int32)
        proj = make_project(idx, q, T)
        ident = lambda x: x
        out = dict(res=res, state=f"start of step {step}", n=n, n2=apply.sizes[1], n4=apply.sizes[2])
        for name, (pi, pq, pc, pj) in dict(free=(z_idx, z_q, z_cnt, ident), projected=(idx, q, cnt, proj)).items():
            rt = jnp.float64(1e-6)
            x1f, _, _ = jfused(vals, mgd, dinv, b, rt, pi, pq, pc, 1)
            x1j, _ = jax.jit(lambda: pcg_mg_jax(vals, mgd, dinv, b, rt, pj, 1))()
            xf, kf, _ = jfused(vals, mgd, dinv, b, rt, pi, pq, pc, 2000)
            xj, kj = jax.jit(lambda: pcg_mg_jax(vals, mgd, dinv, b, rt, pj, 2000))()
            rel = lambda a_, b_: float(jnp.linalg.norm(a_ - b_) / jnp.linalg.norm(b_))
            # true residual of the fused solution on the constraint null space
            resid = float(jnp.linalg.norm(pj(op.matvec(vals, xf) - b)) / jnp.linalg.norm(pj(b)))
            cons = float(jnp.linalg.norm(xf - pj(xf)) / jnp.linalg.norm(xf))
            out[name] = dict(it1_rel=rel(x1f, x1j), iters_fused=int(kf), iters_jax=int(kj), sol_rel=rel(xf, xj),
                             resid_fused=resid, off_nullspace=cons)
        # per-iteration time: rtol 0, fixed count
        K = 100
        r0 = jnp.float64(0.0)
        tf = timeit(lambda: jfused(vals, mgd, dinv, b, r0, idx, q, cnt, K)[0])
        tj_f = jax.jit(lambda bb: pcg_mg_jax(vals, mgd, dinv, bb, r0, proj, K)[0])
        tj = timeit(lambda: tj_f(b))
        tb = timeit(lambda: prob._pcgp(vals, dinv, b, r0, idx, q, cnt, K)[0])
        kf_ = int(jfused(vals, mgd, dinv, b, r0, idx, q, cnt, K)[1])
        if os.environ.get("DIFF_VBD_PCGP_MG_PROF"):
            pr = np.asarray(jfused(vals, mgd, dinv, b, r0, idx, q, cnt, K)[2]).view(np.uint64)
            # slots accumulate over the K iterations and the initial V-cycle (vcycle slots: K + 1 cycles)
            out["phase_us_per_iter"] = {str(i): round(float(pr[i]) * 1e-3 / K, 2) for i in range(63) if pr[i]}
        out["setup_ms"] = 1e3 * timeit(lambda: jsetup(uj, upj))
        st2, st4, sti = (jax.jit(f) for f in setup.stages)
        v2_ = st2(uj, upj); a4_ = st4(v2_)
        out["setup_stage_ms"] = dict(op2h=1e3 * timeit(lambda: st2(uj, upj)), galerkin4h=1e3 * timeit(lambda: st4(v2_)),
                                     inverse=1e3 * timeit(lambda: sti(a4_)))
        # the 2h contact restriction both ways (module flag read at trace time): tri_ccontact against the JAX hessians
        import diff_vbd.solver.implicit.multigrid as mgmod
        keep = mgmod.CCONTACT
        res2 = {}
        for flag in (False, True):
            mgmod.CCONTACT = flag
            f2 = jax.jit(lambda a_, b_: setup.stages[0](a_, b_))
            res2[flag] = (np.asarray(f2(uj, upj)), 1e3 * timeit(lambda: f2(uj, upj)))
        mgmod.CCONTACT = keep
        out["op2h_ccontact"] = dict(rel_diff=float(np.max(np.abs(res2[True][0] - res2[False][0])) / np.max(np.abs(res2[False][0]))),
                                    jax_ms=res2[False][1], kernel_ms=res2[True][1])
        out["inv_dtype"] = str(mgd[2].dtype)
        out["variant"] = {k: os.environ.get(k, "") for k in ("DIFF_VBD_PCGP_GRP", "DIFF_VBD_PCGP_MG_SYNC5",
                                                             "DIFF_VBD_IMPLICIT_MG_INV32", "DIFF_VBD_PCGP_FULLAP")}
        out.update(iters_timed=kf_, fused_us_per_iter=1e6 * tf / K, jax_us_per_iter=1e6 * tj / K,
                   bj_pcgp_us_per_iter=1e6 * tb / K, gpu_apps=gpu_apps())
        print(json.dumps(out), flush=True)
    rep = prob.solve(u, u + cs.DT * v, opts, warm_up=(step == 0), u_prev=u)
    v, u = (np.asarray(rep.u) - u) / cs.DT, np.asarray(rep.u)
