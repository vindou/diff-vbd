"""Iteration 229: device cost of one V-cycle application, its per-Newton-iteration setup, and the block-Jacobi PCG
iteration, at landing states of gyroid 1/32 (q configuration: V-cycle + restoration). JIT-compiled, timed after warm-up
with block_until_ready, median of repeats."""
import json, math, os, sys, time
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
op = prob.gpu
opts = NewtonOptions(tol=1e-8, max_newton=500, cg_max=10000)


def timeit(f, reps=30):
    jax.block_until_ready(f())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); jax.block_until_ready(f()); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


u, v = np.zeros((cm.num_nodes, 3)), np.zeros((cm.num_nodes, 3))
setup_j = jax.jit(setup)
REPS = 50
# REPS applications chained inside one jit, so the per-call dispatch is amortised (each depends on the previous)
apply_j = jax.jit(lambda data, vals, dinv, r: jax.lax.fori_loop(0, REPS, lambda i, x: 1e-3 * apply(data, vals, dinv, x) + r, r))
mv_j = jax.jit(lambda vals, r: jax.lax.fori_loop(0, REPS, lambda i, x: 1e-3 * op.matvec(vals, x) + r, r))
pcg_j = jax.jit(lambda vals, jinv, b: op.pcg(vals, jinv, b, 0.0, 200))
for step in range(8):
    up = u.copy()
    if step in (5, 6, 7):
        uj, upj = jnp.asarray(u), jnp.asarray(up)
        vals, dinv = prob._hessian_data(uj, upj)
        data = setup_j(uj, upj)
        r = jnp.asarray(np.random.default_rng(step).standard_normal(u.shape))
        t_setup = timeit(lambda: setup_j(uj, upj))
        t_apply = timeit(lambda: apply_j(data, vals, dinv, r), 10) / REPS
        t_mv = timeit(lambda: mv_j(vals, r), 10) / REPS
        t_pcg = timeit(lambda: pcg_j(vals, dinv, r), 10)
        k = int(pcg_j(vals, dinv, r)[1])
        vals2, jinv2, l4 = data
        n4 = l4.shape[0]
        b4 = jnp.asarray(np.random.default_rng(1).standard_normal(n4))
        def tri2(x):
            y = jax.scipy.linalg.solve_triangular(l4, x, lower=True)
            return jax.scipy.linalg.solve_triangular(l4.T, y, lower=False)
        def chain(f):
            return jax.jit(lambda x: jax.lax.fori_loop(0, REPS, lambda i, y: 1e-3 * f(y) + x, x))
        tri_c = chain(tri2)
        mv2_c = chain(lambda y: setup.coarse_op.matvec(vals2, y))
        r2 = jnp.asarray(np.random.default_rng(2).standard_normal((int(jinv2.shape[0]), 3)))
        t_tri = timeit(lambda: tri_c(b4), 10) / REPS
        t_mv2 = timeit(lambda: mv2_c(r2), 10) / REPS
        a4m = l4 @ l4.T
        chol_j = jax.jit(jnp.linalg.cholesky)
        t_chol = timeit(lambda: chol_j(a4m), 5)
        extra = dict(dense4_two_trsv_us=1e6 * t_tri, coarse_matvec_us=1e6 * t_mv2, n4_dofs=int(n4), dense_chol_ms=1e3 * t_chol)
        print(json.dumps(dict(res=res, state=f"start of step {step}", setup_ms=1e3 * t_setup, vcycle_us=1e6 * t_apply,
                              matvec_us=1e6 * t_mv, bj_pcg_iter_us=1e6 * t_pcg / max(k, 1), bj_iters=k, **extra)), flush=True)
    rep = prob.solve(u, u + cs.DT * v, opts, warm_up=(step == 0), u_prev=u)
    v, u = (np.asarray(rep.u) - u) / cs.DT, np.asarray(rep.u)
