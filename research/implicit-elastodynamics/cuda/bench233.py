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
import diff_vbd.solver.implicit.multigrid as mgmod
mgmod.LEVELS = 7 - mgmod.LEVELS
setup_g, apply_g = mgmod.make_device_vcycle(prob.gpu, c2, sc["lo"], h, prob.material, np.asarray(prob.gravity), prob.dt, prob.contact)
mgmod.LEVELS = 7 - mgmod.LEVELS
assert mgmod.LEVELS == 3, "run with the default so apply is 3-level and apply_g is 4-level"
op = prob.gpu
opts = NewtonOptions(tol=1e-8, max_newton=500, cg_max=10000)


def timeit(f, reps=30):
    jax.block_until_ready(f())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); jax.block_until_ready(f()); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


u, v = np.zeros((cm.num_nodes, 3)), np.zeros((cm.num_nodes, 3))
REPS = 50
chainv = lambda ap: jax.jit(lambda data, vals, dinv, r: jax.lax.fori_loop(0, REPS, lambda i, x: 1e-3 * ap(data, vals, dinv, x) + r, r))
apply_s, apply_gj = chainv(apply), chainv(apply_g)
setup_s, setup_gj = jax.jit(setup), jax.jit(setup_g)
one_s, one_g = jax.jit(apply), jax.jit(apply_g)
for step in range(8):
    up = u.copy()
    if step in (5, 6, 7):
        uj, upj = jnp.asarray(u), jnp.asarray(up)
        vals, dinv = prob._hessian_data(uj, upj)
        ds, dg = setup_s(uj, upj), setup_gj(uj, upj)
        r = jnp.asarray(np.random.default_rng(step).standard_normal(u.shape))
        xs, xg = np.asarray(one_s(ds, vals, dinv, r)), np.asarray(one_g(dg, vals, dinv, r))
        rel = float(np.linalg.norm(xs - xg) / np.linalg.norm(xs))
        setup_rel = float(np.max(np.abs(np.asarray(ds[0]) - np.asarray(dg[0]))) / np.max(np.abs(np.asarray(ds[0]))))
        # preconditioned residual reduction: PCG iterations to rtol 1e-6 with each V-cycle (plain, unprojected)
        def pcg_count(ap, data, rtol=1e-6, maxit=2000):
            mv = lambda x: op.matvec(vals, x)
            @jax.jit
            def run(b):
                def cond(st): return (st[4] > rtol * rtol * st[5]) & (st[6] < maxit)
                def body(st):
                    x, rr, p, z_r, rn, bn, k = st
                    q = mv(p); a = z_r / jnp.vdot(p, q)
                    x = x + a * p; rr = rr - a * q
                    z = ap(data, vals, dinv, rr); zr2 = jnp.vdot(z, rr)
                    return x, rr, z + (zr2 / z_r) * p, zr2, jnp.vdot(rr, rr), bn, k + 1
                z = ap(data, vals, dinv, b)
                st = (jnp.zeros_like(b), b, z, jnp.vdot(z, b), jnp.vdot(b, b), jnp.vdot(b, b), 0)
                return jax.lax.while_loop(cond, body, st)[6]
            return int(run(r))
        k3, k4 = pcg_count(apply, ds), pcg_count(apply_g, dg)
        t_s = timeit(lambda: apply_s(ds, vals, dinv, r), 10) / REPS
        t_g = timeit(lambda: apply_gj(dg, vals, dinv, r), 10) / REPS
        ts_s = timeit(lambda: setup_s(uj, upj), 10)
        ts_g = timeit(lambda: setup_gj(uj, upj), 10)
        print(json.dumps(dict(res=res, state=f"start of step {step}", vcycle_l3_us=1e6 * t_s, vcycle_l4_us=1e6 * t_g,
                              setup_l3_ms=1e3 * ts_s, setup_l4_ms=1e3 * ts_g, apply_rel_diff=rel, vals2_rel_diff=setup_rel, pcg_iters_l3=k3, pcg_iters_l4=k4)), flush=True)
    rep = prob.solve(u, u + cs.DT * v, opts, warm_up=(step == 0), u_prev=u)
    v, u = (np.asarray(rep.u) - u) / cs.DT, np.asarray(rep.u)
