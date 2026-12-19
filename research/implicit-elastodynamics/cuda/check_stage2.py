"""Stage 2 of the CUDA path: contact (samples against colliders) and the feasible step in tri.cu, checked against the
JAX reference (implicit.newton.Problem with SurfaceContact) on the P2 gyroid (plane) and bowl (sphere container).

Usage (linbox03): python check_stage2.py --cases gyroid:16 gyroid:32 bowl:16
"""
import argparse
import json
import math
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
import contact_study as cs  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from diff_vbd.solver.implicit.contact import Colliders, SurfaceContact  # noqa: E402
from diff_vbd.solver.implicit.grid import build_trilinear  # noqa: E402
from diff_vbd.solver.implicit.gpu import GpuOperator  # noqa: E402
from diff_vbd.solver.implicit.newton import Problem  # noqa: E402
from diff_vbd.solver.implicit.surface import guard_points, surface_samples  # noqa: E402


def timed(f, *args, reps=5):
    jax.block_until_ready(f(*args))
    t = time.perf_counter()
    for _ in range(reps):
        out = jax.block_until_ready(f(*args))
    return out, (time.perf_counter() - t) / reps


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def build(name, res):
    sc = cs.scene(name)
    d_hat, eps_v, kappa_a = cs.constants(sc)
    h = float(sc["size"][0]) / res
    depth = 2 if sc["subcell"] is None else max(0, int(round(math.log2(sc["subcell"] * h))))
    model = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], h, depth=depth, split_pieces=sc["split"])
    samples = surface_samples(sc["phi"], model, sc["lo"], h, h / 4)
    guards = guard_points(sc["phi"], model, sc["lo"], h, depth=2)
    contact = SurfaceContact(samples, Colliders.make(sc["colliders"]), d_hat=d_hat, kappa_area=kappa_a, guards=guards,
                             friction=cs.MU_F, eps_v=eps_v, separation=1e-4 * d_hat)
    return sc, model, contact, h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", default=["gyroid:16"])
    p.add_argument("--out", default="stage2.jsonl")
    args = p.parse_args()
    for case in args.cases:
        name, res = case.split(":")
        sc, model, contact, h = build(name, int(res))
        n = model.num_nodes
        fixed = np.zeros(n, bool)
        ref = Problem(model, cs.MATERIAL, (0, 0, cs.G), fixed=fixed, dt=cs.DT, contact=contact)
        gpu = GpuOperator(model, cs.MATERIAL, (0, 0, cs.G), fixed=fixed, dt=cs.DT, contact=contact)
        rng = np.random.default_rng(2)
        X = model.rest
        d_hat = contact.d_hat
        # lower the body so its bottom samples sit inside the penalty zone (0.4 d_hat from the collider at rest)
        drop = float(sc["lo"][2]) - 0.4 * d_hat
        u = np.zeros_like(X)
        u[:, 2] = -drop
        c = X - X.mean(0)
        u[:, 0] += 0.01 * c[:, 1] * c[:, 2]
        u += 1e-3 * h * rng.standard_normal(X.shape)
        uprev = u.copy()
        uprev[:, 0] -= 0.5 * contact.eps_v * cs.DT  # a slip around the friction's transition
        uprev[:, 1] -= 2.0 * contact.eps_v * cs.DT * rng.uniform(0, 1, X.shape[0])
        uprev[:, 2] += 0.3 * d_hat
        u, uprev = jnp.asarray(u), jnp.asarray(uprev)
        ut = uprev
        e_ref = float(ref.energy(u, ut, uprev))
        g_ref = ref.gradient(u, ut, uprev)
        (ch, dinv_ref) = ref.hessian_data(u, uprev)
        e_el, g_el, vals_el, _ = gpu.hessian(u, ut)
        e_c, g_c, vals_c = gpu.contact_terms(u, uprev, 3)
        vals = vals_el + vals_c
        jinv = jax.ffi.ffi_call("tri_jacobi", jax.ShapeDtypeStruct((n, 9), jnp.float64))(vals, gpu.diag, gpu.free)
        e_gpu = float(e_el) + float(jnp.sum(e_c))
        g_gpu = g_el + g_c * gpu.free[:, None]
        v = jnp.asarray(rng.standard_normal(X.shape))
        hv_ref = ref.hvp(ch, v)
        hv_gpu = gpu.matvec(vals, v)
        # feasible step along a direction that pushes the body down, without and with an exclude mask
        dvec = jnp.asarray(np.tile([0.3 * d_hat, 0.0, -2.0 * d_hat], (n, 1)) + 0.1 * d_hat * rng.standard_normal(X.shape))
        a_ref = float(ref.max_step(u, dvec))
        a_gpu = float(gpu.max_step(u, dvec, gpu.exclude_none))
        excl = rng.uniform(size=(gpu.num_constraint_points, gpu.nc)) < 0.5
        a_ref_x = float(ref.max_step(u, dvec, jnp.asarray(excl)))
        a_gpu_x = float(gpu.max_step(u, dvec, jnp.asarray(excl)))
        touching = int(np.sum(np.asarray(e_c) > 0))
        _, t_c = timed(gpu.contact_terms, u, uprev, 3)
        _, t_ms = timed(gpu.max_step, u, dvec, gpu.exclude_none)
        _, t_ms_ref = timed(ref.max_step, u, dvec)
        _, t_hd_ref = timed(ref.hessian_data, u, uprev)
        row = dict(case=case, nodes=n, samples=contact.samples.count, constraint_points=gpu.num_constraint_points,
                   samples_with_energy=touching, energy_rel=abs(e_gpu - e_ref) / abs(e_ref), grad_rel=rel(g_gpu, g_ref),
                   hvp_rel=rel(hv_gpu, hv_ref), jinv_rel=rel(jinv.reshape(-1, 3, 3), dinv_ref),
                   contact_grad_share=float(np.linalg.norm(g_c) / np.linalg.norm(g_gpu)),
                   max_step_ref=a_ref, max_step_gpu=a_gpu, max_step_ref_excl=a_ref_x, max_step_gpu_excl=a_gpu_x,
                   ms_contact_gpu=1e3 * t_c, ms_max_step_gpu=1e3 * t_ms, ms_max_step_ref=1e3 * t_ms_ref,
                   ms_hessian_data_ref=1e3 * t_hd_ref)
        print(json.dumps(row), flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
