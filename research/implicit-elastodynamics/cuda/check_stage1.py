"""Stage 1 of the CUDA path: check tri.cu's energy, gradient, assembled Hessian product, Jacobi and PCG against the
JAX reference (implicit.newton.Problem, no contact) on the P2 gyroid model, and time both.

Usage (linbox03): uv run python check_stage1.py --res 16 32
"""
import argparse
import json
import math
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
import contact_study as cs  # noqa: E402  (sets x64)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from diff_vbd.solver.implicit.grid import build_trilinear  # noqa: E402
from diff_vbd.solver.implicit.newton import Problem  # noqa: E402
from diff_vbd.solver.implicit.gpu import GpuOperator  # noqa: E402


def timed(f, *args, reps=5):
    jax.block_until_ready(f(*args))
    t = time.perf_counter()
    for _ in range(reps):
        out = jax.block_until_ready(f(*args))
    return out, (time.perf_counter() - t) / reps


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res", type=int, nargs="+", default=[16])
    p.add_argument("--out", default="stage1.jsonl")
    args = p.parse_args()
    sc = cs.scene("gyroid")
    for res in args.res:
        h = 1.0 / res
        depth = max(0, int(round(math.log2(sc["subcell"] * h))))
        model = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], h, depth=depth, split_pieces=True)
        n = model.num_nodes
        fixed = np.zeros(n, bool)
        ref = Problem(model, cs.MATERIAL, (0, 0, cs.G), fixed=fixed, dt=cs.DT)
        gpu = GpuOperator(model, cs.MATERIAL, (0, 0, cs.G), fixed=fixed, dt=cs.DT)
        rng = np.random.default_rng(1)
        X = model.rest
        rows = {}
        for label, amp in (("mild", 0.02), ("strong", 0.25)):
            # compression along z with a twist, plus noise: strong enough for indefinite point Hessians
            u = np.zeros_like(X)
            c = X - X.mean(0)
            u[:, 2] = -amp * c[:, 2]
            u[:, 0] += amp * c[:, 1] * c[:, 2]
            u += 0.1 * amp * h * rng.standard_normal(X.shape)
            u, ut = jnp.asarray(u), jnp.asarray(0.5 * u + 1e-3 * rng.standard_normal(X.shape))
            e_ref = float(ref.energy(u, ut))
            g_ref = ref.gradient(u, ut)
            (c_ref, dinv_ref) = ref.hessian_data(u)
            e_gpu, g_gpu, vals, jinv = gpu.hessian(u, ut)
            v = jnp.asarray(rng.standard_normal(X.shape))
            hv_ref = ref.hvp(c_ref, v)
            hv_gpu = gpu.matvec(vals, v)
            b = -g_ref
            x_ref, k_ref = ref.pcg(c_ref, dinv_ref, b, 1e-10, 5000)
            x_gpu, k_gpu = gpu.pcg(vals, jinv, b, 1e-10, 5000)
            # timings
            _, t_hd_ref = timed(ref.hessian_data, u)
            _, t_hd_gpu = timed(gpu.hessian, u, ut)
            _, t_e_ref = timed(ref.energy, u, ut)
            _, t_e_gpu = timed(gpu.energy, u, ut)
            _, t_hv_ref = timed(ref.hvp, c_ref, v)
            _, t_hv_gpu = timed(gpu.matvec, vals, v)
            _, t_pcg_ref = timed(ref.pcg, c_ref, dinv_ref, b, 1e-6, 5000, reps=2)
            (_, kr6), _ = ref.pcg(c_ref, dinv_ref, b, 1e-6, 5000), 0
            (_, kg6), t_pcg_gpu = timed(gpu.pcg, vals, jinv, b, 1e-6, 5000, reps=2)
            row = dict(res=res, case=label, nodes=n, points=model.num_points, elements=gpu.ne, nnz_blocks=gpu.nnz,
                       energy_rel=abs(float(e_gpu) - e_ref) / abs(e_ref), grad_rel=rel(g_gpu, g_ref),
                       hvp_rel=rel(hv_gpu, hv_ref), jinv_rel=rel(jinv.reshape(-1, 3, 3), dinv_ref),
                       pcg_iters_ref=int(k_ref), pcg_iters_gpu=int(k_gpu), pcg_x_rel=rel(x_gpu, x_ref),
                       ms_hessian_ref=1e3 * t_hd_ref, ms_hessian_gpu=1e3 * t_hd_gpu, ms_energy_ref=1e3 * t_e_ref,
                       ms_energy_gpu=1e3 * t_e_gpu, ms_hvp_ref=1e3 * t_hv_ref, ms_hvp_gpu=1e3 * t_hv_gpu,
                       pcg6_iters_ref=int(kr6), pcg6_iters_gpu=int(kg6), ms_pcg6_ref=1e3 * t_pcg_ref,
                       ms_pcg6_gpu=1e3 * t_pcg_gpu)
            print(json.dumps(row), flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
