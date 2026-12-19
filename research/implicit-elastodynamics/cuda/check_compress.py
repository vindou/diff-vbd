"""Track (i), iteration 176: moment-fitted compression of the gyroid trilinear quadrature, energy / gradient / Hessian
product against the brute-force rule, and Hessian assembly time, on tri.cu (GpuOperator).

Usage (linbox03): python check_compress.py --res 16 --p 1 2 3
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

from diff_vbd.solver.implicit.grid import build_trilinear  # noqa: E402
from diff_vbd.solver.implicit.gpu import GpuOperator  # noqa: E402
from compress import compress  # noqa: E402


def timed(f, *args, reps=10):
    jax.block_until_ready(f(*args))
    t = time.perf_counter()
    for _ in range(reps):
        out = jax.block_until_ready(f(*args))
    return out, (time.perf_counter() - t) / reps


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, nargs="+", default=[16])
    ap.add_argument("--p", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", default="compress.jsonl")
    args = ap.parse_args()
    sc = cs.scene("gyroid")
    for res in args.res:
        h = 1.0 / res
        depth = max(0, int(round(math.log2(sc["subcell"] * h))))
        model = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], h, depth=depth, split_pieces=True)
        fixed = np.zeros(model.num_nodes, bool)
        X = model.rest
        rng = np.random.default_rng(1)
        states = {}
        for label, amp in (("mild", 0.02), ("strong", 0.25)):
            c = X - X.mean(0)
            u = np.zeros_like(X)
            u[:, 2] = -amp * c[:, 2]
            u[:, 0] += amp * c[:, 1] * c[:, 2]
            u += 0.1 * amp * h * rng.standard_normal(X.shape)
            states[label] = jnp.asarray(u)
        v = jnp.asarray(rng.standard_normal(X.shape))
        ut = jnp.zeros_like(states["mild"])
        full = GpuOperator(model, cs.MATERIAL, (0, 0, cs.G), fixed=fixed, dt=cs.DT)
        ref = {}
        for label, u in states.items():
            e, g, vals, _ = full.hessian(u, ut)
            ref[label] = (float(e), np.asarray(g), np.asarray(full.matvec(vals, v)))
        _, t_full = timed(full.hessian, states["mild"], ut)
        print(f"res {res}: {model.num_points} points, Hessian {t_full * 1e3:.2f} ms", flush=True)
        for p in args.p:
            t0 = time.perf_counter()
            cm, stats = compress(model, p)
            stats["compress_seconds"] = time.perf_counter() - t0
            op = GpuOperator(cm, cs.MATERIAL, (0, 0, cs.G), fixed=fixed, dt=cs.DT)
            row = dict(res=res, **stats, volume_rel=abs(cm.volume() - model.volume()) / model.volume())
            for label, u in states.items():
                e, g, vals, _ = op.hessian(u, ut)
                e0, g0, hv0 = ref[label]
                row[f"{label}_energy_rel"] = abs(float(e) - e0) / max(abs(e0), 1e-300)
                row[f"{label}_grad_rel"] = rel(g, g0)
                row[f"{label}_hv_rel"] = rel(op.matvec(vals, v), hv0)
            _, t = timed(op.hessian, states["mild"], ut)
            row.update(hessian_ms_full=t_full * 1e3, hessian_ms=t * 1e3)
            print(json.dumps(row), flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
