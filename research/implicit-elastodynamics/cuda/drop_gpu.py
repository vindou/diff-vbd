"""The P2 contact scenes with the trilinear model on the CUDA kernels (gpu.GpuProblem: Problem's algorithm, device work in
tri.cu). Same rows as contact_study.py, kind "trilinear_gpu", for comparison with the JAX rows (t4_*_tri.jsonl).

Usage (linbox03): python drop_gpu.py --scene gyroid --res 8 16 --out gpu_gyroid.jsonl
"""
import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
import contact_study as cs  # noqa: E402

import jax  # noqa: E402

from diff_vbd.solver.implicit.gpu import make_gpu_problem  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", choices=["bowl", "gyroid"], required=True)
    p.add_argument("--res", type=int, nargs="+", required=True)
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--out", required=True)
    p.add_argument("--al", action="store_true", help="augmented-Lagrangian direction (al_problem.py)")
    p.add_argument("--device", action="store_true", help="stage 5 device working set (gpu_device.py)")
    p.add_argument("--compress", type=int, default=None, help="moment-fitted quadrature of degree p (compress.py)")
    args = p.parse_args()
    if args.al:
        from al_problem import make_al_problem
        cs.Problem = make_al_problem()
    elif args.device:
        from diff_vbd.solver.implicit.gpu_device import make_device_problem
        cs.Problem = make_device_problem()
    else:
        cs.Problem = make_gpu_problem()
    stats = {}
    if args.compress is not None:
        from compress import compress
        base = cs.Problem

        def compressed(model, *a, **k):  # samples, guards, COM and probes keep the brute-force model
            cm, st = compress(model, args.compress)
            stats.update(st)
            return base(cm, *a, **k)

        cs.Problem = compressed
    for res in args.res:
        row = cs.run_trilinear(args.scene, res, args.tol)
        if stats:
            row.update(compression=dict(stats))
        d_hat, eps_v, kappa_a = cs.constants(cs.scene(args.scene))
        row.update(kind="trilinear_gpu_al" if args.al else ("trilinear_gpu_device" if args.device else "trilinear_gpu"), device=str(jax.devices()[0]), tol=args.tol, d_hat=d_hat, kappa_area=kappa_a,
                   eps_v=eps_v)
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: (v[-1] if k == "com" else v) for k, v in row.items() if k != "probes"}), flush=True)


if __name__ == "__main__":
    main()
