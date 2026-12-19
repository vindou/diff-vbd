"""(c) diagnosis of the h = 1/64 stall: run drop_gpu's hybrid GpuProblem and save the inputs and outputs of every
active-set call (overwriting), so that after the failure the file holds the stalled state. analyse_active.py then
compares the reference's pruned min-norm residual with an exact NNLS residual on the same near set.

Usage (linbox03): python dump_active.py --scene gyroid --res 64 --dump dump64.npz
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
import contact_study as cs  # noqa: E402

import jax  # noqa: E402

from diff_vbd.solver.implicit.gpu import make_gpu_problem  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", default="gyroid")
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--dump", required=True)
    args = p.parse_args()
    base = make_gpu_problem()

    class Dumping(base):
        calls = 0

        def _active_set(self, u, g):
            out = super()._active_set(u, g)
            Dumping.calls += 1
            gaps, normals = self._gaps_all, self._normals_all
            near = np.argwhere(gaps < 2.0 * self.contact.separation)
            if len(near):
                n = normals[near[:, 0], near[:, 1]]
                _, _, _, _, rows, vals = self._device_a(near, n, False)
                kept = out[0]
                np.savez(args.dump, call=Dumping.calls, g=np.asarray(jax.device_get(g)).reshape(-1), rows=rows,
                         vals=vals, near=near, kept=kept, resid=out[2], free=self._free_host)
            return out

    cs.Problem = Dumping
    cs.run_trilinear(args.scene, args.res, args.tol)


if __name__ == "__main__":
    main()
