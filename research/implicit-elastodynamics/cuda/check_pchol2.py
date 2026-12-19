"""Stage 5: tri_pchol (pivoted Cholesky projector) against eigh on Gram matrices G = A A^T of contact-like rank-
deficient A (points sharing an element's 8 nodes, a plane or sphere normal), padded to T. Projector and G^+ errors,
rank, and time.

Usage (linbox03, src5 tree): PYTHONPATH=../src5/src python check_pchol2.py (DIFF_VBD_PCHOL_SINGLE=1: the old kernel; PCHOL_LIB=1:
tri_pchol_l + cuSOLVER, iteration 183)
Iteration 183: adds T = 2048, 4096 and the blocked variant.
"""
import json
import os
import time

import jax
import jax.numpy as jnp
import jax.scipy.linalg  # noqa: F401
import numpy as np

jax.config.update("jax_enable_x64", True)
from diff_vbd.solver.implicit import gpu  # noqa: E402

gpu.register()


def gram_case(t, m, rng, normal_mode):
    """A (t x m): m columns, each 8 nodes x 3 of a random cell among t/24 cells' nodes, trilinear-like values."""
    nodes = t // 3
    cells = max(1, nodes // 4)
    a = np.zeros((t, m))
    for j in range(m):
        cell = rng.integers(cells)
        nd = (cell * 4 + np.arange(8)) % nodes
        x = rng.random(3)
        b = np.array([(x[0] if i & 1 else 1 - x[0]) * (x[1] if i & 2 else 1 - x[1]) * (x[2] if i & 4 else 1 - x[2])
                      for i in range(8)])
        nrm = np.array([0.0, 0.0, 1.0]) if normal_mode == "plane" else rng.standard_normal(3)
        nrm /= np.linalg.norm(nrm)
        for k in range(8):
            a[3 * nd[k]:3 * nd[k] + 3, j] += b[k] * nrm
    return a @ a.T


def pchol(g, tol=1e-12):
    t = g.shape[0]
    return jax.ffi.ffi_call("tri_pchol", (jax.ShapeDtypeStruct((t, t), jnp.float64),
                                          jax.ShapeDtypeStruct((t, t), jnp.float64),
                                          jax.ShapeDtypeStruct((1,), jnp.int32),
                                          jax.ShapeDtypeStruct((3 * t * t,), jnp.float64)))(g, tol=np.float64(tol))


def pchol_lib(g, tol=1e-12):
    """tri_pchol_l + cuSOLVER (gpu_device.factors with PCHOL_LIB), returning (Q, W, rank, None) like tri_pchol."""
    t = g.shape[0]
    lt, rank, _ = jax.ffi.ffi_call("tri_pchol_l", (jax.ShapeDtypeStruct((t, t), jnp.float64),
                                                  jax.ShapeDtypeStruct((1,), jnp.int32),
                                                  jax.ShapeDtypeStruct((t * t + 2 * t + 8,), jnp.float64)))(
        g, tol=np.float64(tol))
    r = rank[0]
    pad = (jnp.arange(t) >= r).astype(jnp.float64)
    rr = jnp.linalg.cholesky(lt @ lt.T + jnp.diag(pad))
    qt = jax.scipy.linalg.solve_triangular(rr, lt, lower=True)
    wt = jax.scipy.linalg.solve_triangular(rr, qt, lower=True, trans="T")
    return qt.T, wt.T, rank, None


def main():
    rng = np.random.default_rng(0)
    f = jax.jit(pchol_lib if os.environ.get("PCHOL_LIB") else pchol)
    fe = jax.jit(jnp.linalg.eigh)
    for t, m, mode in [(64, 40, "plane"), (128, 120, "plane"), (128, 120, "sphere"), (256, 300, "plane"),
                       (256, 200, "sphere"), (512, 600, "plane"), (1024, 1200, "plane"), (1024, 600, "sphere"), (2048, 2400, "plane"),
                       (4096, 4800, "plane")]:
        g = gram_case(t, m, rng, mode)
        w, v = np.linalg.eigh(g)
        keep = w > 1e-12 * w.max()
        p_ref = v[:, keep] @ v[:, keep].T
        ginv_ref = (v[:, keep] / w[keep]) @ v[:, keep].T
        gj = jnp.asarray(g)
        q, wm, r, _ = jax.block_until_ready(f(gj))
        q, wm, r = np.asarray(q), np.asarray(wm), int(np.asarray(r)[0])
        orth = np.abs(q[:, :r].T @ q[:, :r] - np.eye(r)).max()
        p_err = np.abs(q @ q.T - p_ref).max()
        ginv_err = np.linalg.norm(wm @ wm.T - ginv_ref) / np.linalg.norm(ginv_ref)
        reps = 20
        t0 = time.perf_counter()
        for _ in range(reps):
            jax.block_until_ready(f(gj))
        tp = (time.perf_counter() - t0) / reps
        jax.block_until_ready(fe(gj))
        t0 = time.perf_counter()
        for _ in range(reps):
            jax.block_until_ready(fe(gj))
        te = (time.perf_counter() - t0) / reps
        row = dict(variant="lib" if os.environ.get("PCHOL_LIB") else ("single" if os.environ.get("DIFF_VBD_PCHOL_SINGLE") else "blocked"), t=t, m=m, normal=mode, rank_eigh=int(keep.sum()), rank_pchol=r, orth_err=float(orth),
                   projector_err=float(p_err), ginv_rel_err=float(ginv_err), pchol_ms=tp * 1e3, eigh_ms=te * 1e3,
                   cond=float(w[keep].max() / w[keep].min()))
        print(json.dumps(row), flush=True)
        with open("pchol2.jsonl", "a") as fo:
            fo.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
