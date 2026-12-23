"""Iteration 219: tri_pchol cost against the capacity tcap at fixed content (nt touched dofs, m rows of 24 nonzeros)."""
import time, sys, json
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from diff_vbd.solver.implicit import gpu
gpu.register()
rng = np.random.default_rng(0)
out = []
for nt, m in [(150, 100), (400, 250)]:
    A = np.zeros((m, nt))
    for i in range(m):
        cols = rng.choice(nt, 24, replace=False); A[i, cols] = rng.standard_normal(24)
    g0 = A.T @ A
    for tcap in [256, 512, 1024, 2048]:
        if tcap < nt: continue
        gram = np.zeros((tcap, tcap)); gram[:nt, :nt] = g0
        f = jax.jit(lambda g: jax.ffi.ffi_call("tri_pchol", (
            jax.ShapeDtypeStruct((tcap, tcap), jnp.float64), jax.ShapeDtypeStruct((tcap, tcap), jnp.float64),
            jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((3 * tcap * tcap,), jnp.float64)))(
            g, tol=np.float64(1e-12)))
        gd = jnp.asarray(gram)
        r = f(gd); jax.block_until_ready(r)
        n = 200; t = time.perf_counter()
        for _ in range(n): r = f(gd)
        jax.block_until_ready(r); dt = (time.perf_counter() - t) / n
        q = np.asarray(r[0]); rank = int(np.asarray(r[2])[0])
        print(json.dumps(dict(nt=nt, m=m, tcap=tcap, rank=rank, ms=dt * 1e3)), flush=True)
