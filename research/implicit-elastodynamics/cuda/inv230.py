"""Iteration 230: forming the inverse of an SPD 2433 x 2433 matrix on the device, by method."""
import json, time, jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
n = 2433
r = np.random.default_rng(0).standard_normal((n, n)); a = jnp.asarray(r @ r.T / n + np.eye(n))
def t(f, reps=10):
    jax.block_until_ready(f(a)); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); jax.block_until_ready(f(a)); ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))
eye = jnp.eye(n)
methods = {
    "cholesky": jax.jit(jnp.linalg.cholesky),
    "cho_solve_identity": jax.jit(lambda m: jax.scipy.linalg.cho_solve((jnp.linalg.cholesky(m), True), eye)),
    "tri_inverse_gemm": jax.jit(lambda m: (lambda li: li.T @ li)(jax.scipy.linalg.solve_triangular(jnp.linalg.cholesky(m), eye, lower=True))),
    "linalg_inv": jax.jit(jnp.linalg.inv),
    "eigh_inverse": jax.jit(lambda m: (lambda w, v: (v / w) @ v.T)(*jnp.linalg.eigh(m))),
}
out = {k: t(f) for k, f in methods.items()}
ref = np.linalg.inv(np.asarray(a))
err = {k: float(np.abs(np.asarray(f(a)) - ref).max() / np.abs(ref).max()) for k, f in methods.items() if k != "cholesky"}
print(json.dumps(dict(n=n, ms=out, rel_err=err)))
