"""Iteration 186: tri_pchol at full or near-full rank (bowl res 16 crash at T = 64). Each case synchronised.

Usage (linbox03, src5 tree): PYTHONPATH=../src5/src python check_pchol_full.py
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")
from check_pchol2 import gram_case, pchol  # noqa: E402

rng = np.random.default_rng(0)
cases = []
for t in (64, 96, 128, 256):
    for r in (t, t - 1, t - 5, t - 31, t - 32, t - 33):
        b = rng.standard_normal((t, r))
        cases.append((t, f"rank{r}", b @ b.T))
    cases.append((t, "sphere_m4t", gram_case(t, 4 * t, rng, "sphere")))
for t, name, g in cases:
    print("CASE", t, name, flush=True)
    q, w, rank, _ = pchol(jnp.asarray(g))
    rank = int(jax.block_until_ready(rank)[0])
    ev = np.linalg.eigvalsh(g)
    er = int(np.sum(ev > 1e-12 * ev.max()))
    qn = np.asarray(q)[:, :rank]
    proj = np.linalg.norm(qn.T @ qn - np.eye(rank)) if rank else 0.0
    print(f"OK {t} {name} rank {rank} eigh {er} orth {proj:.2e}", flush=True)
print("ALL_OK")
