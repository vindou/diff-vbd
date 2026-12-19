"""Iteration 186: tri_pchol on degenerate input (zero, NaN, inf), one case per process (an illegal address kills it).

Usage (linbox03, src5 tree): PYTHONPATH=../src5/src python check_pchol_bad.py CASE
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")
from check_pchol2 import pchol  # noqa: E402

t = 64
case = sys.argv[1]
rng = np.random.default_rng(0)
b = rng.standard_normal((t, 20))
g = b @ b.T
if case == "zero":
    g = np.zeros((t, t))
elif case == "nan1":
    g[3, 3] = np.nan
elif case == "nanall":
    g[:] = np.nan
elif case == "inf1":
    g[5, 5] = np.inf
elif case == "neg":
    g[7, 7] = -1.0
q, w, rank, _ = pchol(jnp.asarray(g))
print("OK", case, "rank", int(jax.block_until_ready(rank)[0]), "finite_q", bool(np.isfinite(np.asarray(q)).all()), flush=True)
