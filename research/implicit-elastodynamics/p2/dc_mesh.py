"""Dual contouring of signed distance data (Carrera, Wang, Batty, Stein, Sellan, SIGGRAPH 2026; arXiv 2604.00157).

Runs in its own environment (gpytoolbox >= 0.3.8, the paper's maintained implementation), apart from the project's
locked one:  dc_mesh.py IN.npz OUT.npz.

IN holds GV (n, 3) with i fastest, nx, ny, nz, the sign of the field at GV (``sign``), and a fine reference mesh
(``VR``, ``FR``) of the zero level set. The method needs signed *distance* samples; our scene SDFs are only 1-Lipschitz
lower bounds (the sheet gyroid's ``(|g| - c) / (sqrt(3) k)`` underestimates by up to sqrt(3)), so the samples are
redistanced: S = sign * (distance from GV to the reference mesh). OUT gets V (m, 3) and F (p, 4), the quad mesh, from
the paper's default parameters, and the samples S.
"""
import sys
import time

import gpytoolbox
import numpy as np

src = np.load(sys.argv[1])
t0 = time.perf_counter()
d2 = gpytoolbox.squared_distance(src["GV"], src["VR"], F=src["FR"], use_cpp=True)[0]
S = src["sign"] * np.sqrt(d2)
t1 = time.perf_counter()
V, F = gpytoolbox.dual_contouring_of_signed_distance_data(S, src["GV"], int(src["nx"]), int(src["ny"]),
                                                          int(src["nz"]))
print(f"dc: redistance {t1 - t0:.1f}s; {len(V)} vertices, {len(F)} quads, {time.perf_counter() - t1:.1f}s, "
      f"gpytoolbox {gpytoolbox.__version__}", file=sys.stderr, flush=True)
np.savez(sys.argv[2], V=np.asarray(V, np.float64), F=np.asarray(F, np.int64), S=S)
