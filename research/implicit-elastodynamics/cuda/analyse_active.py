"""Compare, on a dumped active-set state (dump_active.py), the reference's KKT residual (pruned min-norm multipliers,
then g minus its projection on range(A_keep)) with the exact NNLS residual min ||g - A lam||, lam >= 0, on the same
near set, and report the rank of A on the near and kept sets."""
import sys

import numpy as np
import scipy.optimize

d = np.load(sys.argv[1])
g, rows, vals, near, kept = d["g"], d["rows"], d["vals"], d["near"], d["kept"]
m = len(near)
touched = np.unique(rows)
loc = np.searchsorted(touched, rows)
a = np.zeros((len(touched), m))
for j in range(m):
    np.add.at(a[:, j], loc[j], vals[j])
gt = g[touched]
rest = np.sum(g ** 2) - np.sum(gt ** 2)
gn = np.linalg.norm(g)
keep = np.array([any((near[j] == k).all() for k in kept) for j in range(m)]) if len(kept) else np.zeros(m, bool)
lam, rn = scipy.optimize.nnls(a, gt, maxiter=50 * m)
s = np.linalg.svd(a, compute_uv=False)
rank = int((s > 1e-12 * s[0]).sum())
sk = np.linalg.svd(a[:, keep], compute_uv=False) if keep.any() else np.zeros(1)
rank_k = int((sk > 1e-12 * sk[0]).sum()) if keep.any() else 0
q, _ = np.linalg.qr(a[:, keep]) if keep.any() else (np.zeros((len(gt), 0)), None)
u, sv, _ = np.linalg.svd(a[:, keep], full_matrices=False)
u = u[:, sv > 1e-12 * sv[0]]
r_ref = np.sqrt(np.sum((gt - u @ (u.T @ gt)) ** 2) + rest)
print(f"call {int(d['call'])} near {m} kept {int(keep.sum())} touched {len(touched)} rank(A_near) {rank} "
      f"rank(A_keep) {rank_k}")
print(f"|g| {gn:.4e}  reference resid {float(d['resid']):.4e} (recomputed {r_ref:.4e}, ratio {r_ref / gn:.3e})")
r_nnls = np.sqrt(rn ** 2 + rest)
print(f"NNLS resid {r_nnls:.4e} (ratio {r_nnls / gn:.3e}); NNLS support {int((lam > 0).sum())}, "
      f"in kept {int(((lam > 0) & keep).sum())}, outside kept {int(((lam > 0) & ~keep).sum())}")
print(f"rest (untouched dofs) {np.sqrt(max(rest, 0)):.3e}")
