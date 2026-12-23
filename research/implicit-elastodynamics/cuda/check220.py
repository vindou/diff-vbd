"""Iteration 220: constraint-space factor and its continuation across a pure add, against the touched-dof factor.
Rows of 24 nonzeros (a sample's 8 nodes x 3 dofs), some linearly dependent, as in the working sets."""
import json
import numpy as np

def pchol(G, tol, L=None, piv=None, d=None, dmax0=None):
    """Pivoted Cholesky (columns L[:, j] over all rows), optionally continued from a previous state."""
    n = G.shape[0]
    if L is None:
        L = np.zeros((n, 0)); piv = []; d = np.diag(G).copy(); dmax0 = None
    while True:
        free = [i for i in range(n) if i not in piv]
        if not free: break
        p = max(free, key=lambda i: (d[i], -i))
        if dmax0 is None: dmax0 = d[p]
        if not d[p] > tol * dmax0: break
        c = G[:, p] - L @ L[p, :]
        l = c / np.sqrt(d[p]); l[piv] = 0.0; l[p] = np.sqrt(d[p])
        L = np.column_stack([L, l]); piv.append(p)
        d = d - l * l; d[piv] = 0.0
    return L, piv, d, dmax0

def extend(Gnew, n_old, state, tol):
    """Continue a pivoted factor of Gnew[:n_old, :n_old] to Gnew: forward-substitute the new rows, then pivot on."""
    L, piv, d, dmax0 = state
    n = Gnew.shape[0]
    Lx = np.zeros((n, L.shape[1])); Lx[:n_old] = L
    for j, p in enumerate(piv):  # new rows against the existing pivots
        Lx[n_old:, j] = (Gnew[n_old:, p] - Lx[n_old:, :j] @ Lx[p, :j]) / Lx[p, j]
    dx = np.concatenate([d, np.diag(Gnew)[n_old:] - np.sum(Lx[n_old:] ** 2, axis=1)])
    return pchol(Gnew, tol, Lx, list(piv), dx, dmax0)

def basis_from(L, piv, A):
    """Orthonormal basis of range(A^T) and W with W W^T = (A A^T)^+ (L: the pivoted factor's columns over all rows)."""
    Wm = L @ np.linalg.inv(L.T @ L)      # W W^T = L (L^T L)^-2 L^T = (L L^T)^+ = (A A^T)^+, all rows
    return A.T @ Wm, Wm

rng = np.random.default_rng(1)
out = []
for T, m, k, dep in [(150, 100, 9, 10), (400, 250, 40, 30), (600, 300, 120, 40)]:
    A = np.zeros((m + k, T))
    for i in range(m + k):
        A[i, rng.choice(T, 24, replace=False)] = rng.standard_normal(24)
    for i in rng.choice(m + k, dep, replace=False):  # linearly dependent rows
        a, b = rng.choice(m + k, 2, replace=False); A[i] = 0.7 * A[a] - 1.3 * A[b]
    tol = 1e-12
    Aold, Anew = A[:m], A
    # touched-dof reference (current formulation): eigen pseudo-inverse of A^T A
    G = Anew.T @ Anew; w, v = np.linalg.eigh(G); keep = w > 1e-12 * w.max()
    P_ref = v[:, keep] @ v[:, keep].T; Gp_ref = v[:, keep] @ np.diag(1 / w[keep]) @ v[:, keep].T
    rhs = rng.standard_normal(m + k); r = rng.standard_normal(T)
    y_ref = Gp_ref @ Anew.T @ rhs; mu_ref = Anew @ Gp_ref @ r
    # constraint space, fresh factor of the new set
    Gm = Anew @ Anew.T
    Lf, pf, _, _ = pchol(Gm, tol)
    Qf, Wf = basis_from(Lf, pf, Anew)
    # constraint space, continued from the old set's factor
    st = pchol(Aold @ Aold.T, tol)
    Lc, pc, _, _ = extend(Gm, m, st, tol)
    Qc, Wc = basis_from(Lc, pc, Anew)
    res = dict(T=T, m=m, k=k, rank_ref=int(keep.sum()), rank_fresh=len(pf), rank_cont=len(pc), rank_old=len(st[1]))
    for name, Q, W in (("fresh", Qf, Wf), ("cont", Qc, Wc)):
        res[name + "_orth"] = float(np.abs(Q.T @ Q - np.eye(Q.shape[1])).max())
        res[name + "_P"] = float(np.abs(Q @ Q.T - P_ref).max())
        res[name + "_y"] = float(np.abs(Anew.T @ (W @ (W.T @ rhs)) - y_ref).max() / np.abs(y_ref).max())
        res[name + "_mu"] = float(np.abs(W @ (W.T @ (Anew @ r)) - mu_ref).max() / np.abs(mu_ref).max())
    print(json.dumps(res), flush=True)
