"""P0 (iteration 152): numerical checks of the basis properties and the envelope-theorem gradient.

Runs on CPU in seconds. Checks:
  a) trilinear hats: nonnegative, partition of unity, linear precision, so chi(X) = sum B_i x_i (convex hull)
     and ||du|| <= max ||dq_i||;
  b) uniform cubic B-splines: the same with Greville points (= node positions on a uniform grid);
  c) nestedness: 2:1 refinement of a trilinear cell reproduces the field exactly (hierarchical tightening);
  d) a fixed plane separating control points at t=0 and t=1 separates every material point for all t in [0,1];
  e) Danskin/envelope gradient of the closest distance between two deformed spheres vs central differences;
  f) a counterexample: the extended-B-spline/extrapolation basis loses nonnegativity.
"""
import itertools
import json
import sys

import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(0)
out = {}


def hat(t):  # 1D linear hat on unit spacing
    return np.maximum(0.0, 1.0 - np.abs(t))


def cubic(t):  # uniform cubic B-spline centred at 0, support [-2, 2]
    a = np.abs(t)
    return np.where(a < 1, (4 - 6 * a**2 + 3 * a**3) / 6, np.where(a < 2, (2 - a) ** 3 / 6, 0.0))


def tensor_weights(X, nodes, f):
    return np.prod(f(X[None, :] - nodes), axis=1)


# a) and b): a 6^3 grid of nodes at integer positions; sample points well inside so all supports are complete.
nodes = np.array(list(itertools.product(range(6), repeat=3)), float)
q = rng.normal(size=nodes.shape) * 0.3
for name, f, lo, hi in (("trilinear", hat, 0.0, 5.0), ("cubic_bspline", cubic, 2.0, 3.0)):
    worst = dict(min_weight=np.inf, pou=0.0, lin=0.0, hull=0.0, normbound=-np.inf)
    for _ in range(2000):
        X = rng.uniform(lo, hi, 3)
        B = tensor_weights(X, nodes, f)
        worst["min_weight"] = min(worst["min_weight"], B.min())
        worst["pou"] = max(worst["pou"], abs(B.sum() - 1))
        worst["lin"] = max(worst["lin"], np.abs(B @ nodes - X).max())
        chi = X + B @ q
        worst["hull"] = max(worst["hull"], np.abs(chi - B @ (nodes + q)).max())
        supp = B > 0
        worst["normbound"] = max(worst["normbound"], np.linalg.norm(B @ q) - np.linalg.norm(q[supp], axis=1).max())
    out[name] = {k: float(v) for k, v in worst.items()}

# c) refinement: one unit cell, corners c, refined 3^3 nodes at half spacing with values from the coarse field.
corners = np.array(list(itertools.product((0.0, 1.0), repeat=3)))
qc = rng.normal(size=(8, 3))
fine = np.array(list(itertools.product((0.0, 0.5, 1.0), repeat=3)))
qf = np.array([tensor_weights(p, corners, hat) @ qc for p in fine])
err = 0.0
for _ in range(2000):
    X = rng.uniform(0, 1, 3)
    coarse_val = tensor_weights(X, corners, hat) @ qc
    fine_val = tensor_weights(X * 2, fine * 2, hat) @ qf  # hats on spacing 0.5
    err = max(err, np.abs(coarse_val - fine_val).max())
out["refinement_max_error"] = float(err)

# d) plane separation along a linear update.
viol = 0
trials = 0
for _ in range(200):
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    x0 = corners + rng.normal(size=(8, 3)) * 0.2
    dq = rng.normal(size=(8, 3)) * 0.5
    x1 = x0 + dq
    if (x0 @ n).min() <= 0.1 or (x1 @ n).min() <= 0.1:
        # shift the cell to the positive side by the needed amount (keeps the test meaningful)
        s = 0.1 - min((x0 @ n).min(), (x1 @ n).min()) + 1e-3
        x0 = x0 + s * n
        x1 = x1 + s * n
    for _ in range(200):
        X = rng.uniform(0, 1, 3)
        t = rng.uniform()
        B = tensor_weights(X, corners, hat)
        trials += 1
        if (B @ ((1 - t) * x0 + t * x1)) @ n < 0.1 - 1e-12:
            viol += 1
out["plane_test"] = dict(trials=trials, violations=viol)


# e) envelope gradient. Two unit spheres in material space, each deformed by a trilinear field on its own 4^3 grid
#    covering [-1.5, 1.5]^3. B is translated by +2.6 along x. Closest pair by local minimisation over sphere angles.
gnodes = np.array(list(itertools.product(np.linspace(-1.5, 1.5, 4), repeat=3)))
h = 1.0


def weights(X):
    return np.prod(hat((X[None, :] - gnodes) / h), axis=1)


def sph(a):
    th, ph = a
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


offset = np.array([2.6, 0.0, 0.0])
qa = rng.normal(size=gnodes.shape) * 0.04
qb = rng.normal(size=gnodes.shape) * 0.04


def dist(qa, qb, start=None):
    def obj(z):
        X, Y = sph(z[:2]), sph(z[2:])
        r = (X + weights(X) @ qa) - (Y + offset + weights(Y) @ qb)
        return r @ r

    best = None
    starts = [start] if start is not None else [np.array([np.pi / 2, 0.0, np.pi / 2, np.pi])]
    for s in starts:
        res = minimize(obj, s, method="BFGS", options=dict(gtol=1e-13, maxiter=10000))
        if best is None or res.fun < best.fun:
            best = res
    return np.sqrt(best.fun), best.x


d0, z0 = dist(qa, qb)
X, Y = sph(z0[:2]), sph(z0[2:])
r = (X + weights(X) @ qa) - (Y + offset + weights(Y) @ qb)
nvec = r / np.linalg.norm(r)
grad_a = weights(X)[:, None] * nvec[None, :]
grad_b = -weights(Y)[:, None] * nvec[None, :]
eps = 1e-5
errs = []
for which, g in (("a", grad_a), ("b", grad_b)):
    for _ in range(6):
        i = rng.integers(len(gnodes))
        while abs(g[i]).max() < 1e-3:
            i = rng.integers(len(gnodes))
        c = rng.integers(3)
        dqa = np.zeros_like(qa)
        dqa[i, c] = eps
        if which == "a":
            dp, _ = dist(qa + dqa, qb, z0)
            dm, _ = dist(qa - dqa, qb, z0)
        else:
            dp, _ = dist(qa, qb + dqa, z0)
            dm, _ = dist(qa, qb - dqa, z0)
        fd = (dp - dm) / (2 * eps)
        errs.append(dict(body=which, node=int(i), comp=int(c), analytic=float(g[i, c]), fd=float(fd),
                         rel=float(abs(fd - g[i, c]) / abs(g[i, c]))))
out["envelope"] = dict(d=float(d0), max_rel_error=max(e["rel"] for e in errs), samples=errs)

# f) extended B-splines: an outside (ill-supported) basis function is replaced by extrapolation from interior ones;
#    1D linear: the node at 3 is degenerate, its hat is merged into nodes 1 and 2 with Lagrange extrapolation weights
#    (w1 = -1, w2 = 2 for value at 3). The resulting basis on [2, 3]: B2' = B2 + 2 B3, B1' = B1 - B3 -> negative.
xs = np.linspace(2.0, 3.0, 11)
B1e = hat(xs - 1) - hat(xs - 3)
out["extended_bspline_min_weight"] = float(B1e.min())

json.dump(out, sys.stdout, indent=1)
print()
