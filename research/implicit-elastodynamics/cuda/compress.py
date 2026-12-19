"""Moment-fitted quadrature compression of a trilinear ``QuadratureModel`` (iteration 176, track (i)).

Per element (a cell piece: one distinct row of ``point_nodes``), the brute-force octree rule's points are the
candidates. Nonnegative least squares picks a subset with nonnegative weights that reproduces the rule's integrals of
every tensor-product Legendre polynomial of degree <= p in each cell coordinate: (p + 1)^3 moments, so at most that
many points with nonzero weight (Caratheodory). Elastic weights and mass weights are fitted separately on the
material points (mass weight > 0) and the element keeps the union of the two supports. Points stay inside the
material, weights stay nonnegative, and polynomial integrands of that degree (the mass matrix B_i B_j for p >= 2)
are integrated exactly as the brute-force rule does.

Usage: ``compressed, stats = compress(model, p)``.
"""
import numpy as np
from numpy.polynomial import legendre
from scipy.optimize import nnls

from diff_vbd.solver.implicit.model import QuadratureModel


def _moments(x, p):
    """(p+1)^3 x n matrix of tensor Legendre polynomials at local coordinates x in [0, 1]^3."""
    t = 2.0 * x - 1.0
    vals = [legendre.legvander(t[:, i], p) for i in range(3)]  # (n, p+1) each
    m = np.einsum("na,nb,nc->abcn", vals[0], vals[1], vals[2])
    return m.reshape(-1, x.shape[0])


def compress(model: QuadratureModel, p: int):
    elements, inverse = np.unique(model.point_nodes, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(elements) + 1))
    keep_idx, w_el, w_ms = [], [], []
    worst_el = worst_ms = 0.0
    nmom = (p + 1) ** 3
    for e in range(len(elements)):
        idx = order[bounds[e]:bounds[e + 1]]
        cand = idx[model.mass_weight[idx] > 0.0]
        if len(cand) <= nmom or len(cand) == 0:
            keep_idx.append(idx)
            w_el.append(model.weight[idx])
            w_ms.append(model.mass_weight[idx])
            continue
        corners = model.rest[elements[e]]
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        m_all = _moments((model.points[idx] - lo) / span, p)
        m_c = _moments((model.points[cand] - lo) / span, p)
        b_el = m_all @ model.weight[idx]
        b_ms = m_all @ model.mass_weight[idx]
        sel_el, r_el = nnls(m_c, b_el, maxiter=50 * len(cand))
        sel_ms, r_ms = nnls(m_c, b_ms, maxiter=50 * len(cand))
        worst_el = max(worst_el, r_el / max(np.linalg.norm(b_el), 1e-300))
        worst_ms = max(worst_ms, r_ms / max(np.linalg.norm(b_ms), 1e-300))
        sup = (sel_el > 0.0) | (sel_ms > 0.0)
        keep_idx.append(cand[sup])
        w_el.append(sel_el[sup])
        w_ms.append(sel_ms[sup])
    keep = np.concatenate(keep_idx)
    out = QuadratureModel(rest=model.rest, point_nodes=model.point_nodes[keep], basis=model.basis[keep],
                          grad_basis=model.grad_basis[keep], weight=np.concatenate(w_el),
                          mass_weight=np.concatenate(w_ms), points=model.points[keep])
    stats = dict(p=p, elements=len(elements), points_before=model.num_points, points_after=out.num_points,
                 worst_moment_residual_elastic=float(worst_el), worst_moment_residual_mass=float(worst_ms))
    return out, stats
