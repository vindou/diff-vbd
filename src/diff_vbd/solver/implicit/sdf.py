"""Analytic signed distance functions for reference geometry.

Each constructor returns a function ``phi(points) -> distances`` on ``(M, 3)`` arrays, negative inside. They are
written with ``jax.numpy`` so that later phases can differentiate with respect to shape parameters. The grid builder
only relies on the Lipschitz-1 property (``|phi(x) - phi(y)| <= |x - y|``), which exact SDFs and their unions,
intersections and differences satisfy. ``smooth_union`` with blend radius ``k`` stays Lipschitz-1 but is a lower bound
on the true distance near the blend, which keeps the cell classification conservative.
"""

from typing import Callable

import jax.numpy as jnp

SDF = Callable[[jnp.ndarray], jnp.ndarray]


def box(center, half) -> SDF:
    center, half = jnp.asarray(center, float), jnp.asarray(half, float)

    def phi(p):
        q = jnp.abs(p - center) - half
        m = jnp.maximum(q, 0.0)
        n2 = jnp.sum(m * m, axis=-1)
        # safe norm: the gradient of |m| at m = 0 (every interior point) would be NaN
        outside = jnp.where(n2 > 0.0, jnp.sqrt(jnp.where(n2 > 0.0, n2, 1.0)), 0.0)
        return outside + jnp.minimum(jnp.max(q, axis=-1), 0.0)

    return phi


def sphere(center, radius) -> SDF:
    center = jnp.asarray(center, float)
    return lambda p: jnp.linalg.norm(p - center, axis=-1) - radius


def torus(center, major, minor) -> SDF:
    """A torus around the z axis through ``center``."""
    center = jnp.asarray(center, float)

    def phi(p):
        d = p - center
        ring = jnp.linalg.norm(d[..., :2], axis=-1) - major
        return jnp.sqrt(ring**2 + d[..., 2] ** 2) - minor

    return phi


def capsule(a, b, radius) -> SDF:
    a, b = jnp.asarray(a, float), jnp.asarray(b, float)

    def phi(p):
        pa, ba = p - a, b - a
        t = jnp.clip((pa @ ba) / (ba @ ba), 0.0, 1.0)
        return jnp.linalg.norm(pa - t[..., None] * ba, axis=-1) - radius

    return phi


def union(*parts: SDF) -> SDF:
    return lambda p: jnp.min(jnp.stack([f(p) for f in parts]), axis=0)


def intersection(*parts: SDF) -> SDF:
    return lambda p: jnp.max(jnp.stack([f(p) for f in parts]), axis=0)


def subtract(a: SDF, b: SDF) -> SDF:
    return lambda p: jnp.maximum(a(p), -b(p))


def smooth_union(a: SDF, b: SDF, k: float) -> SDF:
    """Polynomial smooth minimum (blend radius ``k``)."""

    def phi(p):
        da, db = a(p), b(p)
        h = jnp.clip(0.5 + 0.5 * (db - da) / k, 0.0, 1.0)
        return db * (1.0 - h) + da * h - k * h * (1.0 - h)

    return phi


def gyroid_level(period: float):
    """``g(x) = sin kx cos ky + sin ky cos kz + sin kz cos kx`` with ``k = 2 pi / period`` (not a distance)."""
    k = 2.0 * jnp.pi / period

    def g(p):
        x, y, z = k * p[..., 0], k * p[..., 1], k * p[..., 2]
        return jnp.sin(x) * jnp.cos(y) + jnp.sin(y) * jnp.cos(z) + jnp.sin(z) * jnp.cos(x)

    return g


def sheet_gyroid(period: float, c: float) -> SDF:
    """The sheet gyroid ``{|g| <= c}`` as a 1-Lipschitz function ``(|g| - c) / (sqrt(3) k)``.

    ``|grad g| <= sqrt(3) k``: the x component is ``k (cos x cos y - sin x sin z)``, and by Cauchy-Schwarz its square is
    at most ``k^2 (cos^2 x + sin^2 x)(cos^2 y + sin^2 z) = k^2 (cos^2 y + sin^2 z)``; the three cyclic bounds sum to
    ``3 k^2``. The bound is attained (e.g. at the origin, where grad g = k (1, 1, 1)). This is half the cruder per-component
    bound ``2 sqrt(3) k``, so the function is twice as tight a distance bound and still 1-Lipschitz: cell classification
    by the Lipschitz test stays conservative. It is only a lower bound on the distance
    to the surface, and must not be used as a contact gap without a closest-point refinement or a certified bound.
    Intersect with a box (``intersection``) to make a finite body.
    """
    k = 2.0 * jnp.pi / period
    g = gyroid_level(period)
    scale = jnp.sqrt(3.0) * k
    return lambda p: (jnp.abs(g(p)) - c) / scale


def gyroid_wall_thickness(period: float, c: float, samples: int = 200000, seed: int = 0) -> float:
    """Mean sheet thickness ``2c / |grad g|`` over points near the mid-surface ``g = 0`` (first-order estimate)."""
    import jax
    import numpy as np

    g = gyroid_level(period)
    grad = jax.vmap(jax.grad(lambda p: g(p)))
    p = np.random.default_rng(seed).uniform(0.0, period, (samples, 3))
    near = np.abs(np.asarray(g(jnp.asarray(p)))) < 0.02
    norms = np.linalg.norm(np.asarray(grad(jnp.asarray(p[near]))), axis=1)
    return float(np.mean(2.0 * c / norms))
