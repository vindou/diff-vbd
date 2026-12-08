"""A coarse grid over each body, for two-level methods.

The coarse unknowns are the displacements of the nodes of a regular grid laid over each
body's rest bounding box. A node moves the fine vertices near it through a trilinear hat
function, so a coarse displacement ``c`` produces the smooth fine displacement ``P c``.
The coarse correction for a fine gradient ``g`` is the Newton step in that space,

    P (P^T H P)^-1 P^T g,

with the coarse Hessian ``P^T H P`` built once (``setup``) and reused (``apply``).

``setup`` builds it with one Hessian-vector product per coarse unknown. That is exact and
needs nothing from the energy but ``hvp``, and it is what the cost columns charge. A real
implementation would assemble the same matrix from element Hessians in one pass.
"""

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.nedo.graph import build_mesh_graph


def coarse_weights(rest, component, bodies: int, cells: int):
    """Trilinear hat functions of a regular grid over each body's rest bounding box.

    The grid has ``cells`` cells along the body's longest side and cells of the same size
    (at least one) along the others. Returns ``(M, V)``: one row per grid node that
    touches a vertex, a partition of unity on every body.
    """
    rest, component = np.asarray(rest, dtype=np.float64), np.asarray(component)
    rows = []
    for body in range(bodies):
        inside = component == body
        if not inside.any():
            continue
        low, high = rest[inside].min(axis=0), rest[inside].max(axis=0)
        extent = np.maximum(high - low, 1e-300)
        counts = np.maximum(1, np.round(extent / (extent.max() / cells))).astype(int)
        coordinate = (rest - low) / extent * counts  # in cells
        axes = [
            np.maximum(0.0, 1.0 - np.abs(coordinate[:, axis][None, :] - np.arange(counts[axis] + 1)[:, None]))
            for axis in range(3)
        ]
        weights = np.einsum("iv,jv,kv->ijkv", *axes).reshape(-1, rest.shape[0]) * inside[None, :]
        rows.append(weights[weights.sum(axis=1) > 0.0])
    return np.concatenate(rows)


def body_grid_weights(problem, cells: int):
    """``coarse_weights`` for every body of ``problem``: ``(M, V)`` as NumPy."""
    rest = np.asarray(problem.mesh.rest_positions)
    graph = build_mesh_graph(problem.mesh.tets, rest.shape[0])
    return coarse_weights(rest, graph.component, int(graph.num_components), cells)


def basis(weights, locked):
    """The ``3 M`` coarse modes as fine fields, ``(3 M, V, 3)``, zero on prescribed components."""
    eye = jnp.eye(3, dtype=weights.dtype)
    modes = (weights[:, None, :, None] * eye[None, :, None, :]).reshape(-1, weights.shape[1], 3)
    return jnp.where(locked[None], 0.0, modes)


def setup(env, x, weights, chunk: int = 32):
    """Pseudo-inverse of the coarse Hessian at ``x``: ``(3 M, 3 M)``.

    Directions of non-positive or negligible curvature are dropped, so the result is
    positive semi-definite and the correction it gives is never an ascent direction.
    """
    modes = basis(weights, env.locked)
    count = modes.shape[0]
    products = jax.lax.map(lambda mode: env.hvp(x, mode), modes, batch_size=chunk).reshape(count, -1)
    reduced = modes.reshape(count, -1) @ products.T
    reduced = 0.5 * (reduced + reduced.T)
    values, vectors = jnp.linalg.eigh(reduced)
    usable = values > 1.0e-10 * jnp.maximum(jnp.max(values), 0.0)
    inverse = jnp.where(usable, 1.0 / jnp.where(usable, values, 1.0), 0.0)
    return (vectors * inverse[None, :]) @ vectors.T


def apply(weights, inverse, gradient, locked):
    """The coarse Newton step for ``gradient``, as a fine field (to be subtracted)."""
    restricted = (weights @ jnp.where(locked, 0.0, gradient)).reshape(-1)
    coefficients = (inverse @ restricted).reshape(-1, 3)
    return jnp.where(locked, 0.0, weights.T @ coefficients)
