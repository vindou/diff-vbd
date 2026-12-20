"""Tet kinematics primitives.

Two elements. The linear tetrahedron (4 nodes, one constant deformation gradient) is the default
everywhere. The quadratic tetrahedron (10 nodes: the 4 corners, then the 6 edge midpoints in the
order of ``TET10_EDGES``) is selected by a connectivity array with 10 columns; it exists because
the linear element locks as the material approaches incompressibility.

The quadratic element here is *subparametric*: its rest geometry is the straight-edged
tetrahedron of its corners, so the rest Jacobian is constant and the rest positions of the
mid-edge nodes do not enter the energy (they are, by construction of the mesh, the midpoints of
the corners). Displacements are quadratic. A derivative with respect to rest positions is
therefore a derivative with respect to the corners only.
"""

import jax
import jax.numpy as jnp
import numpy as np

#: The corner pair each mid-edge node of a quadratic tet sits between: nodes 4 to 9.
TET10_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))

_A, _B = 0.5854101966249685, 0.1381966011250105
#: Barycentric coordinates of the four quadrature points (degree 2: exact for the stiffness of a
#: straight-edged quadratic element in linear elasticity) and their weights, as fractions of the
#: volume.
TET10_QUADRATURE_POINTS = np.array([[_A, _B, _B, _B], [_B, _A, _B, _B], [_B, _B, _A, _B], [_B, _B, _B, _A]])
TET10_QUADRATURE_WEIGHTS = np.full(4, 0.25)


def tet10_shape_functions(barycentric) -> np.ndarray:
    """Values of the 10 shape functions at barycentric points ``(..., 4)``: ``(..., 10)``."""
    L = np.asarray(barycentric, dtype=np.float64)
    corners = L * (2.0 * L - 1.0)
    edges = np.stack([4.0 * L[..., a] * L[..., b] for a, b in TET10_EDGES], axis=-1)
    return np.concatenate([corners, edges], axis=-1)


def tet10_shape_derivatives(barycentric) -> np.ndarray:
    """``d N_a / d L_k`` at barycentric points ``(..., 4)``: ``(..., 10, 4)``."""
    L = np.asarray(barycentric, dtype=np.float64)
    out = np.zeros(L.shape[:-1] + (10, 4))
    for k in range(4):
        out[..., k, k] = 4.0 * L[..., k] - 1.0
    for node, (a, b) in enumerate(TET10_EDGES, start=4):
        out[..., node, a] = 4.0 * L[..., b]
        out[..., node, b] = 4.0 * L[..., a]
    return out


#: ``d N_a / d L_k`` at the quadrature points, ``(4, 10, 4)``.
TET10_QUADRATURE_DERIVATIVES = tet10_shape_derivatives(TET10_QUADRATURE_POINTS)


@jax.jit
def tet_edges_matrix(positions: jnp.ndarray) -> jnp.ndarray:
    """Return the edge matrix [x1-x0, x2-x0, x3-x0]."""
    return jnp.stack(
        [
            positions[1] - positions[0],
            positions[2] - positions[0],
            positions[3] - positions[0],
        ],
        axis=1,
    )


@jax.jit
def tet_volume(rest_positions: jnp.ndarray) -> jnp.ndarray:
    """Return tetrahedron rest volume."""
    dm = tet_edges_matrix(rest_positions)
    return jnp.abs(jnp.linalg.det(dm)) / 6.0


@jax.jit
def deformation_gradient(
    rest_positions: jnp.ndarray, deformed_positions: jnp.ndarray
) -> jnp.ndarray:
    """Return the deformation gradient F = Ds @ inv(Dm)."""
    dm = tet_edges_matrix(rest_positions)
    ds = tet_edges_matrix(deformed_positions)
    return ds @ jnp.linalg.inv(dm)


@jax.jit
def barycentric_gradients(rest_corners: jnp.ndarray) -> jnp.ndarray:
    """Gradients of the four barycentric coordinates of a tet with corners ``(4, 3)``: ``(4, 3)``."""
    inverse = jnp.linalg.inv(tet_edges_matrix(rest_corners))  # rows: grad L1, L2, L3
    return jnp.concatenate([-jnp.sum(inverse, axis=0, keepdims=True), inverse], axis=0)


@jax.jit
def tet10_deformation_gradients(rest_positions: jnp.ndarray, deformed_positions: jnp.ndarray) -> jnp.ndarray:
    """Deformation gradients of a quadratic tet at its quadrature points: ``(4, 3, 3)``.

    ``rest_positions`` and ``deformed_positions`` are ``(10, 3)``. Only the four corners of the
    rest positions are read (the element is subparametric: see the module docstring).
    """
    gradients = barycentric_gradients(rest_positions[:4])  # (4, 3): d L_k / d X_j
    shape = jnp.asarray(TET10_QUADRATURE_DERIVATIVES, dtype=deformed_positions.dtype) @ gradients  # (Q, 10, 3)
    return jnp.einsum("ai,qaj->qij", deformed_positions, shape)
