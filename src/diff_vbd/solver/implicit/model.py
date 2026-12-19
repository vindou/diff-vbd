"""A discretisation given only by quadrature points: the common form of the SDF and tetrahedral models.

Every quadrature point ``q`` belongs to one element with ``K`` nodes. Displacement and deformation gradient there are

    u(X_q) = sum_k B_qk u_{n(q,k)},        F_q = I + sum_k u_{n(q,k)} (x) grad B_qk.

A linear tetrahedron is ``K = 4`` with one point at its centroid. A trilinear SDF cell is ``K = 8`` with any number of
points. The energy, gradient, projected Hessian products and block-diagonal preconditioner below are written once for
both, so the comparisons in the research programme use the same nonlinear and linear solver on both discretisations.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class QuadratureModel:
    rest: np.ndarray  #: (N, 3) node reference positions (grid nodes / Greville points / tet vertices)
    point_nodes: np.ndarray  #: (Q, K) int32 node of each point's k-th basis function
    basis: np.ndarray  #: (Q, K) basis values B_qk
    grad_basis: np.ndarray  #: (Q, K, 3) material gradients of B_qk
    weight: np.ndarray  #: (Q,) elastic quadrature weights (finite-cell alpha already applied)
    mass_weight: np.ndarray  #: (Q,) weights of the inertia and gravity integrals
    points: np.ndarray  #: (Q, 3) material positions of the points

    @property
    def num_nodes(self) -> int:
        return int(self.rest.shape[0])

    @property
    def num_points(self) -> int:
        return int(self.basis.shape[0])

    def volume(self) -> float:
        return float(np.sum(self.mass_weight))


def deformation_gradients(model: QuadratureModel, u: jnp.ndarray) -> jnp.ndarray:
    uq = u[model.point_nodes]  # (Q, K, 3)
    return jnp.eye(3, dtype=u.dtype) + jnp.einsum("qki,qkj->qij", uq, model.grad_basis)


def point_displacements(model: QuadratureModel, u: jnp.ndarray) -> jnp.ndarray:
    return jnp.einsum("qk,qki->qi", model.basis, u[model.point_nodes])


def scatter_points(model: QuadratureModel, per_point_node: jnp.ndarray) -> jnp.ndarray:
    """Sum ``(Q, K, 3)`` contributions into ``(N, 3)`` node values."""
    flat = per_point_node.reshape(-1, per_point_node.shape[-1])
    return jax.ops.segment_sum(flat, model.point_nodes.reshape(-1), num_segments=model.num_nodes)


def project_psd(c: jnp.ndarray) -> jnp.ndarray:
    """Clamp the eigenvalues of symmetric ``(..., 9, 9)`` matrices at zero."""
    c = 0.5 * (c + jnp.swapaxes(c, -1, -2))
    values, vectors = jnp.linalg.eigh(c)
    return jnp.einsum("...ij,...j,...kj->...ik", vectors, jnp.maximum(values, 0.0), vectors)
