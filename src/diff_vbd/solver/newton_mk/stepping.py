"""Small pieces of a time step that the solver shares in spirit with the NeDO solver.

``diff_vbd.solver.nedo.solver`` has the same three functions; they are repeated here so that this
solver does not import the learned-solver stack (and Equinox) for them, and so that the parked NeDO
code stays untouched. Keep the two in step if either changes.
"""

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.contact import dat
from diff_vbd.solver.potential import variational_energy

#: Gradient of the incremental potential with respect to the positions.
objective_gradient = jax.grad(variational_energy, argnums=1)


def tracks_pairs(problem) -> bool:
    """Whether mesh-mesh pairs are detected at all (as opposed to analytic colliders)."""
    return bool(problem.contact.params.enabled) and problem.contact.surface_triangles.shape[0] > 0


@jax.jit
def adaptive_initial_guess(problem, state, previous_velocity):
    """The adaptive initialisation of VBD (Chen et al. 2024).

    The inertial prediction with the external acceleration scaled per vertex by how much the vertex
    actually accelerated along it over the previous step, clamped to ``[0, |a|]``. The initial guess
    only: the objective keeps the unmodified inertial target.
    """
    dt = problem.solver.dt
    external = problem.solver.external_acceleration
    magnitude = jnp.sqrt(jnp.sum(external * external, axis=1))
    direction = external / jnp.where(magnitude > 0.0, magnitude, 1.0)[:, None]
    acceleration = (state.velocity - previous_velocity) / dt
    along = jnp.clip(jnp.sum(acceleration * direction, axis=1), 0.0, magnitude)
    return state.position + dt * state.velocity + dt**2 * along[:, None] * direction


@jax.jit
def truncate_from_anchor(problem, anchor, target, query_radius, relaxation, separation):
    """``target`` pulled back along ``target - anchor`` to where DAT allows: ``(position, min ratio)``."""
    truncated, ratios = dat.truncate_displacement(
        problem.contact.params, problem.contact.colliders, problem.contact.state, anchor, target - anchor,
        query_radius, relaxation, separation,
    )
    return anchor + truncated, jnp.min(ratios)


def connected_components(tets, num_vertices: int) -> np.ndarray:
    """Body index of every vertex, by minimum-label propagation over the mesh edges (NumPy)."""
    tets = np.asarray(tets, dtype=np.int64)
    tets = tets.reshape(-1, 10 if tets.ndim == 2 and tets.shape[1] == 10 else 4)
    corners = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    if tets.shape[1] == 10:  # quadratic tets: each mid-edge node also hangs on a corner of its edge
        corners = np.concatenate([corners, np.array([[0, 4], [1, 5], [0, 6], [0, 7], [1, 8], [2, 9]])])
    edges = np.sort(tets[:, corners].reshape(-1, 2), axis=1)
    edges = np.unique(edges, axis=0) if edges.size else edges.reshape(0, 2)
    labels = np.arange(num_vertices, dtype=np.int64)
    if edges.size:
        while True:
            low = np.minimum(labels[edges[:, 0]], labels[edges[:, 1]])
            updated = labels.copy()
            np.minimum.at(updated, edges[:, 0], low)
            np.minimum.at(updated, edges[:, 1], low)
            updated = updated[updated]  # pointer jumping: shortens long chains quickly
            if np.array_equal(updated, labels):
                break
            labels = updated
    _, compact = np.unique(labels, return_inverse=True)
    return compact.astype(np.int32)
