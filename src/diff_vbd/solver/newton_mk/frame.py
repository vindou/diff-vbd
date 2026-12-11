"""The contact frame: which part of the gradient a contact-limited solve can still remove.

A step with contact is a constrained minimisation: a vertex resting on a collider or held by a mesh
pair carries a gradient that is a reaction, not an error. The frame projects those parts out; the
*free residual* is the RMS of what is left, and it is what the solver's stop test and the megakernel
use. ``near_separations`` and ``probe_separations`` are the frame's two lengths, in separations
(``NewtonMkOptions``); the megakernel builds the same frame on the device from the same numbers.
"""

import dataclasses

import jax
import jax.numpy as jnp

from diff_vbd.solver.contact import dat
from diff_vbd.solver.contact.colliders import collider_normal, collider_signed_distance

#: Both lengths default to this many separations (the original, loose frame).
DEFAULT_SEPARATIONS = 10.0


def blocked_vertices(problem, position, gradient, query_radius, relaxation, separation, truncate=None,
                     *, probe_separations=DEFAULT_SEPARATIONS):
    """Vertices whose descent direction is obstructed by a contact right where they are.

    With a penalty that is too soft for an impact, vertices end up on DAT's floor and the
    step becomes a constrained minimisation: the unconstrained gradient cannot vanish
    there. This is the geometry-free test, used for mesh pairs; analytic colliders get a
    proper normal projection in ``contact_frame``.
    """
    length = jnp.sqrt(jnp.sum(gradient * gradient, axis=1))
    direction = -gradient / jnp.where(length > 0.0, length, 1.0)[:, None]
    _, ratios = (truncate or dat.truncate_displacement)(
        problem.contact.params,
        problem.contact.colliders,
        problem.contact.state,
        position,
        probe_separations * separation * direction,
        query_radius,
        relaxation,
        separation,
    )
    return (ratios < 0.5) & (length > 0.0)


def nearest_collider(colliders, position):
    """Signed distance to, and free-space normal of, each vertex's nearest analytic collider.

    ``(V,)`` and ``(V, 3)``. With no enabled collider the distance is infinite.
    """
    dtype = position.dtype

    def one_vertex(x):
        def one_collider(kind, normal, offset, center, radius, outside, enabled):
            distance = collider_signed_distance(x, kind, normal, offset, center, radius, outside)
            return jnp.where(enabled, distance, jnp.inf), collider_normal(x, kind, normal, center, outside)

        distances, normals = jax.vmap(one_collider)(
            colliders.kind, colliders.normal, colliders.offset, colliders.center, colliders.radius,
            colliders.outside, colliders.enabled,
        )
        distances = jnp.concatenate([distances, jnp.full((1,), jnp.inf, dtype)])
        normals = jnp.concatenate([normals, jnp.zeros((1, 3), dtype)])
        nearest = jnp.argmin(distances)
        return distances[nearest], normals[nearest]

    return jax.vmap(one_vertex)(position)



@dataclasses.dataclass(frozen=True)
class ContactFrame:
    """Which part of the gradient a contact-limited solve can still remove.

    ``active`` vertices sit on an analytic collider's floor with a descent direction that
    points into it: only the normal component of their gradient is a reaction. ``held``
    vertices are blocked by a mesh pair, where there is no single normal, and are left
    out whole.
    """

    active: object
    held: object
    normal: object
    room: object
    distance: object

    def project(self, vector):
        along = jnp.sum(vector * self.normal, axis=1, keepdims=True)
        vector = jnp.where(self.active[:, None], vector - along * self.normal, vector)
        return jnp.where(self.held[:, None], 0.0, vector)


#: A pair point whose share of the gap gradient is below this takes no normal from the pair (``mesh_contact``).
_MESH_MIN_WEIGHT = 0.05


def mesh_contact(problem, position, separation):
    """Per vertex, the tightest mesh pair's room and outward normal (review 27.5, ``:mn``).

    ``(room (V,), normal (V, 3))``; ``room`` is infinite for a vertex in no valid pair. A pair's
    gap is split evenly between its sides (DAT's split gives the moving side at least as much
    when the other side is still), so ``room = gap / 2 - separation`` is conservative. The normal
    is the pair's unit normal pointing away from the other side, as DAT's planes use it.
    """
    state = problem.contact.state
    num_vertices, dtype = position.shape[0], position.dtype
    inf = jnp.asarray(jnp.inf, dtype)

    def one(vertices, pair_type, valid):
        points = position[vertices]
        gap, gradient = dat._pair_gap_and_gradient(points, pair_type)
        side_a = dat._SIDE_A[pair_type].astype(dtype)
        sign = side_a - (1.0 - side_a)
        normal = side_a @ gradient
        normal = normal / jnp.sqrt(jnp.dot(normal, normal) + 1.0e-30)
        weights = jnp.abs(gradient @ normal)
        room = jnp.where(valid & (weights > _MESH_MIN_WEIGHT), 0.5 * gap - separation, inf)
        return sign[:, None] * normal[None, :], room

    outward, room = jax.vmap(one)(state.pair_vertices, state.pair_type, state.pair_valid)
    flat_vertices, flat_room, flat_outward = state.pair_vertices.reshape(-1), room.reshape(-1), outward.reshape(-1, 3)
    best = jnp.full((num_vertices,), inf).at[flat_vertices].min(flat_room)
    tightest = jnp.isfinite(flat_room) & (flat_room <= best[flat_vertices])
    normal = jnp.zeros((num_vertices, 3), dtype).at[flat_vertices].add(jnp.where(tightest[:, None], flat_outward, 0.0))
    length = jnp.sqrt(jnp.sum(normal * normal, axis=1, keepdims=True))
    return best, normal / jnp.where(length > 0.0, length, 1.0)


def contact_frame(problem, position, gradient, query_radius, relaxation, separation, truncate=None,
                  mesh_normals=False, *, near_separations=DEFAULT_SEPARATIONS,
                  probe_separations=DEFAULT_SEPARATIONS) -> ContactFrame:
    """The frame of the current iterate.

    With ``mesh_normals`` a vertex tight against a mesh pair
    and not against an analytic collider is treated as an analytic contact is: it gets the pair's
    normal and room, it is *active* when its gradient points into the pair, and projected Newton
    removes only the closing normal component and clips closing motion to the room. Without it,
    such a vertex is either free or held whole by the probe along -g, which Newton's direction can
    disagree with (the bowl stall of review 27.4).
    """
    distance, normal = nearest_collider(problem.contact.colliders, position)
    room = jnp.maximum(distance - separation, 0.0)
    near = room <= near_separations * separation
    blocked = blocked_vertices(problem, position, gradient, query_radius, relaxation, separation, truncate,
                               probe_separations=probe_separations)
    held = blocked & jnp.logical_not(near)
    if mesh_normals and problem.contact.state.pair_vertices.shape[0] > 0:
        mesh_room, mesh_normal = mesh_contact(problem, position, separation)
        tight = jnp.logical_not(near) & (mesh_room <= DEFAULT_SEPARATIONS * separation)
        tight = tight & problem.contact.params.enabled
        normal = jnp.where(tight[:, None], mesh_normal, normal)
        room = jnp.where(tight, jnp.maximum(mesh_room, 0.0), room)
        distance = jnp.where(tight, mesh_room + separation, distance)
        near = near | tight
        held = held & jnp.logical_not(tight)
    active = near & (jnp.sum(gradient * normal, axis=1) > 0.0)
    return ContactFrame(active, held, normal, room, distance)


def free_rms(gradient, frame):
    kept = frame.project(gradient)
    return jnp.sqrt(jnp.mean(kept * kept))
