"""Divide and Truncate (DAT): per-vertex, penetration-free truncation of a displacement.

Chen, Hsu, Ayman and Macklin, "Divide and Truncate: A Penetration and Inversion Free
Framework for Coupled Multi-physics Systems" (SIGGRAPH 2026), in its planar form. This is
the truncation the NeDO solver interleaves with its learned iterations.

**The idea.** For every nearby primitive pair, put a plane between the two closest points
and give each side one half-space. A vertex may move anywhere inside every half-space it
has been given; a move that would leave one is scaled back along its own ray. Two sides
that both stay inside their half-spaces cannot have met -- the plane is still between
them -- and a triangle or an edge stays on its side whenever its vertices do, because a
half-space is convex. So the guarantee is per *pair*, but the price is paid per *vertex*:
each vertex gets its own scale factor, and one vertex pressed against an obstacle does not
slow the rest of the mesh. That is the difference from ``ccd.filter_sweep``, which scales
the whole mesh by one number.

**What is truncated.** The displacement *accumulated since the last collision detection*,
measured from the positions recorded at that detection (the "anchor"), exactly as in the
paper's Algorithm 3 and its reference implementation: planes are built at the anchor, the
candidate state is ``anchor + displacement``, and the result is
``anchor + truncated displacement``. Every iterate is therefore separated from the anchor
geometry by the planes of *that* evaluation, which is all the argument needs.

**Where the plane goes.** Along the line between the closest points, splitting the gap in
proportion to how fast each side is approaching it, so a moving vertex facing a static
triangle gets most of the room. (The paper's Eq. 11 reads the other way round as
typeset -- it would give a moving vertex *no* room against a static triangle,
contradicting its own text -- so the split here follows the reference implementation,
including its floor of 5% of the gap per side.)

**The pair set must be complete**, and DAT's second truncation is what makes it so. Pairs
are detected out to a query radius ``r_q``; a pair further apart than that has no plane.
Capping every vertex's accumulated displacement at ``0.5 * gamma * r_q`` means such a pair
closes by at most ``gamma * r_q < r_q`` and cannot touch before the next detection.

**Analytic colliders** are not in either paper; both treat every obstacle as a mesh. Here
a plane or the outside of a sphere is a static side with a known tangent half-space, so
the vertex is given the whole gap. The *inside* of a sphere is a ball, not a half-space
(a tangent plane would be unsafe there), so the ray is cut against the ball itself.

Nothing here is differentiated: a truncation factor is a step bound, not a force.
"""

import jax
import jax.numpy as jnp

from diff_vbd.model import ColliderData, ContactParams, ContactState
from diff_vbd.solver.contact.colliders import COLLIDER_KINDS, collider_normal, collider_signed_distance
from diff_vbd.solver.contact.distances import distance_from_squared, pair_distance_sq

#: The relaxation ratio gamma of the paper: a truncated vertex stops at this fraction of
#: the way to its plane, so it approaches a contact geometrically but never reaches it.
#: 0.85 is the value NeDO states ("half of 85% of the collision query radius") and the
#: reference implementation's default.
DEFAULT_RELAXATION = 0.85

# Smallest share of a gap either side of a pair is given, as in the reference
# implementation. Without it a side that is momentarily not approaching gets a plane on
# its own surface, and is then frozen in the normal direction until the next detection.
_MIN_GAP_FRACTION = 0.05

# Which of a pair's four stacked points belong to its first primitive ("side A"): the
# vertex of a vertex-triangle pair, the first edge of an edge-edge pair. Indexed by
# ``detection.PAIR_TYPES``.
_SIDE_A = jnp.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])


def _pair_gap(pair_positions: jnp.ndarray, pair_type: jnp.ndarray) -> jnp.ndarray:
    return distance_from_squared(pair_distance_sq(pair_positions, pair_type))


# The gradient of a pair's gap w.r.t. its four points is ``w_k * n``: the unit normal
# between the closest points times each point's signed barycentric weight. Normal and
# closest points therefore both come out of the one distance function detection and the
# energies already use, so the planes cannot disagree with them about where a contact is.
# (``friction.pair_friction_energy`` relies on the same identity and argues its exactness.)
_pair_gap_and_gradient = jax.value_and_grad(_pair_gap)


def _relaxed_ratio(room: jnp.ndarray, closing: jnp.ndarray, relaxation: jnp.ndarray):
    """Return the truncation factor for a point with ``room`` to its plane.

    ``closing`` is how far the full displacement moves the point *towards* the plane
    (positive means approaching). The ray reaches the plane at ``t_i = room / closing``;
    the paper's Eq. 16 keeps the step when ``t_i >= 1 / gamma`` and otherwise takes
    ``gamma * t_i``. The two branches meet at 1, so the factor is continuous in the
    displacement.
    """
    approaching = closing > 0.0
    hit = jnp.maximum(room, 0.0) / jnp.where(approaching, closing, 1.0)
    ratio = jnp.where(hit * relaxation >= 1.0, 1.0, relaxation * hit)
    return jnp.where(approaching, ratio, 1.0)


@jax.jit
def pair_truncation_ratios(
    anchor_pair_positions: jnp.ndarray,
    pair_displacements: jnp.ndarray,
    pair_type: jnp.ndarray,
    valid: jnp.ndarray,
    relaxation: jnp.ndarray,
    separation: jnp.ndarray,
) -> jnp.ndarray:
    """Return the four truncation factors one primitive pair asks of its vertices.

    ``anchor_pair_positions`` and ``pair_displacements`` are (4, 3), stacked as everywhere
    else in the contact code: the vertex then the triangle, or the two edges back to back.
    ``separation`` is a small positive distance each side must keep from the plane, so
    two sides that are both truncated all the way still do not touch.
    """
    dtype = anchor_pair_positions.dtype
    gap, gradient = _pair_gap_and_gradient(anchor_pair_positions, pair_type)
    side_a = _SIDE_A[pair_type].astype(dtype)  # (4,) 1 for the first primitive
    side_b = 1.0 - side_a
    sign = side_a - side_b  # each point's outward direction is ``sign * normal``

    # Side A's weights sum to one, so its gradient rows sum to the normal itself, pointing
    # from B's closest point towards A's.
    normal = side_a @ gradient
    normal = normal / jnp.sqrt(jnp.dot(normal, normal) + 1.0e-30)
    weights = gradient @ normal  # (4,): positive on A, negative on B
    support_b = (-weights * side_b) @ anchor_pair_positions  # B's closest point

    # How far each point's displacement carries it towards the other side.
    closing = -sign * (pair_displacements @ normal)
    approach = jnp.maximum(closing, 0.0)
    approach_a = jnp.max(approach * side_a)
    approach_b = jnp.max(approach * side_b)
    total = approach_a + approach_b

    safe_gap = jnp.maximum(gap, 1.0e-30)
    fraction_b = jnp.where(
        (total > 0.0) & (gap >= 2.0 * separation),
        approach_b / jnp.where(total > 0.0, total, 1.0),
        0.5,
    )
    minimum = jnp.minimum(jnp.maximum(_MIN_GAP_FRACTION, separation / safe_gap), 0.5)
    fraction_b = jnp.clip(fraction_b, minimum, 1.0 - minimum)
    plane_point = support_b + fraction_b * gap * normal

    room = sign * ((anchor_pair_positions - plane_point) @ normal) - separation
    ratios = _relaxed_ratio(room, closing, relaxation)
    return jnp.where(valid, ratios, jnp.ones_like(ratios))


@jax.jit
def collider_truncation_ratio(
    colliders: ColliderData,
    anchor_position: jnp.ndarray,
    displacement: jnp.ndarray,
    relaxation: jnp.ndarray,
    separation: jnp.ndarray,
) -> jnp.ndarray:
    """Return one vertex's truncation factor against every analytic collider."""
    dtype = anchor_position.dtype
    one = jnp.ones((), dtype)

    def one_collider(kind, normal, offset, center, radius, outside, enabled):
        def half_space():
            # A plane, or the outside of a sphere: the obstacle lies wholly behind its
            # tangent plane at the closest point, and it does not move, so the vertex
            # keeps the entire gap.
            distance = collider_signed_distance(
                anchor_position, kind, normal, offset, center, radius, outside
            )
            direction = collider_normal(anchor_position, kind, normal, center, outside)
            return _relaxed_ratio(
                distance - separation, -jnp.dot(direction, displacement), relaxation
            )

        def ball():
            # The inside of a sphere: the allowed region is the ball, so cut the ray
            # against it. With ``o`` inside the ball the discriminant is non-negative
            # and the positive root is the exit point.
            limit = jnp.maximum(radius - separation, 0.0)
            origin = anchor_position - center
            a = jnp.dot(displacement, displacement)
            b = jnp.dot(origin, displacement)
            c = jnp.minimum(jnp.dot(origin, origin) - limit * limit, 0.0)
            moving = a > 0.0
            safe_a = jnp.where(moving, a, 1.0)
            hit = (-b + jnp.sqrt(jnp.maximum(b * b - safe_a * c, 0.0))) / safe_a
            ratio = jnp.where(hit * relaxation >= 1.0, 1.0, relaxation * hit)
            return jnp.where(moving, ratio, 1.0)

        contained = (kind == COLLIDER_KINDS["SPHERE"]) & jnp.logical_not(outside)
        ratio = jax.lax.cond(contained, ball, half_space)
        return jnp.where(enabled, ratio, one)

    ratios = jax.vmap(one_collider)(
        colliders.kind,
        colliders.normal,
        colliders.offset,
        colliders.center,
        colliders.radius,
        colliders.outside,
        colliders.enabled,
    )
    return jnp.min(jnp.concatenate([ratios, one[None]]))


@jax.jit
def truncation_ratios(
    params: ContactParams,
    colliders: ColliderData,
    state: ContactState,
    anchor_positions: jnp.ndarray,
    displacement: jnp.ndarray,
    relaxation: jnp.ndarray,
    separation: jnp.ndarray,
) -> jnp.ndarray:
    """Return the planar truncation factor of every vertex, in ``[0, 1]``.

    The minimum over every plane the vertex has been given: one per mesh-mesh pair it
    belongs to, one per analytic collider.
    """
    dtype = anchor_positions.dtype
    num_vertices = anchor_positions.shape[0]

    ratios = jax.vmap(
        lambda anchor, move: collider_truncation_ratio(
            colliders, anchor, move, relaxation, separation
        )
    )(anchor_positions, displacement)

    # Static branch, as throughout the contact code: an analytic-collider-only problem
    # has no pair buffers, and XLA rejects a gather from a zero-length axis.
    if state.pair_vertices.shape[0] > 0:
        pair_ratios = jax.vmap(
            lambda vertices, pair_type, valid: pair_truncation_ratios(
                anchor_positions[vertices],
                displacement[vertices],
                pair_type,
                valid,
                relaxation,
                separation,
            )
        )(state.pair_vertices, state.pair_type, state.pair_valid)
        # A padded slot points at vertex 0 with a factor of exactly 1, which a minimum
        # ignores -- so, unlike a scatter-*set*, padding needs no redirection here.
        ratios = ratios.at[state.pair_vertices.reshape(-1)].min(pair_ratios.reshape(-1))

    ratios = jnp.clip(ratios, 0.0, 1.0)
    return jnp.where(params.enabled, ratios, jnp.ones((num_vertices,), dtype))


@jax.jit
def truncate_displacement(
    params: ContactParams,
    colliders: ColliderData,
    state: ContactState,
    anchor_positions: jnp.ndarray,
    displacement: jnp.ndarray,
    query_radius: jnp.ndarray,
    relaxation: jnp.ndarray,
    separation: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Truncate a displacement accumulated since the anchor; return it and the factors.

    Two truncations, in the paper's order: the planar one above, then a cap of
    ``0.5 * relaxation * query_radius`` on each vertex's displacement *length*. The cap
    is what keeps the pair set complete between detections -- see the module docstring --
    and it is applied whenever mesh-mesh pairs are being tracked at all.
    """
    ratios = jax.lax.stop_gradient(
        truncation_ratios(
            params, colliders, state, anchor_positions, displacement, relaxation, separation
        )
    )
    truncated = ratios[:, None] * displacement

    if state.pair_vertices.shape[0] > 0:
        limit = 0.5 * relaxation * query_radius
        length = jnp.sqrt(jnp.sum(truncated * truncated, axis=1))
        scale = jax.lax.stop_gradient(
            jnp.where(length > limit, limit / jnp.where(length > 0.0, length, 1.0), 1.0)
        )
        scale = jnp.where(params.enabled, scale, jnp.ones_like(scale))
        truncated = scale[:, None] * truncated
        ratios = ratios * scale
    return truncated, ratios
