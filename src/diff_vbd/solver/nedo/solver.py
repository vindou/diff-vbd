"""The NeDO solver: learned iterations on the incremental potential, DAT-truncated.

One timestep follows Algorithm 1 of the paper:

    Y        <- x + h v + h^2 a                      the inertial target of G
    anchor   <- x;  detect contact pairs within r_q of the anchor
    x^(0)    <- DAT(adaptive initial guess)
    repeat K times:
        if any vertex is r_q * gamma / 2 from the anchor:  anchor <- x;  re-detect
        g        <- grad G(x)
        dx, s    <- network(g, gradient history, update history)
        x        <- DAT(x + dx)
        s, history  <- corrected with the displacement actually applied
    v <- (x - x_start) / h

**The split between host and device** is the same one the rest of the package uses.
Detection is combinatorial and runs in Python; one iteration -- gradient, network,
truncation, history -- is a single jitted function. The loop over iterations therefore
lives on the host, which costs one scalar read-back per iteration (the anchor travel that
decides re-detection).

**What is the solver's and what is the network's.** Everything in this file is ordinary
numerical plumbing and is exercised in the tests with a hand-written stand-in for the
network. The network only ever supplies a direction per vertex and a log-scale per body.

Deviations from the paper, all forced by this package rather than chosen:

* Dirichlet vertices. The paper drives an animated body through springs; here prescribed
  components are moved straight to their targets, *through* the truncation -- so, as in
  DAT, a prescribed vertex that would be pushed into contact lags its target instead.
* Rigid regions are not supported: a per-vertex truncation does not preserve rigidity.
* The correction of the scale after truncation is not specified in the paper; see
  ``nedo_iteration``.
"""

import dataclasses
import functools
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.model import ContactState, SimulationProblem, SimulationState
from diff_vbd.setup.boundary_conditions import evaluate_dirichlet_targets
from diff_vbd.solver.contact import dat
from diff_vbd.solver.contact.colliders import collider_signed_distance
from diff_vbd.solver.contact.detection import detect_contact_pairs
from diff_vbd.solver.nedo.graph import MeshGraph, build_mesh_graph
from diff_vbd.solver.potential import variational_energy
from diff_vbd.solver.stepping import StepResult, predict_inertial_target, update_velocity

#: s^(0,-1) in the paper: 1e-4, in the paper's metres on metre-sized garments. Here it is
#: taken relative to the mesh so the starting point does not depend on the unit system;
#: the scale adapts multiplicatively from the first iteration either way.
INITIAL_SCALE_FRACTION = 1.0e-4

#: r_q / r_c. The paper's scenes use query radii of 6-12 mm against contact radii of
#: 1-5 mm; 3.5 is its most common pairing (7 mm against 2 mm).
QUERY_RADIUS_FACTOR = 3.5

# A body whose update was truncated away entirely would otherwise have its scale set to
# zero, and a zero scale can never recover: the network only ever multiplies it.
_MIN_SCALE_CORRECTION = 0.1

# Guard rails around the learned scale. The network multiplies the scale by ``exp(l)``
# every iteration and nothing in its training bounds the product, so over a long rollout
# it can run away in either direction: a body in free fall (nothing to solve) has its
# scale walked down step after step, and a scale of 1e-17 next to a millimetre-sized
# update in the history is a feature of 1e14 and an infinite output one layer later.
# None of these binds in ordinary operation.
#: Largest |l| honoured in one iteration: a factor of about 55 either way.
MAX_LOG_SCALE_STEP = 4.0
#: The scale stays within these multiples of its starting value. The lower end is far
#: below anything a float64 solve can use; the upper end is the size of the mesh.
SCALE_RANGE = (1.0e-10, 1.0e4)
#: Bound on the normalised update-history features (ordinarily of order one).
MAX_UPDATE_FEATURE = 1.0e2

_TINY = 1.0e-30

_objective_gradient = jax.grad(variational_energy, argnums=1)


@dataclasses.dataclass(frozen=True)
class NedoOptions:
    """Run-time settings of the solver. ``None`` means "derive it from the problem"."""

    #: Starting step scale. Default: ``INITIAL_SCALE_FRACTION`` x the rest bounding box.
    initial_scale: float | None = None
    #: Collision query radius r_q. Default: ``QUERY_RADIUS_FACTOR`` x ``contact.d_hat``.
    query_radius: float | None = None
    #: DAT relaxation ratio gamma.
    relaxation: float = dat.DEFAULT_RELAXATION
    #: Distance each side keeps from a division plane. Default: ``1e-4 * d_hat``, which
    #: stays above the floor below which detection reports a pair as intersecting.
    separation: float | None = None
    #: A body whose gradient RMS is below this multiple of machine epsilon times the
    #: problem's force scale is treated as converged and not updated. See
    #: ``force_scale``.
    convergence_factor: float = 1.0e3


class NedoCarry(eqx.Module):
    """What NeDO remembers between iterations *and* between timesteps.

    The paper carries the scale and both histories across timesteps; only the very first
    step starts from zeros. Histories are stored raw, most recent first, and normalised
    when the features are built -- gradients by the current gradient's RMS, updates by
    the previous scale -- because both normalisers change every iteration.
    """

    scale: jnp.ndarray  # (B,) one per connected body
    gradient_history: jnp.ndarray  # (k_his, V, 3)
    update_history: jnp.ndarray  # (k_his, V, 3)
    previous_velocity: jnp.ndarray  # (V, 3), for the adaptive initial guess
    gradient_floor: jnp.ndarray  # scalar: below this RMS a body counts as converged
    scale_bounds: jnp.ndarray  # (2,): the scale is kept inside [lower, upper]
    graph: MeshGraph


class IterationInfo(NamedTuple):
    gradient_rms: jnp.ndarray  # RMS of the free-DOF gradient *before* the update
    min_ratio: jnp.ndarray  # smallest DAT truncation factor
    anchor_travel: jnp.ndarray  # farthest any vertex now is from the anchor


def build_features(
    graph: MeshGraph,
    gradient: jnp.ndarray,
    carry: NedoCarry,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the node features ``(V, 3 + 6 k_his)`` and a per-body "has a gradient" flag.

    Eq. 3 of the paper, with its normalisation: every gradient in the window is divided
    by the RMS of the *current* gradient (so their relative magnitudes survive), and every
    earlier update by the previous scale. RMS and scale are per body, matching the
    paper's independent inference per object.

    A body whose gradient is at rounding level is at a stationary point. This matters
    more here than in an ordinary solver, *because* of the normalisation: dividing by the
    RMS turns a gradient of pure rounding noise into unit-sized input, and the network
    would answer it with a full-sized step. So below ``carry.gradient_floor`` the
    features are zero and the flag tells the caller to skip the body's update, which
    makes an equilibrium a fixed point of the iteration rather than a noise amplifier.
    """
    component = graph.component
    mean_square = graph.component_mean(jnp.sum(gradient * gradient, axis=1)) / 3.0
    rms = jnp.sqrt(mean_square)
    live = rms > jnp.maximum(carry.gradient_floor, _TINY)
    inverse_rms = jnp.where(live, 1.0 / jnp.where(live, rms, 1.0), 0.0)[component]
    inverse_scale = (1.0 / carry.scale)[component]

    history_length = carry.gradient_history.shape[0]
    blocks = [gradient * inverse_rms[:, None]]
    blocks += [
        carry.gradient_history[j] * inverse_rms[:, None] for j in range(history_length)
    ]
    blocks += [
        jnp.clip(
            carry.update_history[j] * inverse_scale[:, None],
            -MAX_UPDATE_FEATURE,
            MAX_UPDATE_FEATURE,
        )
        for j in range(history_length)
    ]
    return jnp.concatenate(blocks, axis=1), live


def propose_update(
    network, graph: MeshGraph, gradient: jnp.ndarray, carry: NedoCarry
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """One network call: the candidate update (Eq. 9) and the new scale (Eq. 8).

    ``network`` is anything callable as ``network(features, graph)`` returning a direction
    per vertex and a log-scale per body. This is the whole interface between the learned
    part and the solver, and the only function training differentiates through.
    """
    features, live = build_features(graph, gradient, carry)
    direction, log_scale = network(features, graph)
    direction = direction.astype(gradient.dtype)
    log_scale = jnp.clip(
        log_scale.astype(carry.scale.dtype), -MAX_LOG_SCALE_STEP, MAX_LOG_SCALE_STEP
    )
    scale = jnp.clip(
        carry.scale * jnp.exp(log_scale), carry.scale_bounds[0], carry.scale_bounds[1]
    )
    scale = jnp.where(live, scale, carry.scale)
    update = scale[graph.component][:, None] * direction
    update = jnp.where(live[graph.component][:, None], update, 0.0)
    return update, scale


def _free_norm(graph: MeshGraph, values: jnp.ndarray) -> jnp.ndarray:
    return jnp.sqrt(graph.component_mean(jnp.sum(values * values, axis=1)))


@jax.jit
def nedo_iteration(
    network,
    problem: SimulationProblem,
    carry: NedoCarry,
    position: jnp.ndarray,
    inertial_target: jnp.ndarray,
    step_start: jnp.ndarray,
    prescribed_position: jnp.ndarray,
    anchor: jnp.ndarray,
    query_radius: jnp.ndarray,
    relaxation: jnp.ndarray,
    separation: jnp.ndarray,
) -> tuple[jnp.ndarray, NedoCarry, IterationInfo]:
    """One NeDO iteration: gradient, network, DAT truncation, history.

    Lines 12-21 of the paper's Algorithm 1. The truncation acts on the displacement
    accumulated since ``anchor`` (see ``contact.dat``), so the new position is the anchor
    plus the truncated total, and the *applied* update is whatever that leaves.

    After truncation the history takes the applied update, not the proposed one, and the
    scale is corrected -- the paper says both but gives no formula for the second. Here
    each body's scale is multiplied by ``|applied| / |proposed|`` over its free DOFs
    (never above 1, and floored so a fully blocked body can still recover): the scale
    then describes the step that was actually taken, which is what the next iteration's
    update history is normalised by.
    """
    locked = problem.boundary_conditions.dirichlet_component_mask
    graph = carry.graph

    gradient = _objective_gradient(problem, position, inertial_target, step_start)
    # At a prescribed component the gradient is the constraint reaction, not a descent
    # direction. It must not reach the network, nor inflate the RMS everything else is
    # normalised by.
    gradient = jnp.where(locked, 0.0, gradient)
    gradient_rms = jnp.sqrt(jnp.mean(gradient * gradient))

    update, scale = propose_update(network, graph, gradient, carry)
    # Prescribed components head straight for their targets, through the truncation.
    update = jnp.where(locked, prescribed_position - position, update)

    truncated, ratios = dat.truncate_displacement(
        problem.contact.params,
        problem.contact.colliders,
        problem.contact.state,
        anchor,
        position + update - anchor,
        query_radius,
        relaxation,
        separation,
    )
    new_position = anchor + truncated
    applied = jnp.where(locked, 0.0, new_position - position)
    proposed = jnp.where(locked, 0.0, update)

    proposed_norm = _free_norm(graph, proposed)
    correction = jnp.where(
        proposed_norm > _TINY,
        _free_norm(graph, applied) / jnp.where(proposed_norm > _TINY, proposed_norm, 1.0),
        1.0,
    )
    scale = jnp.maximum(
        scale * jnp.clip(correction, _MIN_SCALE_CORRECTION, 1.0), carry.scale_bounds[0]
    )

    new_carry = NedoCarry(
        scale=scale,
        gradient_history=jnp.concatenate(
            [gradient[None], carry.gradient_history[:-1]], axis=0
        ),
        update_history=jnp.concatenate(
            [applied[None], carry.update_history[:-1]], axis=0
        ),
        previous_velocity=carry.previous_velocity,
        gradient_floor=carry.gradient_floor,
        scale_bounds=carry.scale_bounds,
        graph=graph,
    )
    travel = new_position - anchor
    info = IterationInfo(
        gradient_rms=gradient_rms,
        min_ratio=jnp.min(ratios),
        anchor_travel=jnp.sqrt(jnp.max(jnp.sum(travel * travel, axis=1))),
    )
    return new_position, new_carry, info


@jax.jit
def adaptive_initial_guess(
    problem: SimulationProblem,
    state: SimulationState,
    previous_velocity: jnp.ndarray,
) -> jnp.ndarray:
    """The adaptive initialisation of VBD (Chen et al. 2024), which the paper starts from.

    The inertial prediction, but with the external acceleration scaled per vertex by how
    much the vertex actually accelerated along it over the previous step, clamped to
    ``[0, |a|]``. A body in free fall starts at its full inertial target; a body resting
    on something starts where inertia alone would leave it, instead of a gravity step
    into the support that the solve then has to undo.

    This is the *initial guess* only. The objective keeps the unmodified inertial target.
    """
    dt = problem.solver.dt
    external = problem.solver.external_acceleration
    magnitude = jnp.sqrt(jnp.sum(external * external, axis=1))
    direction = external / jnp.where(magnitude > 0.0, magnitude, 1.0)[:, None]
    acceleration = (state.velocity - previous_velocity) / dt
    along = jnp.clip(jnp.sum(acceleration * direction, axis=1), 0.0, magnitude)
    return state.position + dt * state.velocity + dt**2 * along[:, None] * direction


@jax.jit
def _truncate_from_anchor(
    problem: SimulationProblem,
    anchor: jnp.ndarray,
    target: jnp.ndarray,
    query_radius: jnp.ndarray,
    relaxation: jnp.ndarray,
    separation: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    truncated, ratios = dat.truncate_displacement(
        problem.contact.params,
        problem.contact.colliders,
        problem.contact.state,
        anchor,
        target - anchor,
        query_radius,
        relaxation,
        separation,
    )
    return anchor + truncated, jnp.min(ratios)


@jax.jit
def _lowest_collider_distance(colliders, positions: jnp.ndarray) -> jnp.ndarray:
    """The smallest signed distance from any vertex to any enabled analytic collider."""

    def one_vertex(position):
        distances = jax.vmap(
            lambda kind, normal, offset, center, radius, outside: collider_signed_distance(
                position, kind, normal, offset, center, radius, outside
            )
        )(
            colliders.kind,
            colliders.normal,
            colliders.offset,
            colliders.center,
            colliders.radius,
            colliders.outside,
        )
        return jnp.min(jnp.where(colliders.enabled, distances, jnp.inf))

    return jnp.min(jax.vmap(one_vertex)(positions))


def tracks_pairs(problem: SimulationProblem) -> bool:
    """Whether mesh-mesh pairs are detected at all (as opposed to analytic colliders)."""
    return bool(problem.contact.params.enabled) and (
        problem.contact.surface_triangles.shape[0] > 0
    )


class HostContact(NamedTuple):
    """Host-side copies of what detection reads from a problem besides the positions.

    Detection runs on the host, and reading these back from the device every time costs
    more than the detection itself on a small mesh. They do not change over a run, so a
    caller that detects repeatedly can fetch them once with ``host_contact``.
    """

    tracks_pairs: bool
    surface_triangles: np.ndarray
    surface_edges: np.ndarray
    d_hat: float


def host_contact(problem: SimulationProblem) -> HostContact:
    return HostContact(
        tracks_pairs=tracks_pairs(problem),
        surface_triangles=np.asarray(problem.contact.surface_triangles),
        surface_edges=np.asarray(problem.contact.surface_edges),
        d_hat=float(problem.contact.params.d_hat),
    )


def detect_contact_set(
    problem: SimulationProblem,
    positions: jnp.ndarray,
    query_radius: float,
    *,
    reject_intersections: bool = True,
    host: HostContact | None = None,
) -> SimulationProblem:
    """Rebuild the mesh-mesh pair set within ``query_radius`` of ``positions``.

    NeDO's counterpart of ``stepping.redetect_contacts``. The radius is a fixed parameter
    here rather than derived from speed, because DAT caps how far a vertex may move
    between detections instead of sizing the band to how far it is about to.

    The buffers keep their shape, so this is a jit cache hit. The per-vertex incidence
    table is left empty: it exists for VBD's local solves, and nothing in this solver
    reads it.

    ``host`` is an optional ``host_contact(problem)`` fetched earlier, which saves
    reading the surface back from the device.
    """
    if host is None:
        host = host_contact(problem)
    if not host.tracks_pairs:
        return problem
    state = problem.contact.state
    pair_vertices, pair_type, pair_valid = detect_contact_pairs(
        np.asarray(positions),
        host.surface_triangles,
        host.surface_edges,
        d_hat=host.d_hat,
        capacity=state.pair_vertices.shape[0],
        band=float(query_radius),
        reject_intersections=reject_intersections,
    )
    contact_state = ContactState(
        pair_vertices=jnp.asarray(pair_vertices, dtype=jnp.int32),
        pair_type=jnp.asarray(pair_type, dtype=jnp.int32),
        pair_valid=jnp.asarray(pair_valid, dtype=jnp.bool_),
        incident_contacts=jnp.zeros_like(state.incident_contacts),
        incident_contact_mask=jnp.zeros_like(state.incident_contact_mask),
    )
    ccd = dataclasses.replace(
        problem.contact.ccd,
        detection_band=jnp.asarray(query_radius, dtype=problem.contact.ccd.slack.dtype),
    )
    contact = dataclasses.replace(problem.contact, state=contact_state, ccd=ccd)
    return dataclasses.replace(problem, contact=contact)


def mean_edge_length(rest: np.ndarray, tets: np.ndarray) -> float:
    corners = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    edges = np.asarray(rest, dtype=np.float64)[np.asarray(tets)[:, corners]]
    return float(np.mean(np.linalg.norm(edges[:, :, 0] - edges[:, :, 1], axis=-1)))


def force_scale_from(mean_mass: float, edge_length: float, dt: float, stiffness: float) -> float:
    """``force_scale`` from host-side numbers; ``stiffness`` is ``mu + lam``."""
    return mean_mass * edge_length / dt**2 + stiffness * edge_length**2


def force_scale(problem: SimulationProblem) -> float:
    """Return the size of the individual forces that cancel in the gradient of G.

    The gradient at a vertex is a sum of inertia and elastic terms that are each of this
    size and cancel at equilibrium, so rounding leaves a residue of about machine
    epsilon times it. With ``h`` the mean edge length: inertia contributes ``m h / dt^2``
    and elasticity a stress times an area, ``(mu + lam) h^2``.
    """
    return force_scale_from(
        float(np.mean(np.asarray(problem.topology.mass))),
        mean_edge_length(problem.mesh.rest_positions, problem.mesh.tets),
        float(problem.solver.dt),
        float(problem.material.mu) + float(problem.material.lam),
    )


@functools.partial(jax.jit, static_argnames="history_length")
def _assemble_carry(
    graph: MeshGraph, velocity: jnp.ndarray, numbers: jnp.ndarray, history_length: int
) -> NedoCarry:
    history = jnp.zeros((history_length,) + velocity.shape, dtype=velocity.dtype)
    return NedoCarry(
        scale=jnp.full((graph.num_components,), numbers[0], dtype=velocity.dtype),
        gradient_history=history,
        update_history=history,
        previous_velocity=velocity,
        gradient_floor=numbers[1],
        scale_bounds=numbers[2:4],
        graph=graph,
    )


def make_carry(
    graph: MeshGraph,
    velocity: jnp.ndarray,
    history_length: int,
    initial_scale: float,
    force: float,
    convergence_factor: float = 1.0e3,
) -> NedoCarry:
    """The first timestep's carry from host-side numbers: one upload, one device call.

    ``force`` is ``force_scale`` of the problem. ``initial_carry`` is this with the graph
    and the numbers worked out from a problem; a caller that makes many carries for the
    same mesh (training) keeps the graph and calls this directly.
    """
    if not initial_scale > 0.0:
        raise ValueError(f"initial_scale must be positive, got {initial_scale}")
    dtype = velocity.dtype
    numbers = np.asarray(
        [
            initial_scale,
            convergence_factor * float(jnp.finfo(dtype).eps) * force,
            SCALE_RANGE[0] * initial_scale,
            SCALE_RANGE[1] * initial_scale,
        ]
    )
    return _assemble_carry(graph, velocity, jnp.asarray(numbers, dtype=dtype), history_length)


def initial_carry(
    problem: SimulationProblem,
    state: SimulationState,
    history_length: int,
    initial_scale: float | None = None,
    convergence_factor: float = 1.0e3,
) -> NedoCarry:
    """The carry of the very first timestep: the starting scale and empty histories."""
    rest = np.asarray(problem.mesh.rest_positions)
    dtype = problem.mesh.rest_positions.dtype
    graph = build_mesh_graph(problem.mesh.tets, rest.shape[0], dtype=dtype)
    if initial_scale is None:
        extent = float(np.linalg.norm(rest.max(axis=0) - rest.min(axis=0)))
        initial_scale = INITIAL_SCALE_FRACTION * extent
    return make_carry(
        graph,
        jnp.asarray(state.velocity, dtype=dtype),
        history_length,
        initial_scale,
        force_scale(problem),
        convergence_factor,
    )


class NedoSolver:
    """NeDO behind the ``stepping.Solver`` interface.

    ``network`` is a trained ``NedoNetwork``, or any callable with its signature that also
    exposes ``history_length``.
    """

    def __init__(self, network, options: NedoOptions | None = None):
        self.network = network
        self.options = options or NedoOptions()
        #: Per-iteration diagnostics of the most recent step, for tests and benchmarks.
        self.last_step: list[IterationInfo] = []
        #: How many times the most recent step re-ran collision detection mid-step.
        self.last_redetections = 0

    # -- configuration -------------------------------------------------------------------

    def _query_radius(self, problem: SimulationProblem) -> float:
        if self.options.query_radius is not None:
            return float(self.options.query_radius)
        return QUERY_RADIUS_FACTOR * float(problem.contact.params.d_hat)

    def _separation(self, problem: SimulationProblem) -> float:
        if self.options.separation is not None:
            return float(self.options.separation)
        return 1.0e-4 * float(problem.contact.params.d_hat)

    # -- Solver interface ----------------------------------------------------------------

    def init_carry(self, problem: SimulationProblem, state: SimulationState) -> NedoCarry:
        if problem.boundary_conditions.rigid_region_specs:
            raise NotImplementedError(
                "the NeDO solver does not support rigid regions: its contact truncation "
                "scales each vertex independently, which does not keep a region rigid"
            )
        if bool(problem.contact.params.enabled) and not bool(
            problem.contact.params.use_cubic
        ):
            raise ValueError(
                "the NeDO solver needs the cubic contact energy: assemble the problem "
                "with contact_model='cubic' (contact.model: cubic in YAML). The log "
                "barrier is singular at contact, and its gradient would swamp the "
                "normalisation the network's inputs rely on."
            )
        colliders = problem.contact.colliders
        if bool(problem.contact.params.enabled) and colliders.kind.shape[0] > 0:
            lowest = float(_lowest_collider_distance(colliders, state.position))
            if not lowest > 0.0:
                raise ValueError(
                    f"the starting state is inside a collider (signed distance {lowest:.3g}). "
                    "The truncation keeps a penetration-free state penetration-free; it "
                    "cannot repair one that is not, and the cubic penalty would simply "
                    "launch the body out. Move the body or the collider so they start apart."
                )
        return initial_carry(
            problem,
            state,
            self.network.history_length,
            self.options.initial_scale,
            self.options.convergence_factor,
        )

    def step(
        self, problem: SimulationProblem, state: SimulationState, carry: NedoCarry
    ) -> StepResult:
        dtype = state.position.dtype
        query_radius = self._query_radius(problem)
        relaxation = float(self.options.relaxation)
        device = dict(
            query_radius=jnp.asarray(query_radius, dtype=dtype),
            relaxation=jnp.asarray(relaxation, dtype=dtype),
            separation=jnp.asarray(self._separation(problem), dtype=dtype),
        )
        pairs = tracks_pairs(problem)
        # Re-detect just before the displacement cap would bind. The cap and this
        # threshold are the same number in the paper; the hair of slack only stops a
        # vertex sitting exactly on the cap from being missed to rounding.
        redetect_at = 0.5 * relaxation * query_radius * (1.0 - 1.0e-6)

        prescribed_position, prescribed_velocity = evaluate_dirichlet_targets(
            problem.boundary_conditions, float(state.time), float(problem.solver.dt)
        )
        locked = problem.boundary_conditions.dirichlet_component_mask
        inertial_target = predict_inertial_target(problem, state)

        anchor = state.position
        detected = detect_contact_set(problem, anchor, query_radius)

        guess = adaptive_initial_guess(problem, state, carry.previous_velocity)
        guess = jnp.where(locked, prescribed_position, guess)
        position, min_ratio = _truncate_from_anchor(detected, anchor, guess, **device)

        self.last_step = []
        self.last_redetections = 0
        for _ in range(problem.solver.iteration_schedule.shape[0]):
            if pairs:
                travel = jnp.sqrt(jnp.max(jnp.sum((position - anchor) ** 2, axis=1)))
                if float(travel) >= redetect_at:
                    anchor = position
                    detected = detect_contact_set(problem, anchor, query_radius)
                    self.last_redetections += 1
            position, carry, info = nedo_iteration(
                self.network,
                detected,
                carry,
                position,
                inertial_target,
                state.position,
                prescribed_position,
                anchor,
                **device,
            )
            min_ratio = jnp.minimum(min_ratio, info.min_ratio)
            self.last_step.append(info)

        if not bool(jnp.all(jnp.isfinite(position))):
            raise FloatingPointError(
                "the NeDO solve produced non-finite positions. The learned update has no "
                "convergence guarantee, so this is the solver diverging rather than a "
                "bug in the truncation: try more iterations per step, a smaller "
                "solver.dt, or a checkpoint trained on problems closer to this one."
            )

        next_state = SimulationState(
            position=position,
            velocity=update_velocity(problem, state, position, prescribed_velocity),
            time=state.time + problem.solver.dt,
        )
        carry = eqx.tree_at(lambda c: c.previous_velocity, carry, state.velocity)
        return StepResult(detected, next_state, carry, min_ratio)


class DescentDirection(eqx.Module):
    """A hand-written stand-in for the network: steepest descent with a fixed scale.

    The direction is minus the RMS-normalised gradient and the log-scale is zero, so the
    solver becomes gradient descent with step ``scale / rms``. It exists so the solver
    can be tested, and its plumbing trusted, with no trained weights anywhere in sight.
    """

    history_length: int = eqx.field(static=True, default=1)

    def __call__(self, features: jnp.ndarray, graph: MeshGraph) -> Any:
        direction = -features[:, :3]
        return direction, jnp.zeros((graph.num_components,), dtype=features.dtype)
