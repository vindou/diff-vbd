"""Solver-agnostic timestep scaffolding.

Everything here is what *any* implicit-Euler solver in this package needs around its own
iteration: the inertial target it minimises towards, the kinematic constraints it must
re-assert, the host-side contact detection that runs between jitted solves, the audit that
turns a silently frozen mesh into an error, and the loop that drives steps and feeds sinks.

It was extracted from ``vbd`` when a second solver arrived. The dependency is one-way --
solvers import this module, never the reverse -- with one deliberate exception:
``simulate`` defaults to the VBD solver and imports it lazily, so existing callers that
never heard of a solver argument keep their exact behaviour.
"""

import dataclasses
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from tqdm.auto import tqdm

from diff_vbd.model import ContactState, SimulationProblem, SimulationState
from diff_vbd.solver.contact.ccd import derive_detection_band
from diff_vbd.solver.contact.detection import (
    build_contact_incidence,
    detect_contact_pairs,
)


class StepResult(NamedTuple):
    """Everything one timestep produced.

    ``problem`` is the problem *as the step saw it* -- with the contact set detected for
    this frame -- and is an output to observe, never an input to thread onwards.
    ``carry`` is whatever the solver needs to remember between steps (nothing for VBD; the
    step scale and gradient/update history for NeDO).
    """

    problem: SimulationProblem
    state: SimulationState
    carry: Any
    min_toi: jnp.ndarray


class Solver(Protocol):
    """The interface ``simulate`` drives. A solver owns one whole timestep."""

    def init_carry(self, problem: SimulationProblem, state: SimulationState) -> Any: ...

    def step(
        self, problem: SimulationProblem, state: SimulationState, carry: Any
    ) -> StepResult: ...


# Below this, the contact filter has throttled the sweep so hard that the mesh is not
# actually advancing, and the run is silently dead rather than slow. See `_audit_step`.
_MIN_USEFUL_TOI = 1.0e-6


@jax.jit
def predict_inertial_target(
    problem: SimulationProblem, state: SimulationState
) -> jnp.ndarray:
    """Return the inertial target for all vertices."""
    return (
        state.position
        + problem.solver.dt * state.velocity
        + (problem.solver.dt**2) * problem.solver.external_acceleration
    )


@jax.jit
def project_rigid_regions(
    problem: SimulationProblem, position: jnp.ndarray
) -> jnp.ndarray:
    """Project each rigid selector onto its closest mass-weighted rigid motion."""
    projected_position = position
    for rigid_region in problem.boundary_conditions.rigid_region_specs:
        vertex_indices = rigid_region.vertex_indices
        reference_local_positions = rigid_region.reference_local_positions
        current_positions = projected_position[vertex_indices]
        weights = problem.topology.mass[vertex_indices]
        total_weight = jnp.sum(weights)
        current_com = jnp.sum(weights[:, None] * current_positions, axis=0) / total_weight
        current_centered = current_positions - current_com
        covariance = (weights[:, None] * reference_local_positions).T @ current_centered
        u, _, vh = jnp.linalg.svd(covariance, full_matrices=False)
        v = vh.T
        orientation = jnp.where(jnp.linalg.det(v @ u.T) < 0.0, -1.0, 1.0)
        correction = jnp.diag(jnp.array([1.0, 1.0, orientation], dtype=position.dtype))
        rotation = v @ correction @ u.T
        rigid_positions = current_com + reference_local_positions @ rotation.T
        projected_position = projected_position.at[vertex_indices].set(rigid_positions)
    return projected_position


@jax.jit
def _apply_position_constraints(
    problem: SimulationProblem,
    position: jnp.ndarray,
    prescribed_position: jnp.ndarray,
) -> jnp.ndarray:
    projected_position = project_rigid_regions(problem, position)
    # Per component, not per vertex: a roller overwrites only its constrained axes and
    # leaves the others to whatever the solve produced.
    component_mask = problem.boundary_conditions.dirichlet_component_mask
    return jnp.where(component_mask, prescribed_position, projected_position)


@jax.jit
def _compute_initial_position(
    problem: SimulationProblem,
    state: SimulationState,
    inertial_target: jnp.ndarray,
    prescribed_position: jnp.ndarray,
) -> jnp.ndarray:
    # "Locked" here means the solver owns none of the vertex: a roller has free axes,
    # so its row takes the free-vertex guess and only its constrained components are
    # then overwritten below.
    locked_mask = jnp.logical_or(
        problem.boundary_conditions.fully_constrained_mask,
        problem.boundary_conditions.rigid_mask,
    )
    free_mask = jnp.logical_not(locked_mask)[:, None].astype(state.position.dtype)
    initial_position = inertial_target + free_mask * (state.position - inertial_target)
    initial_position = jnp.where(
        problem.boundary_conditions.dirichlet_component_mask,
        prescribed_position,
        initial_position,
    )
    return project_rigid_regions(problem, initial_position)


@jax.jit
def update_velocity(
    problem: SimulationProblem,
    state: SimulationState,
    next_position: jnp.ndarray,
    prescribed_velocity: jnp.ndarray,
) -> jnp.ndarray:
    """Update velocity from discrete displacement and Dirichlet prescriptions."""
    raw_velocity = (next_position - state.position) / problem.solver.dt
    return jnp.where(
        problem.boundary_conditions.dirichlet_component_mask,
        prescribed_velocity,
        raw_velocity,
    )


def redetect_contacts(
    problem: SimulationProblem,
    state: SimulationState,
    prescribed_position: jnp.ndarray | None = None,
) -> SimulationProblem:
    """Rebuild the mesh-mesh contact set on the host and return an updated problem.

    This is the boundary between the two layers. Detection is combinatorial -- integer
    indices, an active set, a classification -- so it runs here, in Python, between jitted
    sweeps, and everything it produces is frozen data by the time the device sees it.

    The rebuilt buffers keep the same shapes, so this is a jit cache hit rather than a
    recompile. That is the whole reason the capacity is fixed and overflow is an error: a
    capacity that grew with the contact count would recompile the solver every step.

    The detection *band* is derived here, from how far the mesh is about to move, and written
    into ``CcdParams`` alongside the displacement clamp that enforces it. The two are computed
    together, in this one place, because they are only sound as a matched pair: the band is
    wide enough to catch every pair that could reach contact **only because** the clamp stops
    any vertex travelling further than the band was sized for. Split them up and the guarantee
    quietly evaporates. Both are scalar array leaves, so refreshing them every step is a jit
    cache hit like the buffers themselves.
    """
    if not bool(problem.contact.params.enabled):
        return problem
    if problem.contact.surface_triangles.shape[0] == 0:
        return problem  # analytic colliders only: nothing combinatorial to do

    capacity = problem.contact.state.pair_vertices.shape[0]
    max_per_vertex = problem.contact.state.incident_contacts.shape[1]
    positions = np.asarray(state.position)
    d_hat = float(problem.contact.params.d_hat)

    # How far the mesh is about to move, in the only terms available before the solve runs.
    inertial_target = np.asarray(predict_inertial_target(problem, state))
    predicted = float(
        np.max(np.linalg.norm(inertial_target - positions, axis=-1), initial=0.0)
    )
    prescribed = 0.0
    if prescribed_position is not None:
        dirichlet = np.asarray(
            problem.boundary_conditions.dirichlet_mask
        ).astype(bool)
        if dirichlet.any():
            # Only the constrained components are prescribed motion; a roller's free
            # axes move with the solve and are already accounted for by `predicted`.
            component_mask = np.asarray(
                problem.boundary_conditions.dirichlet_component_mask
            ).astype(bool)
            moved = (
                np.asarray(prescribed_position)[dirichlet] - positions[dirichlet]
            ) * component_mask[dirichlet]
            prescribed = float(np.max(np.linalg.norm(moved, axis=-1), initial=0.0))

    band, max_displacement = derive_detection_band(d_hat, predicted, prescribed)

    pair_vertices, pair_type, pair_valid = detect_contact_pairs(
        positions,
        np.asarray(problem.contact.surface_triangles),
        np.asarray(problem.contact.surface_edges),
        d_hat=d_hat,
        capacity=capacity,
        band=band,
    )
    incidence, mask = build_contact_incidence(
        pair_vertices, pair_valid, positions.shape[0], max_per_vertex
    )

    contact_state = ContactState(
        pair_vertices=jnp.asarray(pair_vertices, dtype=jnp.int32),
        pair_type=jnp.asarray(pair_type, dtype=jnp.int32),
        pair_valid=jnp.asarray(pair_valid, dtype=jnp.bool_),
        incident_contacts=jnp.asarray(incidence, dtype=jnp.int32),
        incident_contact_mask=jnp.asarray(mask, dtype=jnp.bool_),
    )
    dtype = problem.contact.ccd.slack.dtype
    ccd = dataclasses.replace(
        problem.contact.ccd,
        max_displacement=jnp.asarray(max_displacement, dtype=dtype),
        detection_band=jnp.asarray(band, dtype=dtype),
    )
    contact = dataclasses.replace(problem.contact, state=contact_state, ccd=ccd)
    return dataclasses.replace(problem, contact=contact)


def _audit_step(
    problem: SimulationProblem,
    start_position: jnp.ndarray,
    end_position: jnp.ndarray,
    min_toi: jnp.ndarray,
) -> None:
    """E3 and E4: the two ways the mesh-mesh guarantee can fail without anyone noticing."""
    if not bool(problem.contact.ccd.enabled):
        return

    band = float(problem.contact.ccd.detection_band)
    d_hat = float(problem.contact.params.d_hat)
    travelled = np.linalg.norm(
        np.asarray(end_position) - np.asarray(start_position), axis=-1
    )
    worst = float(np.max(travelled, initial=0.0))

    # E3. The on-device clamp binds only the free vertices, because the position constraints
    # overwrite Dirichlet and rigid rows *after* the filter runs -- so a prescribed motion or
    # a rigid lever arm can still carry a vertex further than the band was sized for. This is
    # the compensating control for that one hole.
    if 2.0 * worst >= band - d_hat:
        vertex = int(np.argmax(travelled))
        raise ValueError(
            f"vertex {vertex} moved {worst:g} this step, but the contact pair set was built "
            f"with a band of {band:g} against an activation distance of {d_hat:g}. The "
            f"guarantee needs 2 * displacement < band - d_hat: a pair further apart than the "
            f"band is not in the set, so nothing is watching it, and at this speed one could "
            f"have closed to zero unseen. The usual cause is a prescribed (Dirichlet) or "
            f"rigid motion, which the sweep's clamp cannot bind because the constraints are "
            f"re-applied after it. Reduce solver.dt, or slow the prescribed motion."
        )

    # E4. A time of impact at zero is a mesh that has stopped moving -- which looks exactly
    # like "contact is just slow" and will be debugged as a performance problem for a day.
    if float(min_toi) < _MIN_USEFUL_TOI:
        raise ValueError(
            f"the contact time-of-impact filter collapsed to {float(min_toi):g} this step, so "
            f"the sweep made essentially no progress and the mesh is frozen. Either something "
            f"is being driven into an obstacle from ~zero distance, or ACCD is grinding: its "
            f"advance is proportional to the gap, so two surfaces sliding past each other fast "
            f"at a tiny separation need far more iterations than the budget allows. Reduce "
            f"solver.dt, raise contact.d_hat, or disable self_collision_ccd (which forfeits "
            f"the intersection-free guarantee)."
        )


def _stack_state_history(history: list[SimulationState]) -> SimulationState:
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *history)


def simulate(
    problem: SimulationProblem,
    state: SimulationState,
    num_steps: int,
    *,
    show_progress: bool = True,
    sink=None,
    keep_history: bool | None = None,
    solver: Solver | None = None,
) -> tuple[SimulationState, SimulationState | None]:
    """Run a fixed number of timesteps, returning the final state and (optionally) history.

    ``sink`` is a ``diff_vbd.export.TrajectorySink``: it receives each frame as it is produced
    and is expected to write and forget. ``keep_history`` defaults to *False* whenever a sink
    is attached, because holding the trajectory in device memory is exactly the cost the sink
    exists to avoid -- a million vertices over a thousand frames is ~24 GB of positions and
    velocities whose only purpose is to be written once. Pass ``keep_history=True`` explicitly
    to have both.

    ``sink.close()`` runs in a ``finally``. That is deliberate and it is most of the value:
    ``_audit_step`` raising mid-run is designed behaviour here, and the run that stopped at
    step 37 is the one worth opening. Without the ``finally`` it is the one run that produces
    an unreadable file.

    ``solver`` is any object with the ``Solver`` interface; it defaults to VBD. Whatever
    the solver carries between steps is created here and threaded through the loop.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be a positive integer")
    if keep_history is None:
        keep_history = sink is None

    if solver is None:
        from diff_vbd.solver.vbd import VbdSolver

        solver = VbdSolver()

    history = []
    current_state = state
    carry = solver.init_carry(problem, state)
    progress = tqdm(
        range(num_steps),
        desc="Simulating",
        unit="step",
        disable=not show_progress,
    )

    if sink is None:
        for _ in progress:
            _detected, current_state, carry, _min_toi = solver.step(
                problem, current_state, carry
            )
            history.append(current_state)
        return current_state, _stack_state_history(history)

    from diff_vbd.export.sink import FrameDiagnostics

    # ``open`` is inside the ``try`` so that a sink which fails part way through opening --
    # a full disk, a directory that cannot be created -- is still closed. ``MultiSink`` opens
    # its children in order, so a late failure leaves earlier ones holding file handles.
    try:
        sink.open(problem, state)
        for step_index in progress:
            previous_position = current_state.position
            # The *original* problem goes in every step, exactly as the sink-free path does.
            # ``redetect_contacts`` rebuilds the pair set from the state each time, so the
            # detected problem is an output to observe, never an input to thread onwards --
            # feeding it back would make the export change what the solver computes.
            detected, current_state, carry, min_toi = solver.step(
                problem, current_state, carry
            )
            # Reduced on device, so this pulls back one scalar rather than two (V, 3) arrays
            # every step. At a million vertices the host-side version would move ~24 MB per
            # step purely to compute a single number.
            max_travel = jnp.max(
                jnp.linalg.norm(current_state.position - previous_position, axis=-1),
                initial=0.0,
            )
            sink.write_frame(
                detected,
                current_state,
                FrameDiagnostics(
                    step_index=step_index,
                    time=float(current_state.time),
                    min_toi=float(min_toi),
                    active_pairs=int(
                        np.count_nonzero(np.asarray(detected.contact.state.pair_valid))
                    ),
                    detection_band=float(detected.contact.ccd.detection_band),
                    max_travel=float(max_travel),
                ),
            )
            if keep_history:
                history.append(current_state)
    finally:
        sink.close()

    return current_state, (_stack_state_history(history) if keep_history else None)
