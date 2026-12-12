"""Vertex block descent solver implementation."""

import jax
import jax.numpy as jnp

from diff_vbd.model import SimulationProblem, SimulationState
from diff_vbd.setup.boundary_conditions import evaluate_dirichlet_targets
from diff_vbd.solver.contact.ccd import filter_sweep, vertex_time_of_impact
from diff_vbd.solver.contact.friction import collider_friction_energy
from diff_vbd.solver.contact.potential import (
    collider_contact_energy,
    colliding_vertex_mask,
    incident_pair_energy,
    incident_pair_min_gap,
)
from diff_vbd.solver.materials import tet_energy

# The timestep scaffolding lives in ``stepping`` and is shared with the other solvers. It
# is imported by name, not as a module, on purpose: these were all defined here once, the
# tests and ``export`` still reach them as ``vbd.<name>``, and ``_step_impl`` below must
# resolve ``_audit_step`` through *this* module's namespace so it stays patchable there.
from diff_vbd.solver.stepping import (  # noqa: F401  (re-exported)
    _MIN_USEFUL_TOI,
    StepResult,
    _apply_position_constraints,
    _audit_step,
    _compute_initial_position,
    _stack_state_history,
    predict_inertial_target,
    project_rigid_regions,
    redetect_contacts,
    simulate,
    update_velocity,
)


@jax.jit
def vertex_local_objective(
    problem: SimulationProblem,
    block_position: jnp.ndarray,
    inertial_target: jnp.ndarray,
    previous_position: jnp.ndarray,
    vertex_index: jnp.ndarray,
    x_i: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate the local objective for one vertex.

    ``previous_position`` is the mesh at the start of the timestep. Friction needs it: the
    tangential slip is measured from there, and the lagged normal force and tangent basis
    are evaluated there and frozen.
    """
    residual = x_i - inertial_target[vertex_index]
    inertia = (
        problem.topology.mass[vertex_index] / (2.0 * problem.solver.dt**2)
    ) * jnp.dot(residual, residual)

    vertex_incident_tets = problem.topology.incident_tets[vertex_index]
    vertex_incident_mask = problem.topology.incident_mask[vertex_index]

    def incident_tet_energy(tet_index):
        tet_vertices = problem.mesh.tets[tet_index]
        tet_positions = block_position[tet_vertices]
        local_vertex = jnp.argmax((tet_vertices == vertex_index).astype(jnp.int32))
        tet_positions = tet_positions.at[local_vertex].set(x_i)
        rest_tet_positions = problem.mesh.rest_positions[tet_vertices]
        return tet_energy(problem.material, rest_tet_positions, tet_positions)

    elastic_energies = jax.vmap(incident_tet_energy)(vertex_incident_tets)
    elastic = jnp.sum(
        elastic_energies * vertex_incident_mask.astype(elastic_energies.dtype)
    )

    # Contact is just another force element feeding the same accumulation. Because it is
    # summed into the objective, `vertex_local_gradient` and `vertex_local_hessian` -- both
    # plain autodiff of this function -- pick up the contact force and its 3x3 Hessian for
    # free, and `clamped_hessian` PSD-projects the sum. No hand-derivatives anywhere.
    contact = collider_contact_energy(
        problem.contact.params, problem.contact.colliders, x_i
    )
    friction = collider_friction_energy(
        problem.contact.params,
        problem.contact.colliders,
        x_i,
        previous_position[vertex_index],
        problem.solver.dt,
    )
    # Mesh-mesh and self-collision pairs: the same accumulation, one more force element.
    # Barrier and friction both, so self-contact is not silently frictionless.
    pairs = incident_pair_energy(
        problem.contact.params,
        problem.contact.state,
        problem.mesh.rest_positions,
        block_position,
        previous_position,
        problem.solver.dt,
        vertex_index,
        x_i,
    )
    return inertia + elastic + contact + friction + pairs


vertex_local_gradient = jax.jit(jax.grad(vertex_local_objective, argnums=5))
vertex_local_hessian = jax.jit(jax.hessian(vertex_local_objective, argnums=5))


@jax.jit
def clamped_hessian(hessian: jnp.ndarray, eps: jnp.ndarray) -> jnp.ndarray:
    """Return the nearest positive-definite matrix with eigenvalues at least ``eps``.

    The stable Neo-Hookean energy is nonconvex, so the local Hessian can be indefinite
    under compression or inversion. Solving with an indefinite Hessian yields an ascent
    direction along its negative eigenvectors, so the eigenvalues are floored while the
    eigenvectors are left untouched.
    """
    eigenvalues, eigenvectors = jnp.linalg.eigh(hessian)
    return (eigenvectors * jnp.maximum(eigenvalues, eps)) @ eigenvectors.T


@jax.jit
def _apply_line_search(
    problem: SimulationProblem,
    block_position: jnp.ndarray,
    inertial_target: jnp.ndarray,
    previous_position: jnp.ndarray,
    vertex_index: jnp.ndarray,
    x_i_iter: jnp.ndarray,
    delta_x: jnp.ndarray,
) -> jnp.ndarray:
    alphas = problem.solver.line_search.alphas

    def evaluate_alpha(alpha):
        candidate = x_i_iter + alpha * delta_x
        objective = vertex_local_objective(
            problem,
            block_position,
            inertial_target,
            previous_position,
            vertex_index,
            candidate,
        )
        return candidate, objective

    candidate_positions, objective_values = jax.vmap(evaluate_alpha)(alphas)
    best_index = jnp.argmin(objective_values)
    return candidate_positions[best_index]


@jax.jit
def solve_local_vertex_step(
    problem: SimulationProblem,
    block_position: jnp.ndarray,
    inertial_target: jnp.ndarray,
    previous_position: jnp.ndarray,
    vertex_index: jnp.ndarray,
) -> jnp.ndarray:
    """Apply one local VBD Newton step."""
    x_i_iter = block_position[vertex_index]
    gradient = vertex_local_gradient(
        problem, block_position, inertial_target, previous_position, vertex_index, x_i_iter
    )
    hessian = vertex_local_hessian(
        problem, block_position, inertial_target, previous_position, vertex_index, x_i_iter
    )

    # Restrict the 3x3 Newton system to this vertex's free axes. A partially
    # constrained vertex (a roller) is solved like any other, but its step must live in
    # the free subspace: with f the free-axis indicator, ``f f^T \circ H + diag(1 - f)``
    # and ``f \circ g`` form exactly the reduced system H_ff dx_f = -g_f with dx_c = 0,
    # at static shape. The constrained axes' unit diagonal survives the eigenvalue
    # floor below (eps << 1), and the gradient there -- the constraint reaction -- is
    # masked out rather than descended along. For a fully free vertex f = (1, 1, 1)
    # and both lines are the float-exact identity, so nothing pre-existing moves.
    free_axes = 1.0 - problem.boundary_conditions.dirichlet_component_mask[
        vertex_index
    ].astype(x_i_iter.dtype)
    gradient = gradient * free_axes
    hessian = free_axes[:, None] * hessian * free_axes[None, :] + jnp.diag(1.0 - free_axes)

    regularized_hessian = clamped_hessian(hessian, problem.solver.eps)
    delta_x = jnp.linalg.solve(regularized_hessian, -gradient)

    # Bound this vertex's step so it cannot cross an obstacle. The line search would
    # usually catch that on its own -- a candidate past the barrier has an astronomical
    # objective and loses the argmin -- but the full-Newton branch below does not evaluate
    # the objective at all, so without this it steps straight through.
    #
    # Both an obstacle it could cross and a mesh pair it belongs to. The pair half is not the
    # intersection-free guarantee -- the sweep filter is -- but without it a vertex deep in a
    # stiff barrier proposes an enormous raw Newton step, and the sweep filter then has to
    # scale the *whole mesh* back to accommodate that one vertex, freezing the solve. A bound
    # applied where the step is proposed keeps one bad vertex from throttling everybody.
    collider_toi = vertex_time_of_impact(
        problem.contact.colliders, x_i_iter, x_i_iter + delta_x
    )
    travel = jnp.sqrt(jnp.dot(delta_x, delta_x) + 1.0e-30)
    pair_gap = incident_pair_min_gap(
        problem.contact.state, block_position, vertex_index
    )
    # Distance is 1-Lipschitz in this vertex, so travelling less than `slack * gap` cannot
    # close any of its pairs. `inf / travel` when there are no pairs, which clips to 1.
    # Gated with the rest of the mesh-mesh guarantee: turning that off has to turn off *all*
    # of it, or the "barrier penalty only" mode is not the thing it says it is.
    pair_toi = jnp.where(
        problem.contact.ccd.enabled,
        jnp.clip(problem.contact.ccd.slack * pair_gap / travel, 0.0, 1.0),
        jnp.ones((), dtype=x_i_iter.dtype),
    )
    toi = jax.lax.stop_gradient(jnp.minimum(collider_toi, pair_toi))

    def line_search_step(_):
        return _apply_line_search(
            problem,
            block_position,
            inertial_target,
            previous_position,
            vertex_index,
            x_i_iter,
            toi * delta_x,
        )

    def full_newton_step(_):
        return x_i_iter + toi * delta_x

    return jax.lax.cond(
        problem.solver.line_search.enabled,
        line_search_step,
        full_newton_step,
        operand=None,
    )


@jax.jit
def solve_color_block(
    problem: SimulationProblem,
    block_position: jnp.ndarray,
    inertial_target: jnp.ndarray,
    previous_position: jnp.ndarray,
    constrained_mask: jnp.ndarray,
    color_vertices: jnp.ndarray,
    color_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Solve all vertices in one color block from a frozen position snapshot."""

    def solve_one(vertex_index):
        return solve_local_vertex_step(
            problem, block_position, inertial_target, previous_position, vertex_index
        )

    candidate_updates = jax.vmap(solve_one)(color_vertices)
    current_positions = block_position[color_vertices]
    valid_mask = color_mask.astype(bool)
    free_mask = jnp.logical_not(constrained_mask[color_vertices])
    update_mask = jnp.logical_and(valid_mask, free_mask)[:, None]
    return jnp.where(update_mask, candidate_updates, current_positions)


@jax.jit
def apply_color_block(
    problem: SimulationProblem,
    working_position: jnp.ndarray,
    inertial_target: jnp.ndarray,
    previous_position: jnp.ndarray,
    locked_mask: jnp.ndarray,
    color_index: jnp.ndarray,
) -> jnp.ndarray:
    """Apply one color update and scatter the results back together."""
    color_vertices = problem.topology.color_groups[color_index]
    color_mask = problem.topology.color_group_mask[color_index]
    updated_positions = solve_color_block(
        problem,
        working_position,
        inertial_target,
        previous_position,
        locked_mask,
        color_vertices,
        color_mask,
    )
    # Padded slots must not be written AT ALL, so they are redirected out of bounds and
    # dropped. The previous where-based self-write looked harmless -- an invalid slot
    # scattered the vertex's own current value -- but padding reuses vertex index 0, and
    # when vertex 0 is a real member of the same colour the scatter carries duplicate
    # indices with different values. Which duplicate wins is unspecified; in practice the
    # stale padding write beat vertex 0's freshly solved update, silently freezing the
    # mesh's first vertex on any mesh where it is free and its colour row is padded.
    valid_mask = color_mask.astype(bool)
    scatter_indices = jnp.where(
        valid_mask, color_vertices, working_position.shape[0]
    )
    return working_position.at[scatter_indices].set(updated_positions, mode="drop")


@jax.jit
def _raw_vbd_iteration(
    problem: SimulationProblem,
    position: jnp.ndarray,
    inertial_target: jnp.ndarray,
    previous_position: jnp.ndarray,
    prescribed_position: jnp.ndarray,
) -> jnp.ndarray:
    # Only *fully* held vertices are excluded from the local solves; a roller is solved
    # with its Newton system restricted to the free axes (see solve_local_vertex_step).
    locked_mask = jnp.logical_or(
        problem.boundary_conditions.fully_constrained_mask,
        problem.boundary_conditions.rigid_mask,
    )
    num_colors = problem.topology.color_groups.shape[0]
    color_indices = jnp.arange(num_colors, dtype=jnp.int32)

    def color_step(position_in_color, color_index):
        return apply_color_block(
            problem,
            position_in_color,
            inertial_target,
            previous_position,
            locked_mask,
            color_index,
        ), None

    next_position, _ = jax.lax.scan(color_step, position, color_indices)
    return _apply_position_constraints(problem, next_position, prescribed_position)


@jax.jit
def chebyshev_weight(
    iteration_index: jnp.ndarray,
    rho: jnp.ndarray,
    previous_weight: jnp.ndarray,
) -> jnp.ndarray:
    """Return the Chebyshev extrapolation weight for a 0-based sweep index."""
    rho_squared = rho * rho
    return jax.lax.cond(
        iteration_index == 0,
        lambda _: jnp.asarray(1.0, dtype=rho.dtype),
        lambda _: jax.lax.cond(
            iteration_index == 1,
            lambda __: 2.0 / (2.0 - rho_squared),
            lambda __: 4.0 / (4.0 - rho_squared * previous_weight),
            operand=None,
        ),
        operand=None,
    )


@jax.jit
def _sweep_positions_impl(
    problem: SimulationProblem,
    state: SimulationState,
    prescribed_position: jnp.ndarray,
) -> jnp.ndarray:
    """Perform fixed color-parallel iterations over the mesh."""
    inertial_target = predict_inertial_target(problem, state)
    initial_position = _compute_initial_position(
        problem, state, inertial_target, prescribed_position
    )
    # The displacement clamp binds only the vertices the solver is actually free to move.
    # A fully prescribed row is overwritten after the filter anyway, so clamping it would
    # freeze the mesh to no purpose; `_audit_step` on the host covers those instead. A
    # *partially* constrained vertex is clamped -- its free axes are solver motion like
    # any other -- and the per-component reprojection afterwards can only move its
    # prescribed components, which the same audit covers.
    free_mask = ~problem.boundary_conditions.fully_constrained_mask

    # The *initial guess* has to be filtered too, and this is easy to miss. The guess is the
    # inertial target -- where the mesh would go with no forces at all -- and it is taken in
    # one jump, before a single sweep runs. At speed that jump is far larger than the gap: a
    # body moving at 20 m/s with dt = 5 ms starts the solve 0.1 units *inside* whatever it was
    # about to hit. Every filter downstream measures from this configuration, so if it is
    # already intersecting they are all certifying motion from an invalid state, and the
    # guarantee is void before the first iteration.
    initial_position, initial_toi = filter_sweep(
        problem.contact,
        problem.contact.state,
        state.position,
        state.position,
        initial_position,
        free_mask,
    )
    initial_position = _apply_position_constraints(
        problem, initial_position, prescribed_position
    )

    def iteration_step(carry, iteration_index):
        (
            current_position,
            previous_position,
            previous_weight,
            colliding,
            min_toi,
        ) = carry
        raw_position = _raw_vbd_iteration(
            problem,
            current_position,
            inertial_target,
            state.position,
            prescribed_position,
        )

        # Once a vertex has been in contact at any point this step, it stays flagged: a
        # vertex that is bouncing in and out of the activation band is exactly the one the
        # extrapolation would destabilise.
        colliding = colliding | colliding_vertex_mask(
            problem.contact.params,
            problem.contact.colliders,
            problem.contact.state,
            raw_position,
        )

        def apply_acceleration(_):
            weight = chebyshev_weight(
                iteration_index,
                problem.solver.acceleration.chebyshev_rho,
                previous_weight,
            )
            accelerated_position = previous_position + weight * (
                raw_position - previous_position
            )
            # Colliding vertices take the un-extrapolated solve. This has to be a `where`
            # rather than a second `cond`: the outer cond is a global on/off flag, while
            # this gate is per vertex. The Chebyshev weight stays scalar and shared, so the
            # recurrence itself is untouched.
            accelerated_position = jnp.where(
                colliding[:, None], raw_position, accelerated_position
            )
            accelerated_position = _apply_position_constraints(
                problem, accelerated_position, prescribed_position
            )
            return accelerated_position, weight

        def skip_acceleration(_):
            return raw_position, jnp.asarray(1.0, dtype=raw_position.dtype)

        next_position, next_weight = jax.lax.cond(
            problem.solver.acceleration.enabled,
            apply_acceleration,
            skip_acceleration,
            operand=None,
        )

        # The guarantee. Bound the sweep's *aggregate* displacement, not each vertex's own
        # step: a vertex only ever certified its motion against a frozen snapshot, and this
        # is where the mesh actually ended up. It is also the only thing that sees the
        # Chebyshev extrapolation, which runs after every local solve has finished and can
        # otherwise fling a vertex clean through an obstacle the local solves respected.
        #
        # `state.position` -- the step start -- is not the same as `current_position`, the
        # start of this sweep. The displacement clamp inside measures from the former,
        # because the detection band it is defending was built there.
        next_position, toi = filter_sweep(
            problem.contact,
            problem.contact.state,
            state.position,
            current_position,
            next_position,
            free_mask,
        )
        min_toi = jnp.minimum(min_toi, toi)
        # Re-assert Dirichlet/rigid afterwards: the scaling above must not drag a
        # kinematically prescribed vertex off its target.
        next_position = _apply_position_constraints(
            problem, next_position, prescribed_position
        )
        return (
            next_position,
            current_position,
            next_weight,
            colliding,
            min_toi,
        ), None

    final_carry, _ = jax.lax.scan(
        iteration_step,
        (
            initial_position,
            initial_position,
            jnp.asarray(1.0, dtype=initial_position.dtype),
            jnp.zeros((initial_position.shape[0],), dtype=jnp.bool_),
            initial_toi,
        ),
        problem.solver.iteration_schedule,
    )
    next_position, _, _, _, min_toi = final_carry
    return (
        _apply_position_constraints(problem, next_position, prescribed_position),
        min_toi,
    )


def sweep_positions(
    problem: SimulationProblem,
    state: SimulationState,
    prescribed_position: jnp.ndarray,
) -> jnp.ndarray:
    """Perform fixed color-parallel iterations over the mesh."""
    positions, _ = _sweep_positions_impl(problem, state, prescribed_position)
    return positions


@jax.jit
def _advance_step(
    problem: SimulationProblem,
    state: SimulationState,
    prescribed_position: jnp.ndarray,
    prescribed_velocity: jnp.ndarray,
) -> tuple[SimulationState, jnp.ndarray]:
    """Advance the mesh by one timestep, and report the sweep's tightest time of impact.

    The time of impact comes back out because a collapsing bound is a *silent* failure: the
    mesh simply stops moving, and that is indistinguishable from "contact is slow". The host
    is the only place that can say so.
    """
    next_position, min_toi = _sweep_positions_impl(
        problem, state, prescribed_position
    )
    next_velocity = update_velocity(
        problem, state, next_position, prescribed_velocity
    )
    return (
        SimulationState(
            position=next_position,
            velocity=next_velocity,
            time=state.time + problem.solver.dt,
        ),
        min_toi,
    )


def _step_impl(
    problem: SimulationProblem,
    state: SimulationState,
) -> tuple[SimulationProblem, SimulationState, jnp.ndarray]:
    """One timestep, returning everything the step produced rather than just the state.

    ``step`` throws two of these three away, which is right for a solver call and wrong for
    an observer: the detected problem holds the *active contact set for this frame*, which
    exists nowhere else once the step returns, and ``min_toi`` is the only signal that the
    sweep is grinding. Both are free here and unrecoverable afterwards, so the seam is here.
    """
    prescribed_position, prescribed_velocity = evaluate_dirichlet_targets(
        problem.boundary_conditions, float(state.time), float(problem.solver.dt)
    )
    # Detection needs the prescribed targets: a Dirichlet vertex's motion is known exactly,
    # and it has to be inside the band the pair set is built with.
    detected = redetect_contacts(problem, state, prescribed_position)
    next_state, min_toi = _advance_step(
        detected, state, prescribed_position, prescribed_velocity
    )
    _audit_step(detected, state.position, next_state.position, min_toi)
    return detected, next_state, min_toi


def step(
    problem: SimulationProblem,
    state: SimulationState,
) -> SimulationState:
    """Advance the mesh by one timestep with Dirichlet targets applied."""
    _detected, next_state, _min_toi = _step_impl(problem, state)
    return next_state


class VbdSolver:
    """VBD behind the ``stepping.Solver`` interface. It carries nothing between steps."""

    def init_carry(self, problem: SimulationProblem, state: SimulationState) -> None:
        return None

    def step(
        self, problem: SimulationProblem, state: SimulationState, carry: None
    ) -> StepResult:
        detected, next_state, min_toi = _step_impl(problem, state)
        return StepResult(detected, next_state, carry, min_toi)
