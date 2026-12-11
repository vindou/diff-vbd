"""A plain JAX reference for one time step, with no CUDA kernel in it.

The megakernel is checked against this in the tests. It minimises the same incremental potential
under the same rules, written the obvious way: host pair detection (NumPy), ``jax.grad`` for the
gradient, Hessian-vector products by ``jax.jvp``, the contact frame of ``frame.py``, truncated
conjugate gradients on the projected system, DAT truncation of the step, and a backtracking line
search on the truncated step. It stops on the same test as the solver (free residual against the
same threshold).

It is a reference, not a second solver: no preconditioner, no Gauss-Newton switch, host round trips
everywhere. It is meant for meshes of a few hundred vertices. Its iterates are not the kernel's;
what the two share is the converged state, to the stop tolerance.
"""

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.model import ContactState
from diff_vbd.setup.boundary_conditions import evaluate_dirichlet_targets
from diff_vbd.solver.contact import dat
from diff_vbd.solver.contact.detection import detect_contact_pairs
from diff_vbd.solver.newton_mk import frame
from diff_vbd.solver.newton_mk.kernel import LINE_SEARCH_ARMIJO, STALL_IMPROVEMENT, STALL_RESOLUTION_ULP
from diff_vbd.solver.newton_mk.solver import SEPARATION_FRACTION, _without_pair_buffers
from diff_vbd.solver.newton_mk.stepping import (
    adaptive_initial_guess,
    objective_gradient,
    tracks_pairs,
    truncate_from_anchor,
)
from diff_vbd.solver.potential import variational_energy
from diff_vbd.solver.stepping import predict_inertial_target


class ReferenceResult(NamedTuple):
    position: jnp.ndarray
    converged: bool
    passes: int
    residual: float  #: free residual at the returned position
    threshold: float
    detected: object  #: the problem with the pair set of the returned position


def detect_on_host(problem, positions, query_radius: float, capacity: int):
    """``problem`` with the mesh pairs within ``query_radius`` of ``positions`` (NumPy detection)."""
    if not tracks_pairs(problem):
        return _without_pair_buffers(problem)
    pair_vertices, pair_type, pair_valid = detect_contact_pairs(
        np.asarray(positions), np.asarray(problem.contact.surface_triangles), np.asarray(problem.contact.surface_edges),
        d_hat=float(problem.contact.params.d_hat), capacity=capacity, band=float(query_radius),
    )
    state = problem.contact.state
    contact_state = ContactState(
        pair_vertices=jnp.asarray(pair_vertices, dtype=jnp.int32),
        pair_type=jnp.asarray(pair_type, dtype=jnp.int32),
        pair_valid=jnp.asarray(pair_valid, dtype=jnp.bool_),
        incident_contacts=jnp.zeros_like(state.incident_contacts),
        incident_contact_mask=jnp.zeros_like(state.incident_contact_mask),
    )
    ccd = dataclasses.replace(problem.contact.ccd,
                              detection_band=jnp.asarray(query_radius, dtype=problem.contact.ccd.slack.dtype))
    return dataclasses.replace(problem, contact=dataclasses.replace(problem.contact, state=contact_state, ccd=ccd))


@jax.jit
def _newton_direction(problem, x, target, step_start, prescribed, query_radius, relaxation, separation, near, probe,
                      cg_tolerance, cg_cap):
    """``(direction, free residual, <projected g, direction>)`` at ``x``: truncated CG on the projected Newton system."""
    locked = problem.boundary_conditions.dirichlet_component_mask

    def gradient(position):
        return jnp.where(locked, 0.0, objective_gradient(problem, position, target, step_start))

    g = gradient(x)
    contact = frame.contact_frame(problem, x, g, query_radius, relaxation, separation,
                                  near_separations=near, probe_separations=probe)
    project = contact.project

    def matvec(v):
        v = project(jnp.where(locked, 0.0, v))
        return project(jnp.where(locked, 0.0, jax.jvp(gradient, (x,), (v,))[1]))

    b = -project(g)
    bb = jnp.vdot(b, b)

    def cond(carry):
        _, r, _, k, done = carry
        return (k < cg_cap) & jnp.logical_not(done) & (jnp.vdot(r, r) > cg_tolerance**2 * bb)

    def body(carry):
        d, r, p, k, _ = carry
        hp = matvec(p)
        curvature = jnp.vdot(p, hp)
        bad = curvature <= 0.0
        alpha = jnp.vdot(r, r) / jnp.where(bad, 1.0, curvature)
        # Negative curvature: keep what CG has, or the projected steepest descent on the first iteration.
        d_new = jnp.where(bad, jnp.where(k == 0, b, d), d + alpha * p)
        r_new = jnp.where(bad, r, r - alpha * hp)
        beta = jnp.vdot(r_new, r_new) / jnp.vdot(r, r)
        return d_new, r_new, r_new + beta * p, k + 1, bad

    d, _, _, _, _ = jax.lax.while_loop(cond, body, (jnp.zeros_like(b), b, b, jnp.zeros((), jnp.int32), jnp.asarray(False)))
    slope = -jnp.vdot(b, d)  # along the projected gradient, before prescribed components are added
    d = jnp.where(locked, prescribed - x, d)
    return d, frame.free_rms(g, contact), slope


@jax.jit
def _trial(problem, x, direction, alpha, target, step_start, query_radius, relaxation, separation):
    truncated, _ = dat.truncate_displacement(
        problem.contact.params, problem.contact.colliders, problem.contact.state, x, alpha * direction,
        query_radius, relaxation, separation)
    candidate = x + truncated
    return candidate, variational_energy(problem, candidate, target, step_start)


@jax.jit
def _start_residuals(problem, position, target, step_start, query_radius, relaxation, separation, near, probe):
    gradient = objective_gradient(problem, position, target, step_start)
    gradient = jnp.where(problem.boundary_conditions.dirichlet_component_mask, 0.0, gradient)
    contact = frame.contact_frame(problem, position, gradient, query_radius, relaxation, separation,
                                  near_separations=near, probe_separations=probe)
    return jnp.sqrt(jnp.mean(gradient * gradient)), frame.free_rms(gradient, contact)


def reference_step(problem, state, options, previous_velocity=None, *, max_passes: int = 200,
                   cg_tolerance: float = 1.0e-10, cg_cap: int = 5000) -> ReferenceResult:
    """One step from ``state`` to the solver's stop test, in plain JAX. See the module docstring."""
    dtype = state.position.dtype
    d_hat = float(problem.contact.params.d_hat)
    radius = options.query_radius_factor * d_hat
    device = dict(query_radius=jnp.asarray(radius, dtype), relaxation=jnp.asarray(options.gap_fraction, dtype),
                  separation=jnp.asarray(SEPARATION_FRACTION * d_hat, dtype))
    near, probe = options.near_separations, options.probe_separations
    capacity = options.pair_capacity
    previous_velocity = state.velocity if previous_velocity is None else previous_velocity
    prescribed, _ = evaluate_dirichlet_targets(problem.boundary_conditions, float(state.time), float(problem.solver.dt))
    locked = problem.boundary_conditions.dirichlet_component_mask
    target = predict_inertial_target(problem, state)

    detected = detect_on_host(problem, state.position, radius, capacity)
    rms_start, _ = _start_residuals(detected, state.position, target, state.position, **device, near=near, probe=probe)
    shared = jnp.where(locked, prescribed, adaptive_initial_guess(problem, state, previous_velocity))
    _, free_guess = _start_residuals(detected, shared, target, state.position, **device, near=near, probe=probe)
    rms_start, free_guess = float(rms_start), float(free_guess)
    threshold = max(options.stop_ratio * min(rms_start, free_guess), options.round_off_ratio * rms_start,
                    options.stop_absolute)
    first = shared if options.initial_guess == "adaptive" else state.position
    x, _ = truncate_from_anchor(detected, state.position, jnp.where(locked, prescribed, first), **device)

    residual, best, flat = float("inf"), float("inf"), 0
    for passes in range(max_passes + 1):
        detected = detect_on_host(problem, x, radius, capacity)
        direction, residual, slope = _newton_direction(
            detected, x, target, state.position, prescribed, **device, near=near, probe=probe,
            cg_tolerance=cg_tolerance, cg_cap=cg_cap)
        residual = float(residual)
        if residual <= threshold:
            return ReferenceResult(x, True, passes, residual, threshold, detected)
        if passes == max_passes:
            break
        _, energy = _trial(detected, x, direction, jnp.asarray(0.0, dtype), target, state.position, **device)
        alpha, accepted, trial_energy = 1.0, False, float(energy)
        for _ in range(options.max_backtracks):
            candidate, trial_energy = _trial(detected, x, direction, jnp.asarray(alpha, dtype), target, state.position,
                                             **device)
            if float(trial_energy) <= float(energy) + LINE_SEARCH_ARMIJO * alpha * min(float(slope), 0.0):
                accepted = True
                break
            alpha *= 0.5
        # The solver's stall rule: a pass that does not improve the best residual by a tenth and whose
        # step changed the energy by no more than its rounding (or found no acceptable step at all).
        # The line search works on energy values and cannot resolve less.
        unresolved = (not accepted) or abs(float(trial_energy) - float(energy)) <= (
            STALL_RESOLUTION_ULP * float(jnp.finfo(dtype).eps) * abs(float(energy)))
        if residual < STALL_IMPROVEMENT * best:
            best, flat = residual, 0
        elif unresolved:
            flat += 1
        else:
            flat = 0
        if not accepted or (options.stall_passes and flat >= options.stall_passes):
            # As in the solver, a stall counts as converged when the stop ratio holds against the start
            # residual, or when the direction was a descent direction (the rounding floor).
            return ReferenceResult(x, residual <= options.stop_ratio * rms_start or float(slope) < 0.0, passes, residual,
                                   threshold, detected)
        x = candidate
    return ReferenceResult(x, False, passes, residual, threshold, detected)
