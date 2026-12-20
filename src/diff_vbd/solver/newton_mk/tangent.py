"""The forward derivative of one time step: directions in, directions out.

``gradient`` answers "how does one scalar loss change with every input" (reverse mode, one
solve per loss). This module answers "how does the whole state change along one input
direction" (forward mode, one solve per direction), which is the cheap way round when the
inputs are few and the outputs many: a handful of material parameters against every vertex of
every step, as in sensitivity analysis and experiment design.

A step solves ``g(x; theta) = 0`` on the free components, with ``g`` the gradient of the
incremental potential and ``theta`` the material parameters (``mu``, ``lam``), the previous
state (position, velocity), the prescribed boundary positions and the rest positions of the mesh
(the reference geometry, for shape derivatives). Along a direction ``d theta``:

    H dx_free = -(dg/dtheta . d theta + H_free,prescribed d b)        one PCG solve (pcgb.cu)
    dx        = dx_free on free components, d b on prescribed ones
    dv        = (dx - d previous position) / dt     (prescribed components: the given d velocity)

with the same operator, projector and preconditioner as the adjoint (``linearization``), so the
two are exact transposes of each other. The right-hand side is one JVP of ``g``; nothing flows
through the Newton or PCG iterations, the line search, the contact frame or the pair set.

Alongside ``dx`` and ``dv`` the tangent returns ``d reaction``: the derivative of ``g`` itself
at every vertex. On free components it is zero up to the linear solve; on prescribed components
it is the derivative of the constraint reaction (``solver.reactions.reaction_forces`` with the
inertial target), which is what a force measurement at a driven boundary differentiates to.

**Chaining steps.** Feed a step's ``(position, velocity)`` tangent to the next step as its
``d_previous_position`` and ``d_previous_velocity``: that propagates a sensitivity through a
whole rollout at one linear solve per step and direction.

**When to trust it.** Exact only at a converged state, like the adjoint. ``step_is_resolved`` is
the test used here. It differs from ``gradient.step_is_trusted`` in its reference residual: that
one compares with the residual at the step's start position, which is round-off for a step that
starts at equilibrium and is driven only by its boundary, however far the boundary moves. This
one compares with the larger of that and the residual at the first iterate, where the boundary
has already been moved.

**Eager only**, for the same reason as ``differentiable_step``: the linearization reads the
contact pair set through the solver's detector on concrete values.
"""

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.setup.topology import build_lumped_masses
from diff_vbd.solver.newton_mk import linearization
from diff_vbd.solver.newton_mk.gradient import detect_at
from diff_vbd.solver.newton_mk.options import GRADIENT_TRUST_STOP_RATIO
from diff_vbd.solver.newton_mk.stepping import objective_gradient

#: The tangent solve's relative residual and iteration cap.
TANGENT_FORCING = 1.0e-10
TANGENT_CAP = 3000


class StepTangent(NamedTuple):
    """The derivative of one step along one input direction."""

    position: jnp.ndarray  # (V, 3)
    velocity: jnp.ndarray  # (V, 3)
    #: Derivative of the incremental potential's gradient at every vertex: the constraint
    #: reaction's derivative on prescribed components, zero (to the solve's tolerance) elsewhere.
    reaction: jnp.ndarray  # (V, 3)
    cg_iterations: int
    bad_curvature: bool


def step_is_resolved(report, ratio: float = GRADIENT_TRUST_STOP_RATIO, absolute: float = 0.0) -> bool:
    """Whether the tangent may be taken at the state of a step with this ``StepReport``.

    The step must have converged, and its final free residual must be within ``ratio`` of the
    larger of the residual at the step's start position and the residual at its first iterate, or
    below ``absolute``. A step that starts and ends at rest (all three residuals zero) is resolved.
    """
    reference = max(report.start_residual, report.guess_residual)
    return bool(report.converged) and bool(report.residual <= max(ratio * reference, absolute))


@functools.lru_cache(maxsize=8)
def _make_rules(options, forcing: float, cap: int):
    """The jitted ``linearize`` and ``push`` of ``StepLinearization``, cached by their settings."""
    assemble = linearization.make_linearize(options)

    def gradient_at(detected, position, mu, lam, previous_position, previous_velocity, rest_positions):
        """The gradient of the incremental potential at every vertex (prescribed ones included).

        ``rest_positions`` enters twice: through the elastic energy (each tet's rest shape and
        volume) and through the lumped masses, which are a quarter of the density times the rest
        volume of every tet at a vertex. The masses are taken as the problem's own plus the
        *change* of that formula, so a problem assembled with other masses keeps them and still
        gets the right derivative.
        """
        dt = detected.solver.dt
        material = dataclasses.replace(detected.material, mu=mu, lam=lam)
        formula = build_lumped_masses(rest_positions, detected.mesh.tets) * detected.material.density
        mass = detected.topology.mass + formula - jax.lax.stop_gradient(formula)
        problem = dataclasses.replace(
            detected, material=material,
            mesh=dataclasses.replace(detected.mesh, rest_positions=rest_positions),
            topology=dataclasses.replace(detected.topology, mass=mass))
        target = previous_position + dt * previous_velocity + dt**2 * detected.solver.external_acceleration
        return objective_gradient(problem, position, target, previous_position, differentiable_lag=True)

    @jax.jit
    def linearize(detected, space, x, mu, lam, previous_position, previous_velocity):
        locked = detected.boundary_conditions.dirichlet_component_mask
        g = jnp.where(locked, 0.0, gradient_at(
            detected, x, mu, lam, previous_position, previous_velocity, detected.mesh.rest_positions))
        problem_at = dataclasses.replace(detected, material=dataclasses.replace(detected.material, mu=mu, lam=lam))
        return assemble(problem_at, space, x, g, previous_position)

    @jax.jit
    def push(lin, detected, x, mu, lam, previous_position, previous_velocity,
             d_mu, d_lam, d_previous_position, d_previous_velocity, d_prescribed_position, d_prescribed_velocity,
             d_rest_positions):
        locked = detected.boundary_conditions.dirichlet_component_mask
        primals = (x, mu, lam, previous_position, previous_velocity, detected.mesh.rest_positions)
        function = functools.partial(gradient_at, detected)
        d_boundary = jnp.where(locked, d_prescribed_position, 0.0)
        # Everything but the unknown free displacement: the right-hand side of the tangent system.
        _, d_gradient = jax.jvp(
            function, primals, (d_boundary, d_mu, d_lam, d_previous_position, d_previous_velocity, d_rest_positions))
        d_free, info = linearization.solve(lin, -d_gradient, forcing=forcing, max_cg=cap)
        d_position = jnp.where(locked, d_boundary, d_free)
        d_velocity = jnp.where(
            locked, d_prescribed_velocity, (d_position - d_previous_position) / detected.solver.dt)
        _, d_reaction = jax.jvp(
            function, primals, (d_position, d_mu, d_lam, d_previous_position, d_previous_velocity, d_rest_positions))
        return d_position, d_velocity, d_reaction, info

    return linearize, push


class StepLinearization:
    """A converged step, linearized once; ``tangent`` then costs one solve per direction.

    Made by ``linearize_step``. Holds the step's operator and preconditioner on the device.
    """

    def __init__(self, push, lin, detected, primals, require_converged: bool, cap: int):
        self._push = push
        self._lin = lin
        self._detected = detected
        self._primals = primals
        self._require_converged = require_converged
        self._cap = cap

    def tangent(self, *, d_mu=None, d_lam=None, d_previous_position=None, d_previous_velocity=None,
                d_prescribed_position=None, d_prescribed_velocity=None, d_rest_positions=None) -> StepTangent:
        """The step's derivative along one direction. Every part left out is zero.

        ``d_mu`` and ``d_lam`` are shaped like ``problem.material.mu`` (a scalar for a uniform
        material, per tet otherwise); the others are ``(V, 3)``. ``d_prescribed_position`` and
        ``d_prescribed_velocity`` are read on prescribed components only.

        ``d_rest_positions`` moves the undeformed mesh: the reference geometry. It changes every
        tet's rest shape and volume and, through the volumes, the lumped masses (at fixed
        density). It changes nothing else by itself: a caller whose step starts from the rest
        state, or whose prescribed targets are placed relative to the rest positions, passes
        those consequences as ``d_previous_position`` and ``d_prescribed_position``.
        """
        x, mu, lam, previous_position, previous_velocity = self._primals

        def like(value, reference):
            if value is None:
                return jnp.zeros_like(reference)
            value = jnp.asarray(value, reference.dtype)
            if value.shape != reference.shape:
                raise ValueError(f"a tangent has shape {value.shape}, expected {reference.shape}")
            return value

        d_position, d_velocity, d_reaction, info = self._push(
            self._lin, self._detected, *self._primals,
            like(d_mu, mu), like(d_lam, lam), like(d_previous_position, x), like(d_previous_velocity, x),
            like(d_prescribed_position, x), like(d_prescribed_velocity, x), like(d_rest_positions, x))
        iterations, bad_curvature = (int(value) for value in np.asarray(info)[:2])
        if self._require_converged and (bad_curvature or iterations >= self._cap):
            raise RuntimeError(
                f"tangent_step: the tangent solve did not converge ({iterations} CG iterations of "
                f"{self._cap}, bad curvature: {bool(bad_curvature)}); its result is not valid")
        return StepTangent(d_position, d_velocity, d_reaction, iterations, bool(bad_curvature))


def linearize_step(solver, problem, state, result, *, require_converged: bool = True,
                   resolved_ratio: float = GRADIENT_TRUST_STOP_RATIO, resolved_absolute: float = 0.0,
                   forcing: float = TANGENT_FORCING, cap: int = TANGENT_CAP) -> StepLinearization:
    """Linearize the step ``result = solver.step(problem, state, carry)`` at its converged state.

    ``state`` is the state the step started from. With ``require_converged`` (the default) the
    step must pass ``step_is_resolved`` and every tangent solve must converge; either failure
    raises ``RuntimeError``. ``resolved_ratio`` and ``resolved_absolute`` are that test's two
    thresholds: the first trades accuracy for acceptance (the implicit rule's error grows with
    the residual it is taken at; see ``gradient`` for measurements), the second is for callers
    that stop their steps on an absolute residual.
    """
    report = result.carry.report
    if require_converged and not step_is_resolved(report, resolved_ratio, resolved_absolute):
        raise RuntimeError(
            f"tangent_step: the step ended with free residual {report.residual:.3e}, "
            f"{'converged' if report.converged else 'not converged'}; the tangent is trusted at "
            f"{resolved_ratio:g} of the larger of the start residual ({report.start_residual:.3e}) "
            f"and the first iterate's ({report.guess_residual:.3e}) or below. "
            f"Pass require_converged=False to take it anyway.")
    linearize, push = _make_rules(solver.options, forcing, cap)
    x = result.state.position
    material = problem.material
    detected = detect_at(solver, problem, result.carry, x)
    primals = (x, material.mu, material.lam, state.position, state.velocity)
    lin = linearize(detected, result.carry.space, *primals)
    return StepLinearization(push, lin, detected, primals, require_converged, cap)


def tangent_step(solver, problem, state, result, *, require_converged: bool = True, **directions) -> StepTangent:
    """The derivative of one step along one direction: ``linearize_step(...).tangent(**directions)``.

    For several directions at the same step, call ``linearize_step`` once and ``tangent`` on it
    for each: the linearization is the expensive part.
    """
    return linearize_step(solver, problem, state, result, require_converged=require_converged).tangent(**directions)
