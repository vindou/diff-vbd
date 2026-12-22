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

**Second derivatives.** ``StepLinearization.pull`` is reverse mode through a step *and* through
forward tangents taken at it. A scalar that depends on sensitivities (a Fisher information built
from ``d reaction / d material``, say) has a gradient with respect to the reference geometry that
is a second derivative of the simulation; ``pull`` chained backwards over a rollout computes it,
forward over the few tangent directions and reverse over everything else.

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

    def gradient_at(detected, position, mu, lam, previous_position, previous_velocity, rest_positions, mass=None):
        """The gradient of the incremental potential at every vertex (prescribed ones included).

        ``mass`` is the lumped mass of every vertex, the problem's own when left out; it is an
        argument so that it can be differentiated (a density that varies from tet to tet is a
        different mass vector).

        ``rest_positions`` enters twice: through the elastic energy (each tet's rest shape and
        volume) and through the lumped masses, which are a quarter of the density times the rest
        volume of every tet at a vertex. The masses are taken as the problem's own plus the
        *change* of that formula, so a problem assembled with other masses keeps them and still
        gets the right derivative.
        """
        dt = detected.solver.dt
        material = dataclasses.replace(detected.material, mu=mu, lam=lam)
        formula = build_lumped_masses(rest_positions, detected.mesh.tets) * detected.material.density
        mass = (detected.topology.mass if mass is None else mass) + formula - jax.lax.stop_gradient(formula)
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
             d_rest_positions, d_mass):
        locked = detected.boundary_conditions.dirichlet_component_mask
        primals = (x, mu, lam, previous_position, previous_velocity, detected.mesh.rest_positions,
                   detected.topology.mass)
        function = functools.partial(gradient_at, detected)
        d_boundary = jnp.where(locked, d_prescribed_position, 0.0)
        # Everything but the unknown free displacement: the right-hand side of the tangent system.
        _, d_gradient = jax.jvp(
            function, primals,
            (d_boundary, d_mu, d_lam, d_previous_position, d_previous_velocity, d_rest_positions, d_mass))
        d_free, info = linearization.solve(lin, -d_gradient, forcing=forcing, max_cg=cap)
        d_position = jnp.where(locked, d_boundary, d_free)
        d_velocity = jnp.where(
            locked, d_prescribed_velocity, (d_position - d_previous_position) / detected.solver.dt)
        _, d_reaction = jax.jvp(
            function, primals,
            (d_position, d_mu, d_lam, d_previous_position, d_previous_velocity, d_rest_positions, d_mass))
        return d_position, d_velocity, d_reaction, info

    @jax.jit
    def pull(lin, detected, x, mu, lam, previous_position, previous_velocity,
             directions, position_bar, velocity_bar, reaction_bar, direction_bars):
        """Reverse of the step *and* of its tangents (see ``StepLinearization.pull``).

        ``directions``: tuples ``(Z, d_mu, d_lam, A, B)`` per tangent, with ``Z`` the tangent's
        output position and ``A``, ``B`` its previous-state inputs. ``direction_bars``: tuples
        ``(Z_bar, V_bar, reaction_bar)``. Returns the cotangents of the previous position and
        velocity, of the rest positions, of every tangent's previous-state inputs, and the solves'
        ``[iterations, bad curvature]``.
        """
        locked = detected.boundary_conditions.dirichlet_component_mask
        dt = detected.solver.dt
        rest = detected.mesh.rest_positions
        gradient = functools.partial(gradient_at, detected)
        zero = jnp.zeros_like(x)
        free_part = lambda value: jnp.where(locked, 0.0, value)  # noqa: E731

        def tangent_residual(x_, a_, b_, A_, B_, rest_, Z, d_mu, d_lam):
            """``Dg . (Z, d_mu, d_lam, A, B)``: zero on free components at the tangent, the reaction
            tangent on prescribed ones."""
            return jax.jvp(lambda xx, m, l, aa, bb: gradient(xx, m, l, aa, bb, rest_),
                           (x_, mu, lam, a_, b_), (Z, d_mu, d_lam, A_, B_))[1]

        # v = (x - a) / dt on free components; prescribed components of x and v are constants.
        x_bar = free_part(position_bar + velocity_bar / dt)
        a_bar, b_bar, rest_bar = free_part(-velocity_bar / dt), zero, zero
        # The step's own reaction is the potential's gradient on the prescribed components. It
        # depends on the free positions through the Hessian, and directly on the previous state
        # and the rest positions.
        own_reaction_bar = jnp.where(locked, reaction_bar, 0.0)
        x_bar = x_bar + free_part(jax.jvp(
            lambda xx: gradient(xx, mu, lam, previous_position, previous_velocity, rest), (x,), (own_reaction_bar,))[1])
        direct = jax.grad(
            lambda a_, b_, rest_: jnp.vdot(own_reaction_bar, gradient(x, mu, lam, a_, b_, rest_)),
            argnums=(0, 1, 2))(previous_position, previous_velocity, rest)
        a_bar, b_bar, rest_bar = a_bar + direct[0], b_bar + direct[1], rest_bar + direct[2]
        previous_bars, infos = [], []
        for (Z, d_mu, d_lam, A, B), (Z_bar, V_bar, reaction_bar) in zip(directions, direction_bars):
            on_boundary = jnp.where(locked, reaction_bar, 0.0)
            # The reaction tangent depends on Z through the Hessian: its transpose on a boundary
            # cotangent is a Hessian-vector product, restricted to the free components.
            through_hessian = jax.jvp(
                lambda xx: gradient(xx, mu, lam, previous_position, previous_velocity, rest), (x,), (on_boundary,))[1]
            adjoint, info = linearization.solve(
                lin, free_part(Z_bar + V_bar / dt + through_hessian), forcing=forcing, max_cg=cap)
            infos.append(info)
            # One cotangent for the whole tangent residual: the given one where the residual is
            # the reaction, minus the adjoint where it is the equation that defines Z.
            weight = on_boundary - free_part(adjoint)
            grads = jax.grad(
                lambda x_, a_, b_, A_, B_, rest_: jnp.vdot(
                    weight, tangent_residual(x_, a_, b_, A_, B_, rest_, Z, d_mu, d_lam)),
                argnums=(0, 1, 2, 3, 4, 5))(x, previous_position, previous_velocity, A, B, rest)
            x_bar = x_bar + free_part(grads[0])  # third derivatives of the energy enter here
            a_bar, b_bar, rest_bar = a_bar + grads[1], b_bar + grads[2], rest_bar + grads[5]
            previous_bars.append((free_part(-V_bar / dt) + grads[3], grads[4]))
        adjoint, info = linearization.solve(lin, x_bar, forcing=forcing, max_cg=cap)
        infos.append(info)
        grads = jax.grad(
            lambda a_, b_, rest_: jnp.vdot(-free_part(adjoint), gradient(x, mu, lam, a_, b_, rest_)),
            argnums=(0, 1, 2))(previous_position, previous_velocity, rest)
        return (a_bar + grads[0], b_bar + grads[1], rest_bar + grads[2], tuple(previous_bars),
                jnp.stack(infos))

    @jax.jit
    def pull_material(lin, detected, x, mu, lam, previous_position, previous_velocity,
                      directions, position_bar, velocity_bar, reaction_bar, direction_bars):
        """``pull`` with the cotangents of the material as well: of ``mu``, ``lam`` and the lumped
        masses, and of every tangent's own ``d_mu`` and ``d_lam``.

        The same reverse pass with more outputs: wherever ``pull`` differentiates the potential's
        gradient with respect to the previous state and the rest positions, this differentiates it
        with respect to ``mu``, ``lam`` and the masses too, and the tangent residual, which is
        linear in a tangent's ``d_mu`` and ``d_lam``, with respect to those.
        """
        locked = detected.boundary_conditions.dirichlet_component_mask
        dt = detected.solver.dt
        rest = detected.mesh.rest_positions
        mass = detected.topology.mass
        gradient = functools.partial(gradient_at, detected)
        zero = jnp.zeros_like(x)
        free_part = lambda value: jnp.where(locked, 0.0, value)  # noqa: E731

        def tangent_residual(x_, mu_, lam_, mass_, a_, b_, A_, B_, rest_, Z, d_mu, d_lam):
            return jax.jvp(lambda xx, m, l, aa, bb: gradient(xx, m, l, aa, bb, rest_, mass_),
                           (x_, mu_, lam_, a_, b_), (Z, d_mu, d_lam, A_, B_))[1]

        x_bar = free_part(position_bar + velocity_bar / dt)
        a_bar, b_bar, rest_bar = free_part(-velocity_bar / dt), zero, zero
        own_reaction_bar = jnp.where(locked, reaction_bar, 0.0)
        x_bar = x_bar + free_part(jax.jvp(
            lambda xx: gradient(xx, mu, lam, previous_position, previous_velocity, rest), (x,), (own_reaction_bar,))[1])
        direct = jax.grad(
            lambda a_, b_, rest_, mu_, lam_, mass_: jnp.vdot(
                own_reaction_bar, gradient(x, mu_, lam_, a_, b_, rest_, mass_)),
            argnums=(0, 1, 2, 3, 4, 5))(previous_position, previous_velocity, rest, mu, lam, mass)
        a_bar, b_bar, rest_bar = a_bar + direct[0], b_bar + direct[1], rest_bar + direct[2]
        mu_bar, lam_bar, mass_bar = direct[3], direct[4], direct[5]
        previous_bars, material_bars, infos = [], [], []
        for (Z, d_mu, d_lam, A, B), (Z_bar, V_bar, reaction_bar) in zip(directions, direction_bars):
            on_boundary = jnp.where(locked, reaction_bar, 0.0)
            through_hessian = jax.jvp(
                lambda xx: gradient(xx, mu, lam, previous_position, previous_velocity, rest), (x,), (on_boundary,))[1]
            adjoint, info = linearization.solve(
                lin, free_part(Z_bar + V_bar / dt + through_hessian), forcing=forcing, max_cg=cap)
            infos.append(info)
            weight = on_boundary - free_part(adjoint)
            grads = jax.grad(
                lambda x_, a_, b_, A_, B_, rest_, mu_, lam_, mass_, dmu_, dlam_: jnp.vdot(
                    weight, tangent_residual(x_, mu_, lam_, mass_, a_, b_, A_, B_, rest_, Z, dmu_, dlam_)),
                argnums=tuple(range(11)))(x, previous_position, previous_velocity, A, B, rest, mu, lam, mass, d_mu, d_lam)
            x_bar = x_bar + free_part(grads[0])
            a_bar, b_bar, rest_bar = a_bar + grads[1], b_bar + grads[2], rest_bar + grads[5]
            mu_bar, lam_bar, mass_bar = mu_bar + grads[6], lam_bar + grads[7], mass_bar + grads[8]
            previous_bars.append((free_part(-V_bar / dt) + grads[3], grads[4]))
            material_bars.append((grads[9], grads[10]))
        adjoint, info = linearization.solve(lin, x_bar, forcing=forcing, max_cg=cap)
        infos.append(info)
        grads = jax.grad(
            lambda a_, b_, rest_, mu_, lam_, mass_: jnp.vdot(
                -free_part(adjoint), gradient(x, mu_, lam_, a_, b_, rest_, mass_)),
            argnums=(0, 1, 2, 3, 4, 5))(previous_position, previous_velocity, rest, mu, lam, mass)
        return (a_bar + grads[0], b_bar + grads[1], rest_bar + grads[2], tuple(previous_bars), jnp.stack(infos),
                mu_bar + grads[3], lam_bar + grads[4], mass_bar + grads[5], tuple(material_bars))

    return linearize, push, pull, pull_material


class TangentDirection(NamedTuple):
    """One forward tangent of a step, as ``StepLinearization.pull`` needs it: its inputs and its
    output position. Only material and previous-state directions (no prescribed or rest part)."""

    position: jnp.ndarray  # (V, 3) the tangent's output, ``StepTangent.position``
    d_mu: jnp.ndarray | None = None
    d_lam: jnp.ndarray | None = None
    d_previous_position: jnp.ndarray | None = None
    d_previous_velocity: jnp.ndarray | None = None


class TangentCotangent(NamedTuple):
    """Cotangents of one tangent's outputs. Any left out is zero."""

    position: jnp.ndarray | None = None
    velocity: jnp.ndarray | None = None
    reaction: jnp.ndarray | None = None  # read on prescribed components only


class StepPullback(NamedTuple):
    """The reverse of a step and its tangents: cotangents of everything they were computed from."""

    previous_position: jnp.ndarray  # (V, 3)
    previous_velocity: jnp.ndarray  # (V, 3)
    rest_positions: jnp.ndarray  # (V, 3), mass change included
    #: Per tangent: cotangents of its ``d_previous_position`` and ``d_previous_velocity``.
    directions: tuple
    cg_iterations: int  # the largest over the adjoint solves
    bad_curvature: bool
    #: With ``pull(..., material=True)`` only: cotangents of ``mu`` and ``lam`` (shaped like the
    #: material's), of the lumped masses ``(V,)``, and per tangent of its ``d_mu`` and ``d_lam``.
    mu: jnp.ndarray | None = None
    lam: jnp.ndarray | None = None
    mass: jnp.ndarray | None = None
    direction_materials: tuple | None = None


class StepLinearization:
    """A converged step, linearized once; ``tangent`` then costs one solve per direction.

    Made by ``linearize_step``. Holds the step's operator and preconditioner on the device.
    """

    def __init__(self, push, lin, detected, primals, require_converged: bool, cap: int, pull=None,
                 pull_material=None):
        self._push = push
        self._pull = pull
        self._pull_material = pull_material
        self._lin = lin
        self._detected = detected
        self._primals = primals
        self._require_converged = require_converged
        self._cap = cap

    def tangent(self, *, d_mu=None, d_lam=None, d_previous_position=None, d_previous_velocity=None,
                d_prescribed_position=None, d_prescribed_velocity=None, d_rest_positions=None,
                d_mass=None) -> StepTangent:
        """The step's derivative along one direction. Every part left out is zero.

        ``d_mu`` and ``d_lam`` are shaped like ``problem.material.mu`` (a scalar for a uniform
        material, per tet otherwise); the others are ``(V, 3)``. ``d_prescribed_position`` and
        ``d_prescribed_velocity`` are read on prescribed components only.

        ``d_rest_positions`` moves the undeformed mesh: the reference geometry. It changes every
        tet's rest shape and volume and, through the volumes, the lumped masses (at fixed
        density). It changes nothing else by itself: a caller whose step starts from the rest
        state, or whose prescribed targets are placed relative to the rest positions, passes
        those consequences as ``d_previous_position`` and ``d_prescribed_position``.

        ``d_mass`` ``(V,)`` changes the lumped masses directly (a density that varies in space).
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
            like(d_prescribed_position, x), like(d_prescribed_velocity, x), like(d_rest_positions, x),
            like(d_mass, self._detected.topology.mass))
        iterations, bad_curvature = (int(value) for value in np.asarray(info)[:2])
        if self._require_converged and (bad_curvature or iterations >= self._cap):
            raise RuntimeError(
                f"tangent_step: the tangent solve did not converge ({iterations} CG iterations of "
                f"{self._cap}, bad curvature: {bool(bad_curvature)}); its result is not valid")
        return StepTangent(d_position, d_velocity, d_reaction, iterations, bool(bad_curvature))


    def pull(self, directions=(), *, position_bar=None, velocity_bar=None, reaction_bar=None,
             direction_bars=(), material: bool = False) -> StepPullback:
        """Reverse mode through the step and through forward tangents taken at it.

        A step produces its state ``(position, velocity)``, the constraint reaction on its
        prescribed components (``reaction_bar`` is its cotangent; read only there) and, for each forward tangent
        ``directions[j]`` (material and previous-state directions), that tangent's
        ``(position, velocity, reaction)``. Given cotangents of all of those, this returns the
        cotangents of what they were computed from: the previous position and velocity, the rest
        positions, and each tangent's previous-state inputs. Chained backwards over a rollout it
        gives the gradient, with respect to the reference geometry and the initial state, of any
        scalar that depends on the states *and their sensitivities*: a second derivative of the
        simulation, forward over the tangent directions and reverse over everything else.

        Cost: one adjoint solve per tangent and one for the state, with the step's own operator,
        plus reverse-mode passes through the forward tangent of the potential's gradient (third
        derivatives of the energy). Prescribed components of positions and velocities are
        constants here: cotangents given on them are ignored, and tangents taken with a
        prescribed or rest-position part are not supported.

        With ``material=True`` the result also carries the cotangents of ``mu``, ``lam`` and the
        lumped masses, and of each tangent's own ``d_mu`` and ``d_lam``: what the gradient with
        respect to a stiffness or density that varies from tet to tet is built from.
        """
        x, mu, lam, previous_position, previous_velocity = self._primals
        if len(direction_bars) != len(directions):
            raise ValueError("one cotangent per direction")

        def like(value, reference):
            if value is None:
                return jnp.zeros_like(reference)
            value = jnp.asarray(value, reference.dtype)
            if value.shape != reference.shape:
                raise ValueError(f"an array has shape {value.shape}, expected {reference.shape}")
            return value

        packed = tuple((like(d.position, x), like(d.d_mu, mu), like(d.d_lam, lam),
                        like(d.d_previous_position, x), like(d.d_previous_velocity, x)) for d in directions)
        bars = tuple((like(c.position, x), like(c.velocity, x), like(c.reaction, x)) for c in direction_bars)
        rule = self._pull_material if material else self._pull
        a_bar, b_bar, rest_bar, previous_bars, infos, *extra = rule(
            self._lin, self._detected, *self._primals, packed, like(position_bar, x), like(velocity_bar, x),
            like(reaction_bar, x), bars)
        infos = np.asarray(infos)
        iterations, bad_curvature = int(infos[:, 0].max()), bool(infos[:, 1].any())
        if self._require_converged and (bad_curvature or iterations >= self._cap):
            raise RuntimeError(
                f"tangent pull: an adjoint solve did not converge ({iterations} CG iterations of "
                f"{self._cap}, bad curvature: {bad_curvature}); its result is not valid")
        return StepPullback(a_bar, b_bar, rest_bar, previous_bars, iterations, bad_curvature, *extra)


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
    linearize, push, pull, pull_material = _make_rules(solver.options, forcing, cap)
    x = result.state.position
    material = problem.material
    detected = detect_at(solver, problem, result.carry, x)
    primals = (x, material.mu, material.lam, state.position, state.velocity)
    lin = linearize(detected, result.carry.space, *primals)
    return StepLinearization(push, lin, detected, primals, require_converged, cap, pull, pull_material)


def tangent_step(solver, problem, state, result, *, require_converged: bool = True, **directions) -> StepTangent:
    """The derivative of one step along one direction: ``linearize_step(...).tangent(**directions)``.

    For several directions at the same step, call ``linearize_step`` once and ``tangent`` on it
    for each: the linearization is the expensive part.
    """
    return linearize_step(solver, problem, state, result, require_converged=require_converged).tangent(**directions)
