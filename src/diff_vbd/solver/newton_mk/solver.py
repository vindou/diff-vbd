"""``NewtonMkSolver``: the experimental megakernel Newton-Krylov solver behind ``simulate``.

One step: one small compiled call makes the inertial target, the adaptive guess and the first
iterate; on the steps that rebuild the coarse inverse a second one detects the mesh pairs at the
step's start and builds it; then the megakernel runs the whole step, including the stop threshold
(gradient RMS at the step's start, free residual at the guess) and the truncation of the first
iterate; a last compiled call updates the velocity and packs what the host reads.

Limits: CUDA device, float64, cubic contact, the GPU detector for mesh pairs. Every constitutive
law of ``solver.constitutive`` has a kernel (``laws.py``).
Experimental and opt-in (``solver.type: newton_mk``); VBD is the package default.
"""

import dataclasses
import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.model import SimulationProblem, SimulationState
from diff_vbd.setup.boundary_conditions import evaluate_dirichlet_targets
from diff_vbd.solver.newton_mk import coarse, kernel, laws
from diff_vbd.solver.newton_mk.detector import GpuDetector, PairOverflow
from diff_vbd.solver.newton_mk.kernels import next_power_of_two
from diff_vbd.solver.newton_mk.options import ON_NOT_CONVERGED, NewtonMkOptions
from diff_vbd.solver.newton_mk.stepping import (
    adaptive_initial_guess,
    tracks_pairs,
    truncate_from_anchor,
)
from diff_vbd.solver.potential import variational_energy
from diff_vbd.solver.stepping import StepResult, predict_inertial_target, update_velocity

#: The contact separation DAT keeps, as a fraction of ``contact.d_hat``.
SEPARATION_FRACTION = 1.0e-4


class StepSetup(NamedTuple):
    """What ``NewtonMkSolver.prepare`` hands to the kernel for one step."""

    problem: Any  #: the problem as the kernel takes it (pair buffers are not read)
    target: jnp.ndarray  #: inertial target
    prescribed_position: jnp.ndarray
    prescribed_velocity: jnp.ndarray
    first: jnp.ndarray  #: the first iterate before truncation (the kernel truncates it)
    guess: jnp.ndarray  #: the adaptive guess, where the threshold's second residual is measured
    space: dict  #: coarse arrays with the inverse this step uses
    rebuilt: bool
    device: dict  #: query radius, relaxation, separation


class NewtonMkNotConverged(RuntimeError):
    """A step ended above its stop threshold (``on_not_converged="raise"``)."""


class StepReport(NamedTuple):
    """What the last step did.

    ``residual`` is the free residual at the kernel's latest stop test: the final one when the step
    converged, the one before the last update when the pass budget ran out. ``start_residual`` is the
    gradient RMS at the step's start position and ``guess_residual`` the free residual at the adaptive
    guess; the threshold is ``stop_ratio`` times the smaller of the two.
    """

    converged: bool
    passes: int
    cg_iterations: int
    residual: float
    threshold: float
    start_residual: float
    guess_residual: float
    pairs_found: int
    rebuilt: bool
    #: The loop left through the stall exit. ``converged`` is then true if the residual is within
    #: ``stop_ratio`` of the start residual, or if the stall sits on the line search's rounding floor
    #: (``_at_rounding_floor``). The second case puts no bound on ``residual``: read it before relying
    #: on the state (``gradient.step_is_trusted`` does, for the implicit gradient).
    stalled: bool = False
    #: The contact query radius the step used (``adaptive_radius_passes`` changes it per step).
    query_radius: float = 0.0
    #: Passes in which DAT shortened the update of at least one vertex at a collider or a pair, and
    #: passes in which the travel cap of the query radius shortened a vertex that no contact held.
    contact_limited_passes: int = 0
    radius_limited_passes: int = 0
    #: Extra moves made along the rest of cap-limited updates (``advance_moves``), over the step.
    advances: int = 0


@dataclasses.dataclass
class NewtonMkCarry:
    """What the solver keeps between steps.

    It is tied to the problem ``init_carry`` was given: the coarse space, the device constants (from
    ``contact.d_hat``) and, when no boundary condition depends on time, the Dirichlet targets are
    made once from it. Later steps may pass a problem with other material values or state, not one
    with another mesh, contact distance or boundary conditions.
    """

    space: dict  #: fixed coarse and pattern arrays, and the current coarse inverse (``C``, ``E``)
    detector: Any  #: ``GpuDetector`` or ``None``
    step_function: Any  #: the jitted megakernel call
    rebuild_function: Any  #: the jitted coarse rebuild
    previous_velocity: jnp.ndarray
    steps: int = 0  #: steps that ran at least one Newton pass
    #: Such steps since the coarse inverse was last rebuilt; ``None`` before the first rebuild. A step
    #: that takes no pass does not age the inverse, so a scene at rest is not rebuilt for again.
    since_rebuild: int | None = None
    report: StepReport | None = None
    start_function: Any = None  #: target, guess and first iterate (``_make_start``)
    detect_rebuild_function: Any = None  #: detection and coarse rebuild in one call, tied to the detector
    finish_function: Any = None  #: velocity update and packed read-back, tied to the detector
    #: Device constants made once: query radius, relaxation, separation; and the unit step fraction.
    device: dict | None = None
    unit: Any = None
    #: Dirichlet targets when no boundary condition depends on time (``None`` otherwise).
    fixed_targets: tuple | None = None
    #: ``laws.law_record`` of the material's constitutive law (``None``: stable Neo-Hookean), made
    #: once: the law's own coefficients are read when the carry is made, ``mu`` and ``lam`` every step.
    law: Any = None


@functools.lru_cache(maxsize=8)
def _make_start(options: NewtonMkOptions):
    """``(problem, state, previous velocity, prescribed, radius, relaxation) -> (target, guess, first
    iterate, radius of this step)``, compiled.

    The radius comes back unchanged unless ``adaptive_radius_passes`` is set (see the option).
    Cached by options, so that every carry of a solver shares one compiled function.
    """
    adaptive = options.initial_guess == "adaptive"
    passes = float(options.adaptive_radius_passes) if options.adaptive_radius_scope == "step" else 0.0
    widest = options.query_radius_max_factor / options.query_radius_factor
    margin = float(options.cap_margin_factor)

    @jax.jit
    def start(problem, state, previous_velocity, prescribed_position, query_radius, relaxation):
        locked = problem.boundary_conditions.dirichlet_component_mask
        target = predict_inertial_target(problem, state)
        guess = jnp.where(locked, prescribed_position, adaptive_initial_guess(problem, state, previous_velocity))
        first = guess if adaptive else jnp.where(locked, prescribed_position, state.position)
        radius = query_radius
        if passes > 0.0:
            move = jnp.where(locked, prescribed_position, target) - state.position
            travel = jnp.sqrt(jnp.max(jnp.sum(move * move, axis=-1)))
            radius = jnp.clip(margin * problem.contact.params.d_hat + travel / (0.5 * relaxation * passes),
                              query_radius, widest * query_radius)
        return target, guess, first, radius

    return start


def _make_rebuild(detector, rebuild_function):
    """The coarse inverse at the step's first iterate, compiled with the detection it needs.

    The linearisation point is the first iterate as JAX truncates it; the kernel truncates the same
    displacement itself, and the two agree to rounding.
    """

    @jax.jit
    def rebuild(problem, space, start, first, query_radius, relaxation, separation, law=None):
        detected = problem
        if detector is not None:
            detected, _, _ = detector.on_device(problem, start, query_radius)
        position, _ = truncate_from_anchor(detected, start, first, query_radius, relaxation, separation)
        return rebuild_function(detected, space, position, start, law)

    return rebuild


def _make_finish(detector):
    """``(problem, state, prescribed velocity, radius, result) -> (velocity, time, numbers, rows, contact)``.

    ``numbers`` packs what the host reads into one array (every separate scalar read costs about
    0.3 ms): passes, converged, stalled, residual, pairs found, smallest squared distance, positions
    finite, threshold, start residual, guess residual, residual not finite, query radius. ``contact`` is the problem's contact data with
    the pair set of the kernel's last detection (``None`` without a detector).
    """

    @jax.jit
    def finish(problem, state, prescribed_velocity, query_radius, result):
        velocity = update_velocity(problem, state, result.position, prescribed_velocity)
        f = jnp.float64
        numbers = jnp.stack([
            result.passes.astype(f), result.converged.astype(f), result.stalled.astype(f), result.residual.astype(f),
            result.found.astype(f), result.min_sq.astype(f), jnp.all(jnp.isfinite(result.position)).astype(f),
            jnp.asarray(result.threshold, f), result.start_residual.astype(f), result.guess_residual.astype(f),
            result.info[7].astype(f), jnp.asarray(result.widest_radius, f)])
        contact = None
        if detector is not None:
            old = problem.contact.state
            valid = jnp.arange(result.pair_type.shape[0]) < result.pair_count
            contact = detector._with_pairs(
                problem, query_radius, result.pair_vertices.astype(old.pair_vertices.dtype),
                result.pair_type.astype(old.pair_type.dtype), valid).contact
        return velocity, state.time + problem.solver.dt, numbers, result.rows, contact

    return finish


def _at_rounding_floor(rows, stall_passes: int) -> bool:
    """Whether a stalled step sits on the line search's rounding floor.

    The line search compares energy values and cannot resolve a decrease smaller than their rounding
    (measured: residuals of 1e-9 to 5e-9 on the test scenes). The kernel leaves through the stall exit
    only after ``stall_passes`` passes in a row whose step left the energy unchanged to rounding and
    which did not improve the residual. If every one of those passes also had a descent direction with
    good curvature, the Newton step is sound and the energy cannot tell it from no step: the state is
    a minimiser to the precision of the energy. A stall with a bad direction stays not converged.
    """
    if stall_passes <= 0 or len(rows) < stall_passes:
        return False
    return bool(np.all(rows[-stall_passes:, 9] == 0.0))


class NewtonMkSolver:
    """The megakernel solver with the ``stepping.Solver`` interface. See the module docstring."""

    def __init__(self, options: NewtonMkOptions | None = None):
        self.options = options or NewtonMkOptions()
        #: The report of the most recent step (also on the carry).
        self.last_report: StepReport | None = None

    def _settings(self) -> kernel.KernelSettings:
        o = self.options
        return kernel.KernelSettings(single=o.single_precision_pcg, near_separations=o.near_separations,
                                     probe_separations=o.probe_separations, forcing=o.forcing, max_cg=o.max_cg,
                                     max_backtracks=o.max_backtracks, stall_passes=o.stall_passes,
                                     stop_ratio=o.stop_ratio, round_off_ratio=o.round_off_ratio,
                                     stop_absolute=o.stop_absolute, cap_margin_factor=o.cap_margin_factor,
                                     cap_uniform=o.cap_mode == "uniform",
                                     local_radius_passes=o.adaptive_radius_passes if o.adaptive_radius_scope == "vertex" else 0.0,
                                     local_radius_max_factor=o.query_radius_max_factor,
                                     advance_moves=o.advance_moves)

    def _device(self, problem, dtype) -> dict:
        d_hat = float(problem.contact.params.d_hat)
        return dict(
            query_radius=jnp.asarray(self.options.query_radius_factor * d_hat, dtype=dtype),
            relaxation=jnp.asarray(self.options.gap_fraction, dtype=dtype),
            separation=jnp.asarray(SEPARATION_FRACTION * d_hat, dtype=dtype),
        )

    def init_carry(self, problem: SimulationProblem, state: SimulationState) -> NewtonMkCarry:
        if state.position.dtype != jnp.float64:
            raise ValueError("solver 'newton_mk' needs float64 positions (run with --precision float64)")
        material_law = getattr(problem.material, "law", None)
        laws.law_kind(material_law)  # raises for a law the kernels do not implement
        if len(problem.boundary_conditions.rigid_region_specs) > 0:
            raise ValueError("solver 'newton_mk' does not support rigid regions (the VBD solver projects them)")
        params = problem.contact.params
        if bool(params.enabled) and not bool(params.use_cubic):
            raise ValueError("solver 'newton_mk' needs the cubic contact model (contact.model: cubic)")
        detector = GpuDetector(problem, capacity=self.options.pair_capacity) if tracks_pairs(problem) else None
        if detector is None and problem.contact.state.pair_vertices.shape[0] > 0:
            # No mesh pairs are tracked: the kernel takes a problem without pair buffers.
            problem = _without_pair_buffers(problem)
        fixed = None
        if _targets_are_fixed(problem.boundary_conditions):
            fixed = evaluate_dirichlet_targets(problem.boundary_conditions, 0.0, float(problem.solver.dt))
        rebuild_function = coarse.make_coarse_inverse()
        return NewtonMkCarry(
            space=coarse.coarse_space(problem, self.options.coarse_cells, state.position.dtype),
            detector=detector,
            step_function=kernel.make_step(detector, self._settings()),
            rebuild_function=rebuild_function,
            previous_velocity=state.velocity,
            start_function=_make_start(self.options),
            detect_rebuild_function=_make_rebuild(detector, rebuild_function),
            finish_function=_make_finish(detector),
            device=self._device(problem, state.position.dtype),
            unit=jnp.asarray(1.0, state.position.dtype),
            fixed_targets=fixed,
            law=None if material_law is None else laws.law_record(material_law),
        )

    def with_detector(self, carry: NewtonMkCarry, detector) -> NewtonMkCarry:
        """``carry`` with another detector (a larger pair buffer) and the calls compiled for it."""
        return dataclasses.replace(
            carry, detector=detector, step_function=kernel.make_step(detector, self._settings()),
            detect_rebuild_function=_make_rebuild(detector, carry.rebuild_function),
            finish_function=_make_finish(detector))

    def step(self, problem: SimulationProblem, state: SimulationState, carry: NewtonMkCarry, *,
             on_not_converged: str | None = None) -> StepResult:
        """One time step. A step that overflows the pair buffer is run again with a larger one.

        ``on_not_converged`` overrides the option of the same name for this call (``"raise"`` or
        ``"accept"``).
        """
        policy = self.options.on_not_converged if on_not_converged is None else on_not_converged
        if policy not in ON_NOT_CONVERGED:
            raise ValueError(f"on_not_converged must be one of {ON_NOT_CONVERGED}, got {policy!r}")
        while True:
            try:
                return self._step_once(problem, state, carry, policy)
            except PairOverflow as overflow:
                wanted = next_power_of_two(2 * overflow.found)
                if wanted > self.options.pair_capacity_max:
                    raise PairOverflow(
                        overflow.found, overflow.capacity,
                        f" in the step at time {float(state.time):g}; a buffer of {wanted} would be above "
                        f"solver.newton_mk.pair_capacity_max ({self.options.pair_capacity_max})",
                    ) from None
                carry = self.with_detector(carry, GpuDetector(problem, capacity=wanted))

    def prepare(self, problem: SimulationProblem, state: SimulationState, carry: NewtonMkCarry) -> "StepSetup":
        """Everything a step hands to the kernel: target, guess, first iterate, coarse inverse."""
        options = self.options
        device = carry.device
        if carry.fixed_targets is not None:
            prescribed_position, prescribed_velocity = carry.fixed_targets
        else:
            prescribed_position, prescribed_velocity = evaluate_dirichlet_targets(
                problem.boundary_conditions, float(state.time), float(problem.solver.dt)
            )
        if carry.detector is None:
            problem = _without_pair_buffers(problem)
        target, guess, first, radius = carry.start_function(
            problem, state, carry.previous_velocity, prescribed_position, device["query_radius"], device["relaxation"])
        if options.adaptive_radius_passes > 0.0 and options.adaptive_radius_scope == "step" and carry.detector is not None:
            device = {**device, "query_radius": radius}
        space = carry.space
        rebuilt = carry.since_rebuild is None or carry.since_rebuild >= options.coarse_rebuild_interval
        if rebuilt:
            inverse, empty = carry.detect_rebuild_function(
                problem, space, state.position, first, **device, law=carry.law)
            space = {**space, "C": inverse, "E": empty}
        return StepSetup(problem, target, prescribed_position, prescribed_velocity, first, guess, space, rebuilt, device)

    def _step_once(self, problem: SimulationProblem, state: SimulationState, carry: NewtonMkCarry,
                   on_not_converged: str | None = None) -> StepResult:
        options = self.options
        on_not_converged = options.on_not_converged if on_not_converged is None else on_not_converged
        setup = self.prepare(problem, state, carry)
        result = carry.step_function(
            setup.problem, setup.space, setup.first, setup.target, state.position, setup.prescribed_position, 0.0,
            budget=options.max_newton_passes, guess=setup.guess, law=carry.law, **setup.device,
        )
        position, space, rebuilt = result.position, setup.space, setup.rebuilt
        velocity, time, numbers, rows, contact = carry.finish_function(
            setup.problem, state, setup.prescribed_velocity, setup.device["query_radius"], result)
        numbers, rows = jax.device_get((numbers, rows))
        passes, converged, stalled, residual, found, min_sq, finite, threshold, rms_start, free_guess, lost, radius = (
            float(value) for value in numbers)
        passes, found = int(passes), int(found)
        # The overflow and intersection checks come first: a step that overflowed is run again.
        if carry.detector is not None:
            carry.detector.check(found, min_sq, where=f" in the step at time {float(state.time):g}")
        converged = bool(converged) or (bool(stalled) and (
            residual <= options.stop_ratio * rms_start or _at_rounding_floor(rows[:passes], options.stall_passes)))
        if bool(lost) or not bool(finite):
            # The kernel leaves its loop at the first residual that is not finite.
            raise FloatingPointError(
                f"newton_mk: non-finite {'residual' if bool(lost) else 'positions'} in the step at time "
                f"{float(state.time):g} (after {passes} Newton passes)")
        detected = setup.problem if contact is None else dataclasses.replace(setup.problem, contact=contact)
        report = StepReport(
            converged=bool(converged), passes=passes,
            cg_iterations=int(np.sum(rows[:passes, 2])),
            residual=float(residual), threshold=float(threshold),
            start_residual=float(rms_start), guess_residual=float(free_guess),
            pairs_found=int(found), rebuilt=bool(rebuilt), stalled=bool(stalled), query_radius=radius,
            contact_limited_passes=int(np.sum(rows[:passes, 10] > 0.0)),
            radius_limited_passes=int(np.sum(rows[:passes, 11] > 0.0)),
            advances=int(np.sum(rows[:passes, 12])),
        )
        self.last_report = report
        if not report.converged and on_not_converged == "raise":
            raise NewtonMkNotConverged(
                f"newton_mk: the step at time {float(state.time):g} ended after {passes} Newton passes with free "
                f"residual {report.residual:.3e} above its threshold {report.threshold:.3e} "
                f"(stop_ratio {options.stop_ratio:g}). Raise solver.newton_mk.max_newton_passes, rebuild the coarse "
                f"inverse more often (coarse_rebuild_interval), or set on_not_converged: accept to keep the step "
                f"and read the residual from the solver's last_report."
            )

        next_state = SimulationState(position=position, velocity=velocity, time=time)
        ran = 1 if passes > 0 else 0
        new_carry = dataclasses.replace(
            carry, space=space, previous_velocity=state.velocity, steps=carry.steps + ran,
            since_rebuild=(0 if rebuilt else carry.since_rebuild) + ran, report=report,
        )
        return StepResult(problem=detected, state=next_state, carry=new_carry, min_toi=carry.unit)

    def energy(self, problem, state, position):
        """The incremental potential of the step from ``state`` at ``position`` (for tests and reports)."""
        return variational_energy(problem, position, predict_inertial_target(problem, state), state.position)


def _targets_are_fixed(boundary_conditions) -> bool:
    """Whether the Dirichlet targets are the same at every step, so that one evaluation serves all.

    True when every group is held by an array, by position expressions that are plain numbers, or by
    velocity expressions that are all zero. Anything else (an expression that may use time) is
    evaluated every step; on a 280K-vertex bar that evaluation costs 15 ms a step.
    """
    for spec in boundary_conditions.dirichlet_specs:
        if spec.mode == "array":
            continue
        if spec.mode not in ("position", "velocity"):
            return False
        try:
            values = [float(component) for component in spec.components]
        except (TypeError, ValueError):
            return False
        if spec.mode == "velocity" and any(value != 0.0 for value in values):
            return False
    return True


def _without_pair_buffers(problem):
    """``problem`` with empty mesh-pair buffers (scenes whose contact is analytic colliders only)."""
    state = problem.contact.state
    if state.pair_vertices.shape[0] == 0:
        return problem
    empty = dataclasses.replace(
        state, pair_vertices=state.pair_vertices[:0], pair_type=state.pair_type[:0], pair_valid=state.pair_valid[:0]
    )
    return dataclasses.replace(problem, contact=dataclasses.replace(problem.contact, state=empty))
