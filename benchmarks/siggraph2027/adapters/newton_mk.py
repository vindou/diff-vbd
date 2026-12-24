"""The ``newton_mk`` adapter: a canonical scene to a ``SimulationProblem``, and the free-rollout protocol.

Free rollout (``final.md`` §12.1, §12.2): one warm-up rollout from the canonical initial state
(repetition -1: it compiles, grows the pair buffer if the scene needs it, and with ``diagnostics``
also records energies, Jacobians and the trajectory), then ``repetitions`` independent rollouts,
each reset to the initial state. The reset keeps the warm-up's compiled calls and pair buffer and
clears everything a rollout accumulates (step counts, the coarse inverse's age, the previous
velocity), so the first step rebuilds the coarse inverse as a fresh solver would; a fresh
``init_carry`` would compile again, which is not simulation cost. In a timed repetition a step's
``wall_time_ms`` is the whole ``NewtonMkSolver.step`` call with the device synchronised before and
after, as a user of the solver pays it: target and guess, the coarse rebuild on the steps that have
one, the megakernel, and reading the report back. Nothing else runs between timed steps.
``setup_time_ms`` is ``init_carry`` (once, on the warm-up's first record); the warm-up's first step
time is dominated by compilation and is reported apart.

Fields of the §13.1 record the solver does not report yet are ``None``: the per-phase times,
line-search iterations, the start energy, the minimum curvature, active contacts, the minimum
separation and the intersection count (the last two are the collision auditor's to supply), and peak GPU
memory. The termination status is derived from the step report (``_status``); the kernel does not
yet name PCG failure or negative curvature, so those categories cannot occur here.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from benchmarks.siggraph2027 import records
from benchmarks.siggraph2027.scene import CanonicalScene, tet_jacobians

SOLVER_ID = "newton_mk"


def tuned_options(scene_id: str) -> dict:
    """The per-scene options the December speed table used (``benchmarks.newton_mk.scenes``)."""
    from benchmarks.newton_mk import scenes

    return dict(scenes.SCENES[scene_id].options) if scene_id in scenes.SCENES else {}


def build_problem(scene: CanonicalScene, dtype=None):
    """``(problem, state)`` of a canonical scene."""
    import jax.numpy as jnp

    from diff_vbd.model import SimulationState
    from diff_vbd.setup.problem_builder import assemble_problem

    dtype = jnp.float64 if dtype is None else dtype
    if scene.law != "stable_neo_hookean":
        raise NotImplementedError(f"{scene.scene_id}: law {scene.law!r} is not wired into the adapter yet")
    if np.ndim(scene.mu) != 0:
        raise NotImplementedError(f"{scene.scene_id}: per-tet materials are not wired into the adapter yet")
    if scene.contact.get("model", "cubic") != "cubic":
        raise ValueError(f"{scene.scene_id}: newton_mk has the cubic contact energy only")
    hints = scene.hints.get("newton_mk", {})
    free = jnp.asarray(~scene.dirichlet_mask, dtype=dtype)
    options = dict(
        dt=scene.dt, external_acceleration=scene.gravity, mu=float(scene.mu), lam=float(scene.lam), density=scene.density,
        contact_model="cubic", contact_d_hat=scene.contact["d_hat"], contact_kappa=scene.contact["kappa"],
        contact_friction_mu=scene.contact["friction"], contact_eps_v=scene.contact["eps_v"],
        colliders=[dict(collider) for collider in scene.colliders] or None, self_collision=scene.self_collision,
    )
    options.update(hints)
    problem = assemble_problem(jnp.asarray(scene.rest_positions, dtype=dtype), jnp.asarray(scene.tets), free, **options)
    state = SimulationState(position=jnp.asarray(scene.initial_position, dtype=dtype),
                            velocity=jnp.asarray(scene.initial_velocity, dtype=dtype), time=jnp.zeros((), dtype))
    return problem, state


def _status(report, options) -> str:
    if report.passes == 0:
        return "inactive"
    if report.converged:
        if report.residual <= report.threshold or report.residual <= options.stop_ratio * report.start_residual:
            return "converged"
        if options.stop_absolute > 0.0 and report.residual <= options.stop_absolute:
            return "converged_absolute"
        return "roundoff_floor"
    if report.stalled:
        return "line_search_stall"
    if report.passes >= options.max_newton_passes:
        return "newton_limit"
    return "error"


def free_rollout(scene: CanonicalScene, config: dict, run_id: str, emit, trajectory=None, workdir=None) -> dict:
    """Run the protocol; ``emit(record)`` receives every timestep record. Returns per-repetition setup facts."""
    import jax

    from diff_vbd.solver.newton_mk import NewtonMkOptions, NewtonMkSolver
    from diff_vbd.solver.newton_mk.solver import PairOverflow

    solver_config = config.get("solver", {})
    values = {}
    if solver_config.get("scene_options", "none") == "tuned":
        values.update(tuned_options(scene.scene_id))
    values.update(solver_config.get("options") or {})
    values["on_not_converged"] = "accept"  # a step above tolerance is a recorded result, not an exception
    options = NewtonMkOptions.from_mapping(values)
    solver = NewtonMkSolver(options)
    problem, state0 = build_problem(scene)
    steps = int(config.get("steps", scene.steps))
    diagnostics = bool(config.get("diagnostics", True))
    facts = dict(resolved_options={name: getattr(options, name) for name in options.__dataclass_fields__}, repetitions=[])

    jax.block_until_ready(state0.position)
    start = time.perf_counter()
    carry = solver.init_carry(problem, state0)
    jax.block_until_ready(carry.previous_velocity)
    setup_ms = 1e3 * (time.perf_counter() - start)
    for repetition in range(-1, int(config.get("repetitions", 5))):
        if repetition >= 0:
            setup_ms = 0.0
            carry = dataclasses.replace(carry, previous_velocity=state0.velocity, steps=0, since_rebuild=None, report=None)
        state, ended = state0, "completed"
        if repetition < 0 and trajectory is not None:
            trajectory.append(np.asarray(state.position))
        for step in range(steps):
            common = dict(run_id=run_id, scene_id=scene.scene_id, solver_id=SOLVER_ID, repetition=repetition, step=step,
                          setup_time_ms=setup_ms if step == 0 else 0.0)
            jax.block_until_ready(state.position)
            start = time.perf_counter()
            try:
                result = solver.step(problem, state, carry)
                jax.block_until_ready(result.state.position)
            except Exception as error:  # a failed step is a result: keep its reason and the time spent
                elapsed = 1e3 * (time.perf_counter() - start)
                status = "contact_buffer_overflow" if isinstance(error, PairOverflow) else "error"
                emit(records.timestep(**common, status=status, wall_time_ms=elapsed,
                                      simulation_time=float(state.time), error=f"{type(error).__name__}: {str(error)[:500]}"))
                ended = f"failed at step {step}: {status}"
                break
            elapsed = 1e3 * (time.perf_counter() - start)
            report = result.carry.report
            record = dict(
                common, status=_status(report, options), wall_time_ms=elapsed, simulation_time=float(result.state.time),
                newton_iterations=int(report.passes), pcg_iterations=int(report.cg_iterations),
                coarse_rebuilt=bool(report.rebuilt), absolute_residual=float(report.residual),
                relative_residual=float(report.residual / report.start_residual) if report.start_residual > 0.0 else None,
                stop_threshold=float(report.threshold), candidate_pairs=int(report.pairs_found))
            if repetition < 0 and diagnostics:
                position = np.asarray(result.state.position)
                jacobians = tet_jacobians(scene.rest_positions, scene.tets, position)
                record.update(final_energy=float(solver.energy(result.problem, state, result.state.position)),
                              minimum_jacobian=float(jacobians.min()), inverted_tet_count=int((jacobians <= 0.0).sum()))
                if trajectory is not None:
                    trajectory.append(position)
            emit(records.timestep(**record))
            state, carry = result.state, result.carry
        facts["repetitions"].append(dict(repetition=repetition, setup_time_ms=setup_ms, ended=ended))
    return facts
