"""The trace driver: one timestep of any method, with a row of measurements per iteration.

``run_step`` follows ``NedoSolver.step`` line for line -- inertial target, detection at
the anchor, DAT-truncated initial guess, then K iterations each re-detecting when a
vertex has travelled far enough -- but the proposal comes from a ``methods`` object and
every iteration also returns a fixed-length row (``ROW_FIELDS``).

Two protocols, both in ``rollout``:

* ``forced``: every step starts from the *reference* trajectory's state, and the
  solver's own result is discarded. Every method therefore solves the same problems, and
  its carry (NeDO's scale and history) still stays warm from step to step.
* ``free``: the solver rolls its own trajectory. For stability questions only.

Measurement is not free and is not charged: level 1 adds two energy evaluations and a
gradient per iteration, level 2 a short line scan. The ``evals_*`` columns count only
what the method itself spent.
"""

import dataclasses
import time

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.model import SimulationState
from diff_vbd.setup.boundary_conditions import evaluate_dirichlet_targets
from diff_vbd.solver.contact import dat
from diff_vbd.solver.contact.colliders import collider_normal, collider_signed_distance
from diff_vbd.solver.nedo.solver import (
    QUERY_RADIUS_FACTOR,
    _objective_gradient,
    _truncate_from_anchor,
    adaptive_initial_guess,
    detect_contact_set,
    host_contact,
    tracks_pairs,
)
from diff_vbd.solver.potential import variational_energy
from diff_vbd.solver.stepping import predict_inertial_target, update_velocity

ROW_FIELDS = (
    "grad_rms_before",  # RMS of the free-DOF gradient the proposal was made from
    "grad_rms_after",  # ... at the position the iteration ended at            (level 1)
    "energy_before",  # G before the update                                     (level 1)
    "energy_after",  # G after the truncated update                             (level 1)
    "g_dot_proposed",  # <g, proposed update>; negative is descent              (level 1)
    "g_dot_applied",  # <g, applied update>                                     (level 1)
    "norm_g",
    "norm_proposed",
    "norm_applied",
    "frac_nondescent_proposed",  # share of moving vertices with <g_i, u_i> >= 0 (level 1)
    "frac_nondescent_applied",
    "best_alpha",  # argmin over a grid of G(x + alpha * applied)               (level 2)
    "energy_best",  # G at that alpha                                           (level 2)
    "trunc_frac",  # share of vertices DAT scaled back
    "min_ratio",  # smallest DAT factor
    "anchor_travel",  # farthest any vertex is from the anchor
    "diag0",  # method diagnostics: NeDO min/max scale; Newton CG iterations/step length
    "diag1",
    "evals_gradient",  # includes the driver's one gradient per iteration
    "evals_energy",
    "evals_hvp",
    "evals_network",
    "free_rms_before",  # gradient RMS without contact reactions; see ``ContactFrame``
    "free_rms_after",  #                                                        (level 1)
    "blocked_frac",  # share of vertices resting against a contact at that position
    "evals_block",  # per-vertex 3x3 Hessian assemblies with their solves (block Jacobi)
)
_INDEX = {name: index for index, name in enumerate(ROW_FIELDS)}
_ALPHAS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

_iteration_cache: dict = {}

#: A vertex is *blocked* when a step of this many separations along its own descent
#: direction would be cut to less than half by DAT: it is resting against a contact plane
#: and the gradient left on it is a contact reaction, not an error the solve can remove.
_PROBE_SEPARATIONS = 10.0


def blocked_vertices(problem, position, gradient, query_radius, relaxation, separation):
    """Vertices whose descent direction is obstructed by a contact right where they are.

    With a penalty that is too soft for an impact, vertices end up on DAT's floor and the
    step becomes a constrained minimisation: the unconstrained gradient cannot vanish
    there. This is the geometry-free test, used for mesh pairs; analytic colliders get a
    proper normal projection in ``contact_frame``.
    """
    length = jnp.sqrt(jnp.sum(gradient * gradient, axis=1))
    direction = -gradient / jnp.where(length > 0.0, length, 1.0)[:, None]
    _, ratios = dat.truncate_displacement(
        problem.contact.params,
        problem.contact.colliders,
        problem.contact.state,
        position,
        _PROBE_SEPARATIONS * separation * direction,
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


def contact_frame(problem, position, gradient, query_radius, relaxation, separation) -> ContactFrame:
    distance, normal = nearest_collider(problem.contact.colliders, position)
    room = jnp.maximum(distance - separation, 0.0)
    near = room <= _PROBE_SEPARATIONS * separation
    active = near & (jnp.sum(gradient * normal, axis=1) > 0.0)
    blocked = blocked_vertices(problem, position, gradient, query_radius, relaxation, separation)
    return ContactFrame(active, blocked & jnp.logical_not(near), normal, room, distance)


def _free_rms(gradient, frame):
    kept = frame.project(gradient)
    return jnp.sqrt(jnp.mean(kept * kept))


def _make_iteration(method, level: int):
    """Build the jitted iteration of ``method`` at a measurement level."""

    @jax.jit
    def iteration(params, problem, mstate, x, target, step_start, prescribed, anchor, query_radius, relaxation, separation):
        locked = problem.boundary_conditions.dirichlet_component_mask

        def gradient(position):
            return jnp.where(locked, 0.0, _objective_gradient(problem, position, target, step_start))

        def energy(position):
            return variational_energy(problem, position, target, step_start)

        def hvp(position, vector):
            tangent = jnp.where(locked, 0.0, vector)
            return jax.jvp(gradient, (position,), (tangent,))[1]

        g = gradient(x)
        frame = contact_frame(problem, x, g, query_radius, relaxation, separation)
        env = _Env(
            energy=energy, gradient=gradient, hvp=hvp, locked=locked, problem=problem, target=target,
            step_start=step_start, contact=frame, relaxation=relaxation, separation=separation,
        )
        update, mstate, counts = method.propose(params, problem, x, g, mstate, env)
        update = jnp.where(locked, prescribed - x, update)
        truncated, ratios = dat.truncate_displacement(
            problem.contact.params,
            problem.contact.colliders,
            problem.contact.state,
            anchor,
            x + update - anchor,
            query_radius,
            relaxation,
            separation,
        )
        x_new = anchor + truncated
        applied = jnp.where(locked, 0.0, x_new - x)
        proposed = jnp.where(locked, 0.0, update)
        mstate = method.commit(mstate, g, proposed, applied, env)

        nan = jnp.asarray(jnp.nan, dtype=jnp.float64)
        travel = x_new - anchor
        row = {name: nan for name in ROW_FIELDS}
        row["grad_rms_before"] = jnp.sqrt(jnp.mean(g * g))
        row["free_rms_before"] = _free_rms(g, frame)
        row["blocked_frac"] = jnp.mean(frame.active | frame.held)
        row["trunc_frac"] = jnp.mean(ratios < 1.0)
        row["min_ratio"] = jnp.min(ratios)
        row["anchor_travel"] = jnp.sqrt(jnp.max(jnp.sum(travel * travel, axis=1)))
        diagnostics = method.diagnostics(mstate)
        row["diag0"], row["diag1"] = diagnostics[0], diagnostics[1]
        row["evals_gradient"] = counts[0] + 1.0
        row["evals_energy"], row["evals_hvp"], row["evals_network"] = counts[1], counts[2], counts[3]
        row["evals_block"] = counts[4]

        if level >= 1:
            g_after = gradient(x_new)
            row["grad_rms_after"] = jnp.sqrt(jnp.mean(g_after * g_after))
            row["free_rms_after"] = _free_rms(
                g_after, contact_frame(problem, x_new, g_after, query_radius, relaxation, separation)
            )
            row["energy_before"] = energy(x)
            row["energy_after"] = energy(x_new)
            row["g_dot_proposed"] = jnp.vdot(g, proposed)
            row["g_dot_applied"] = jnp.vdot(g, applied)
            row["norm_g"] = jnp.sqrt(jnp.vdot(g, g))
            row["norm_proposed"] = jnp.sqrt(jnp.vdot(proposed, proposed))
            row["norm_applied"] = jnp.sqrt(jnp.vdot(applied, applied))
            has_gradient = jnp.sum(g * g, axis=1) > 0.0
            for key, step in (("frac_nondescent_proposed", proposed), ("frac_nondescent_applied", applied)):
                moving = has_gradient & (jnp.sum(step * step, axis=1) > 0.0)
                uphill = moving & (jnp.sum(g * step, axis=1) >= 0.0)
                row[key] = jnp.sum(uphill) / jnp.maximum(jnp.sum(moving), 1)
        if level >= 2:
            alphas = jnp.asarray(_ALPHAS, dtype=x.dtype)
            energies = jax.vmap(lambda alpha: energy(x + alpha * applied))(alphas)
            energies = jnp.where(jnp.isfinite(energies), energies, jnp.inf)
            best = jnp.argmin(energies)
            row["best_alpha"], row["energy_best"] = alphas[best], energies[best]

        packed = jnp.stack([jnp.asarray(row[name], dtype=jnp.float64) for name in ROW_FIELDS])
        return x_new, mstate, packed

    return iteration


def iteration_function(method, level: int):
    key = (id(method), level)
    if key not in _iteration_cache:
        _iteration_cache[key] = _make_iteration(method, level)
    return _iteration_cache[key]


@dataclasses.dataclass(frozen=True)
class _Env:
    energy: object
    gradient: object
    hvp: object
    locked: object
    problem: object = None  # the detected problem, for methods that assemble local Hessians
    target: object = None  # inertial target
    step_start: object = None  # positions at the start of the timestep (friction's reference)
    contact: object = None  # the ``ContactFrame`` at the position proposed from
    relaxation: object = None  # DAT's relaxation ratio and separation floor
    separation: object = None


@jax.jit
def _residual_and_energy(problem, position, target, step_start, query_radius, relaxation, separation):
    gradient = _objective_gradient(problem, position, target, step_start)
    gradient = jnp.where(problem.boundary_conditions.dirichlet_component_mask, 0.0, gradient)
    frame = contact_frame(problem, position, gradient, query_radius, relaxation, separation)
    return (
        jnp.sqrt(jnp.mean(gradient * gradient)),
        variational_energy(problem, position, target, step_start),
        _free_rms(gradient, frame),
    )


def _device(problem, dtype, relaxation: float = dat.DEFAULT_RELAXATION) -> dict:
    d_hat = float(problem.contact.params.d_hat)
    return dict(
        query_radius=jnp.asarray(QUERY_RADIUS_FACTOR * d_hat, dtype=dtype),
        relaxation=jnp.asarray(relaxation, dtype=dtype),
        separation=jnp.asarray(1.0e-4 * d_hat, dtype=dtype),
    )


def residual_and_energy(problem, position, target, step_start, device=None) -> tuple[float, float, float]:
    """Gradient RMS, G, and the gradient RMS without contact-blocked vertices.

    The last is the residual everything is judged by; the first is kept for comparison
    with numbers that predate it.
    """
    device = device or _device(problem, position.dtype)
    rms, value, free = _residual_and_energy(problem, position, target, step_start, **device)
    return float(rms), float(value), float(free)


@dataclasses.dataclass
class StepOutput:
    detected: object
    state: SimulationState
    mstate: object
    rows: np.ndarray  # (iterations run, len(ROW_FIELDS))
    rms_start: float  # at the step's starting position
    energy_start: float
    rms_final: float
    energy_final: float
    redetections: int
    seconds: float
    rms_guess: float = float("nan")  # at the shared initial guess; the baseline for summaries
    energy_guess: float = float("nan")
    free_guess: float = float("nan")  # the contact-aware residual at the guess and at the end
    free_final: float = float("nan")


def run_step(
    method,
    params,
    problem,
    state,
    mstate,
    previous_velocity,
    budget: int,
    *,
    level: int = 1,
    stop_ratio: float | None = None,
    stop_absolute: float = 0.0,
    stall: int = 6,
    host=None,
    relaxation: float = dat.DEFAULT_RELAXATION,
    reanchor: str = "travel",
    guess: str = "adaptive",
    solution=None,
) -> StepOutput:
    """One timestep of ``method``; mirrors ``NedoSolver.step``.

    ``stop_ratio`` ends the step early once the gradient RMS has fallen to that fraction
    of its value at the step's start (used by the reference solver), or below
    ``stop_absolute`` (the rounding floor of the gradient), or once ``stall`` iterations
    in a row have failed to improve on the best residual by a tenth -- a solve sitting on
    its rounding floor would otherwise spend the whole budget there. It costs a device
    read per iteration, so leave it ``None`` for timing.

    ``reanchor`` is where DAT measures its bound from. ``"travel"`` is the production
    rule: the anchor stays put until some vertex has travelled far enough to need a new
    detection, so the bound applies to the displacement *accumulated* since then and a
    vertex that reaches it stays pinned. ``"always"`` moves the anchor (and re-detects)
    before every iteration, so only the current update is truncated; the reference
    solver needs this to converge through an impact.

    ``guess`` is the first iterate: ``adaptive`` (production), ``previous``, ``velocity``
    (constant velocity), ``acceleration`` (constant acceleration), ``inertial``, or
    ``oracle:F``, which starts a fraction ``F`` of the adaptive guess's error away from
    ``solution``. The baseline ``rms_guess`` is always measured at the adaptive guess.
    """
    if reanchor not in ("travel", "always"):
        raise ValueError(f"unknown reanchor rule {reanchor!r}")
    dtype = state.position.dtype
    d_hat = float(problem.contact.params.d_hat)
    query_radius = QUERY_RADIUS_FACTOR * d_hat
    device = _device(problem, dtype, relaxation)
    pairs = tracks_pairs(problem)
    redetect_at = 0.5 * relaxation * query_radius * (1.0 - 1.0e-6)
    iteration = iteration_function(method, level)

    started = time.perf_counter()
    prescribed_position, prescribed_velocity = evaluate_dirichlet_targets(
        problem.boundary_conditions, float(state.time), float(problem.solver.dt)
    )
    locked = problem.boundary_conditions.dirichlet_component_mask
    target = predict_inertial_target(problem, state)

    anchor = state.position
    detected = detect_contact_set(problem, anchor, query_radius, host=host)
    rms_start, energy_start, _ = residual_and_energy(detected, state.position, target, state.position, device)

    shared = adaptive_initial_guess(problem, state, previous_velocity)
    shared = jnp.where(locked, prescribed_position, shared)
    # The baseline every summary divides by. The previous position is not a fair one: it
    # violates moving boundary conditions, so its energy can sit below the step's minimum.
    rms_guess, energy_guess, free_guess = residual_and_energy(detected, shared, target, state.position, device)
    first = shared
    if guess == "best":
        # Whichever of the truncated adaptive guess and the previous position has the lower
        # energy: truncating the guess can raise the energy gap 4 to 15 times at an impact
        # (loop log, 2026-12-08), while in free fall the adaptive guess is exact. Costs two
        # energy evaluations, which the step's rows do not charge.
        truncated_guess, _ = _truncate_from_anchor(detected, anchor, shared, **device)
        _, energy_truncated, _ = residual_and_energy(detected, truncated_guess, target, state.position, device)
        first = shared if energy_truncated <= energy_start else state.position
    elif guess != "adaptive":
        dt = problem.solver.dt
        if guess == "previous":
            first = state.position
        elif guess == "velocity":
            first = state.position + dt * state.velocity
        elif guess == "acceleration":
            first = state.position + dt * (2.0 * state.velocity - previous_velocity)
        elif guess == "inertial":
            first = target
        elif guess.startswith("oracle:"):
            if solution is None:
                raise ValueError("an oracle guess needs the reference solution (forced protocol)")
            solution = jnp.asarray(solution, dtype=dtype)
            first = solution + float(guess.split(":", 1)[1]) * (shared - solution)
        else:
            raise ValueError(f"unknown guess {guess!r}")
        first = jnp.where(locked, prescribed_position, first)
    position, _ = _truncate_from_anchor(detected, anchor, first, **device)
    if hasattr(method, "begin_step"):
        mstate = method.begin_step(mstate)
    if hasattr(method, "set_budget"):
        mstate = method.set_budget(mstate, budget)  # for rules that plan over the budget

    rows, redetections = [], 0
    best, since_best = np.inf, 0
    for _ in range(budget):
        if reanchor == "always":
            if rows:
                anchor = position
                if pairs:
                    detected = detect_contact_set(problem, anchor, query_radius, host=host)
                    redetections += 1
        elif pairs:
            travel = jnp.sqrt(jnp.max(jnp.sum((position - anchor) ** 2, axis=1)))
            if float(travel) >= redetect_at:
                anchor = position
                detected = detect_contact_set(problem, anchor, query_radius, host=host)
                redetections += 1
        position, mstate, row = iteration(
            params, detected, mstate, position, target, state.position, prescribed_position, anchor, **device
        )
        rows.append(row)
        if stop_ratio is not None:
            after = float(row[_INDEX["free_rms_after"]])
            if not np.isfinite(after) or after <= max(stop_ratio * min(rms_start, free_guess), stop_absolute):
                break
            if after < 0.9 * best:
                best, since_best = after, 0
            elif float(row[_INDEX["trunc_frac"]]) > 0.0:
                since_best = 0  # creeping up to a contact is slow progress, not a stall
            else:
                since_best += 1
                if since_best >= stall:
                    break

    rows = np.asarray(jnp.stack(rows)) if rows else np.zeros((0, len(ROW_FIELDS)))
    if not bool(jnp.all(jnp.isfinite(position))):
        raise FloatingPointError("non-finite positions")
    rms_final, energy_final, free_final = residual_and_energy(detected, position, target, state.position, device)
    seconds = time.perf_counter() - started

    next_state = SimulationState(
        position=position,
        velocity=update_velocity(problem, state, position, prescribed_velocity),
        time=state.time + problem.solver.dt,
    )
    return StepOutput(
        detected, next_state, mstate, rows, rms_start, energy_start, rms_final, energy_final, redetections, seconds,
        rms_guess, energy_guess, free_guess, free_final,
    )


def run_solver_step(solver, problem, state, carry, budget: int, previous_velocity=None):
    """One timestep of a black-box ``stepping.Solver`` (VBD): per-step numbers only.

    The solver starts from its own initial guess; ``rms_guess`` and ``energy_guess`` are
    still measured at the suite's shared guess so that every runner has the same baseline.
    """
    scheduled = dataclasses.replace(
        problem,
        solver=dataclasses.replace(problem.solver, iteration_schedule=jnp.arange(budget, dtype=jnp.int32)),
    )
    target = predict_inertial_target(problem, state)
    started = time.perf_counter()
    detected, next_state, carry, _ = solver.step(scheduled, state, carry)
    next_state.position.block_until_ready()
    seconds = time.perf_counter() - started
    rms_start, energy_start, _ = residual_and_energy(detected, state.position, target, state.position)
    rms_final, energy_final, free_final = residual_and_energy(detected, next_state.position, target, state.position)
    prescribed_position, _ = evaluate_dirichlet_targets(
        problem.boundary_conditions, float(state.time), float(problem.solver.dt)
    )
    guess = adaptive_initial_guess(problem, state, state.velocity if previous_velocity is None else previous_velocity)
    guess = jnp.where(problem.boundary_conditions.dirichlet_component_mask, prescribed_position, guess)
    rms_guess, energy_guess, free_guess = residual_and_energy(detected, guess, target, state.position)
    return next_state, carry, dict(
        rms_guess=rms_guess,
        energy_guess=energy_guess,
        free_guess=free_guess,
        free_final=free_final,
        rms_start=rms_start,
        energy_start=energy_start,
        rms_final=rms_final,
        energy_final=energy_final,
        redetections=0,
        seconds=seconds,
        evals_block=float(budget),  # one local Hessian assembly and solve per vertex per sweep
    )


def rollout(
    scene,
    runner,
    budget: int,
    steps: int,
    *,
    protocol: str = "forced",
    reference=None,
    level: int = 1,
    reanchor: str = "travel",
    guess: str = "adaptive",
    stop_ratio: float | None = None,
):
    """Roll ``runner`` over a scene; return ``(step_rows, iteration_rows, failure)``.

    ``runner`` is ``("method", method, params)`` or ``("solver", factory)``. With
    ``protocol="forced"`` the state before every step is ``reference``'s, and the
    reference's minimum energy for that step is recorded next to the solver's.
    """
    if protocol == "forced" and reference is None:
        raise ValueError("the forced protocol needs a reference trajectory")
    problem, state = scene.problem, scene.state
    if protocol == "forced":
        state = reference.state(0, state)
    host = host_contact(problem)

    kind = runner[0]
    if kind == "method":
        _, method, params = runner
        mstate = method.init(problem, state)
    else:
        if len(runner) > 2:
            problem = runner[2](problem)  # a change of solver options, e.g. Chebyshev on
        solver = runner[1]()
        carry = solver.init_carry(problem, state)
    previous_velocity = state.velocity

    step_rows, iteration_rows, failure = [], [], None
    for step in range(steps):
        try:
            if kind == "method":
                out = run_step(
                    method, params, problem, state, mstate, previous_velocity, budget, level=level, host=host,
                    reanchor=reanchor, guess=guess, stop_ratio=stop_ratio,
                    stall=budget + 1,  # a trace stops on the tolerance only, never on a stall
                    solution=reference.positions[step + 1] if protocol == "forced" else None,
                )
                mstate, next_state = out.mstate, out.state
                record = dict(
                    rms_guess=out.rms_guess,
                    energy_guess=out.energy_guess,
                    free_guess=out.free_guess,
                    free_final=out.free_final,
                    rms_start=out.rms_start,
                    energy_start=out.energy_start,
                    rms_final=out.rms_final,
                    energy_final=out.energy_final,
                    redetections=out.redetections,
                    seconds=out.seconds,
                )
                for index, row in enumerate(out.rows):
                    entry = {"step": step, "iteration": index}
                    entry.update({name: _clean(value) for name, value in zip(ROW_FIELDS, row)})
                    iteration_rows.append(entry)
            else:
                next_state, carry, record = run_solver_step(solver, problem, state, carry, budget, previous_velocity)
        except (ValueError, FloatingPointError) as error:
            failure = f"{type(error).__name__}: {str(error)[:160]}"
            break
        record["step"] = step
        if protocol == "forced":
            record["energy_reference"] = float(reference.energy_min[step])
        step_rows.append({key: _clean(value) for key, value in record.items()})
        previous_velocity = state.velocity
        state = reference.state(step + 1, state) if protocol == "forced" else next_state
    return step_rows, iteration_rows, failure


def _clean(value):
    """A JSON-safe number: non-finite floats become ``None``."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    value = float(value)
    return value if np.isfinite(value) else None
