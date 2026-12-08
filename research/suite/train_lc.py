"""Train the learned coefficients of ``learned.LearnedCoefficients``.

The loss is the energy gap left after a whole solve of ``K`` iterations, not after one:
each training sample is a recorded state of a training scene (tier TR), the solve is
unrolled from the shared initial guess with the contact truncation in the loop, and the
gradient is taken through all ``K`` iterations. ``K`` is drawn per sample, and the rule is
told ``K`` and the iteration index, so it can plan over the budget.

What is frozen inside an unrolled solve: the contact candidate set and the truncation
anchor are those of the step's start (the driver that evaluates the trained rule
re-detects as it goes), and the lagged preconditioner is built before the unroll.

The reference minimum of each step is used only to normalise the loss.
"""

import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np


def _samples(scene, reference, dtype):
    """Everything an unrolled solve of each recorded step needs, on the device."""
    from diff_vbd.setup.boundary_conditions import evaluate_dirichlet_targets
    from diff_vbd.solver.nedo.solver import (
        QUERY_RADIUS_FACTOR,
        _truncate_from_anchor,
        adaptive_initial_guess,
        detect_contact_set,
        host_contact,
    )
    from diff_vbd.solver.stepping import predict_inertial_target
    from research.suite import trace

    problem = scene.problem
    host = host_contact(problem)
    query_radius = QUERY_RADIUS_FACTOR * float(problem.contact.params.d_hat)
    device = trace._device(problem, dtype)
    locked = problem.boundary_conditions.dirichlet_component_mask
    samples = []
    previous_velocity = reference.state(0, scene.state).velocity
    for step in range(reference.steps):
        state = reference.state(step, scene.state)
        prescribed, _ = evaluate_dirichlet_targets(problem.boundary_conditions, float(state.time), float(problem.solver.dt))
        target = predict_inertial_target(problem, state)
        detected = detect_contact_set(problem, state.position, query_radius, host=host)
        guess = jnp.where(locked, prescribed, adaptive_initial_guess(problem, state, previous_velocity))
        start, _ = _truncate_from_anchor(detected, state.position, guess, **device)
        _, energy_start, _ = trace.residual_and_energy(detected, start, target, state.position, device)
        gap = energy_start - float(reference.energy_min[step])
        previous_velocity = state.velocity
        if not gap > 1.0e-9 * max(abs(energy_start), 1.0e-30):
            continue  # the guess already solves the step: nothing to learn from
        samples.append(
            dict(
                detected=detected,
                start=start,
                target=target,
                step_start=state.position,
                prescribed=prescribed,
                minimum=jnp.asarray(reference.energy_min[step], dtype=dtype),
            )
        )
    return samples, device


def make_loss(method, longest: int):
    """``loss(params, mstate, sample..., budget)`` and its gradient, jitted once per scene."""
    from diff_vbd.solver.contact import dat
    from diff_vbd.solver.nedo.solver import _objective_gradient
    from diff_vbd.solver.potential import variational_energy
    from research.suite.trace import _Env

    def loss(params, mstate, detected, start, target, step_start, prescribed, minimum, budget, query_radius, relaxation, separation):
        locked = detected.boundary_conditions.dirichlet_component_mask

        def gradient(position):
            return jnp.where(locked, 0.0, _objective_gradient(detected, position, target, step_start))

        def energy(position):
            return variational_energy(detected, position, target, step_start)

        def hvp(position, vector):
            return jax.jvp(gradient, (position,), (jnp.where(locked, 0.0, vector),))[1]

        env = _Env(
            energy=energy, gradient=gradient, hvp=hvp, locked=locked, problem=detected, target=target,
            step_start=step_start, relaxation=relaxation, separation=separation,
        )
        gap_start = energy(start) - minimum

        def relative(value):
            return jnp.log(jnp.maximum(value - minimum, 1.0e-10 * gap_start) / gap_start)

        mstate = method.set_budget(method.begin_step(mstate), budget)
        mstate = jax.lax.stop_gradient(method.prepare(mstate, env, start))
        method.prebuilt = True  # read when ``propose`` is traced below

        def body(carry, index):
            x, state = carry
            g = gradient(x)
            update, proposed_state, _ = method.propose(params, detected, x, g, state, env)
            update = jnp.where(locked, prescribed - x, update)
            truncated, _ = dat.truncate_displacement(
                detected.contact.params, detected.contact.colliders, detected.contact.state,
                step_start, x + update - step_start, query_radius, relaxation, separation,
            )
            x_new = step_start + truncated
            new_state = method.commit(
                proposed_state, g, jnp.where(locked, 0.0, update), jnp.where(locked, 0.0, x_new - x), env
            )
            active = index < budget
            x = jnp.where(active, x_new, x)
            state = jax.tree_util.tree_map(lambda new, old: jnp.where(active, new, old), new_state, state)
            return (x, state), jnp.where(active, relative(energy(x)), 0.0)

        (final, _), along = jax.lax.scan(body, (start, mstate), jnp.arange(longest))
        return relative(energy(final)) + 0.1 * jnp.sum(along) / budget, relative(energy(final))

    return jax.jit(jax.value_and_grad(loss, has_aux=True))


def main(arguments, say=print):
    import optax

    from research.suite import bench, learned
    from research.suite import reference as reference_store

    dtype = jnp.float64
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "arguments.json").write_text(json.dumps(vars(arguments), indent=2, default=str))
    budgets = [int(b) for b in arguments.budgets]
    method = learned.LearnedCoefficients(arguments.cells)

    scenes = []
    for spec in bench.select(["TR"], arguments.scenes, False):
        scene = bench.build(spec, dtype)
        if bench.invalid_reason(scene):
            say(f"{spec.id}: skipped, {bench.invalid_reason(scene)}")
            continue
        reference = reference_store.load(arguments.reference, scene)
        samples, device = _samples(scene, reference, dtype)
        if not samples:
            say(f"{spec.id}: no step with anything to solve, skipped")
            continue
        scenes.append(
            dict(
                id=spec.id,
                samples=samples,
                device=device,
                mstate=method.init(scene.problem, scene.state),
                loss=make_loss(method, max(budgets)),
            )
        )
        say(f"{spec.id}: {scene.num_vertices} vertices, {len(samples)} samples")
    if not scenes:
        raise SystemExit("no training scenes")

    rng = np.random.default_rng(arguments.seed)
    params = learned.init_params(jax.random.PRNGKey(arguments.seed), arguments.hidden)
    if arguments.resume:
        params = learned.load_params(arguments.resume)
    schedule = optax.cosine_decay_schedule(arguments.learning_rate, arguments.steps, alpha=0.01)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    optimizer_state = optimizer.init(params)

    def evaluate(scene, sample, budget, parameters):
        return scene["loss"](
            parameters, scene["mstate"], sample["detected"], sample["start"], sample["target"], sample["step_start"],
            sample["prescribed"], sample["minimum"], jnp.asarray(budget, jnp.int32), **scene["device"],
        )

    started = time.perf_counter()
    recent, skipped = [], 0
    log = open(out / "log.jsonl", "a")
    for step in range(1, arguments.steps + 1):
        total, finals, count = None, [], 0
        for _ in range(arguments.batch):
            scene = scenes[rng.integers(len(scenes))]
            sample = scene["samples"][rng.integers(len(scene["samples"]))]
            budget = budgets[rng.integers(len(budgets))]
            (value, final), gradient = evaluate(scene, sample, budget, params)
            flat = jnp.concatenate([leaf.reshape(-1) for leaf in jax.tree_util.tree_leaves(gradient)])
            if not (bool(jnp.isfinite(value)) and bool(jnp.all(jnp.isfinite(flat)))):
                skipped += 1
                continue
            total = gradient if total is None else jax.tree_util.tree_map(jnp.add, total, gradient)
            finals.append(float(final))
            count += 1
        if count:
            mean = jax.tree_util.tree_map(lambda leaf: leaf / count, total)
            updates, optimizer_state = optimizer.update(mean, optimizer_state, params)
            params = optax.apply_updates(params, updates)
            recent.extend(finals)
        if step % arguments.log_every == 0 or step == arguments.steps:
            window = recent[-arguments.log_every * arguments.batch :]
            record = dict(
                step=step,
                elapsed=time.perf_counter() - started,
                log_gap=float(np.mean(window)) if window else None,
                skipped=skipped,
            )
            log.write(json.dumps(record) + "\n")
            log.flush()
            say(f"step {step:6d}  mean log energy gap left {record['log_gap']}  skipped {skipped}  {record['elapsed']:.0f}s")
        if step % arguments.checkpoint_every == 0 or step == arguments.steps:
            learned.save_params(out / "latest.npz", params)
            learned.save_params(out / f"step_{step:06d}.npz", params)
    say("TRAIN DONE")
