"""Training NeDO, unsupervised: the incremental potential is the loss.

The procedure is Sec. 3.3 and Appendix A of the paper.

* A **pool** of simulation instances is kept alive. Each training step draws a batch of
  them and advances each by *one* optimisation iteration; the loss for an instance is
  the incremental potential after that one learned update, ``G(x + dx(theta))``.
* Gradients flow through the current iteration only. The history the network reads and
  the state it starts from are constants.
* Each instance's parameter gradient is normalised before averaging, so an instance far
  from equilibrium (huge G, huge gradient) does not drown out one close to it.
* After its iteration budget an instance commits its state and starts the next
  timestep. It is re-drawn when it has run its rollout horizon, or blows up.
* The rollout horizon follows a curriculum: one timestep at first, with longer horizons
  unlocked as training proceeds, so early training is not spent on states that only a
  half-trained network could have produced.
* There is no contact truncation. The cubic contact energy is finite under penetration,
  so intersecting states are simply tolerated; the trained network meets DAT only at
  inference.

What differs from the paper is the data (tetrahedral bodies, see ``scenes``) and that the
batch is looped rather than stacked, because instances have different meshes.

The loop is written around one cost: reading a value back from the device. A training
step is a handful of small device calls, and each is cheap to *issue* but expensive to
*wait for* (around a millisecond on a good host, ten on a poor one). So everything the
host needs to know about a step -- did each instance stay finite, its gradient norm, how
far it has strayed -- is computed on the device and fetched in one read, after the
parameter update has already been issued; and what the host can know without asking
(the simulation time, the timestep) it keeps for itself.

Run it with ``python -m diff_vbd.solver.nedo.train --help``.
"""

import argparse
import dataclasses
import json
import pathlib
import time


def _parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Train a NeDO network.")
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--history-length", type=int, default=3)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--templates-per-kind", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--final-learning-rate", type=float, default=1.0e-7)
    parser.add_argument("--optimizer", choices=("muon", "adam"), default="muon")
    parser.add_argument(
        "--horizon-unlock-every",
        type=int,
        default=5_000,
        help="Training steps between unlocking the next longer rollout horizon.",
    )
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--checkpoint-every", type=int, default=10_000)
    parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Checkpoint to continue from: its weights, and its step count, from which the "
            "learning-rate schedule, the horizon curriculum and the step numbering go on. "
            "The optimizer's moments are not in a checkpoint and start fresh, and the "
            "instance pool is drawn anew."
        ),
    )
    return parser.parse_args(argv)


def recorded_arguments(arguments) -> dict:
    """The arguments as a checkpoint records them: directories by name, not by absolute path.

    A checkpoint is a file that gets shared; where it was trained (a home directory, a
    user name) is not part of what it is.
    """
    recorded = dict(vars(arguments))
    for key in ("out", "resume"):
        if recorded.get(key) is not None:
            recorded[key] = pathlib.PurePath(str(recorded[key])).name
    return recorded


def resume_step(header: dict, steps: int) -> int:
    """The training step a checkpoint with this header was saved at (0 if it records none)."""
    step = header.get("metadata", {}).get("step", 0)
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError(f"the checkpoint records step {step!r}, not a step count")
    if step >= steps:
        raise ValueError(
            f"the checkpoint is at step {step}, and --steps is {steps}: nothing left to train "
            f"(--steps is the total, not the number of further steps)"
        )
    return step


ITERATION_BUDGETS = (10, 20, 30)
HORIZONS = (1, 2, 4, 8, 16, 32, 64, 128)
HORIZON_WINDOW = 6


def unlocked_horizons(step: int, unlock_every: int) -> tuple[int, ...]:
    """The rollout horizons a new instance may draw at this training step.

    One horizon to begin with, the next longer one every ``unlock_every`` steps, and
    never more than the ``HORIZON_WINDOW`` longest unlocked -- so the shortest are
    retired once the long ones are available.
    """
    unlocked = min(1 + step // unlock_every, len(HORIZONS))
    return HORIZONS[max(0, unlocked - HORIZON_WINDOW) : unlocked]


def main(argv=None):
    arguments = _parse_arguments(argv)

    import jax

    jax.config.update("jax_enable_x64", arguments.precision == "float64")

    import equinox as eqx
    import jax.numpy as jnp
    import numpy as np
    import optax

    from diff_vbd.model import SimulationState
    from diff_vbd.setup.boundary_conditions import evaluate_dirichlet_targets
    from diff_vbd.solver.nedo import scenes
    from diff_vbd.solver.nedo.checkpoint import load_network, read_header, save_network
    from diff_vbd.solver.nedo.network import NedoNetwork, parameter_count
    from diff_vbd.solver.nedo.solver import (
        INITIAL_SCALE_FRACTION,
        QUERY_RADIUS_FACTOR,
        NedoCarry,
        _objective_gradient,
        adaptive_initial_guess,
        detect_contact_set,
        force_scale_from,
        host_contact,
        make_carry,
        mean_edge_length,
        propose_update,
    )
    from diff_vbd.solver.nedo.graph import build_mesh_graph
    from diff_vbd.solver.potential import variational_energy
    from diff_vbd.solver.stepping import predict_inertial_target, update_velocity

    dtype = jnp.float64 if arguments.precision == "float64" else jnp.float32
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "arguments.json").write_text(json.dumps(vars(arguments), indent=2))

    rng = np.random.default_rng(arguments.seed)
    templates = scenes.build_templates(rng, dtype, arguments.templates_per_kind)
    for template in templates:
        print(
            f"template {template.name}: {template.problem.mesh.rest_positions.shape[0]} "
            f"vertices, {template.problem.mesh.tets.shape[0]} tets",
            flush=True,
        )

    first_step = 0
    if arguments.resume:
        first_step = resume_step(read_header(arguments.resume), arguments.steps)
        print(f"resuming from {arguments.resume} at step {first_step}", flush=True)
        network = load_network(
            arguments.resume,
            history_length=arguments.history_length,
            width=arguments.width,
        )
    else:
        network = NedoNetwork(
            jax.random.PRNGKey(arguments.seed),
            history_length=arguments.history_length,
            width=arguments.width,
        )
    network = jax.tree_util.tree_map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf, network
    )
    print(f"network: {parameter_count(network)} parameters", flush=True)

    schedule = optax.cosine_decay_schedule(
        arguments.learning_rate,
        arguments.steps,
        alpha=arguments.final_learning_rate / arguments.learning_rate,
    )
    # The optimizer counts its own updates from zero; a resumed run is ``first_step`` in.
    resumed_schedule = lambda count: schedule(count + first_step)  # noqa: E731
    if arguments.optimizer == "muon":
        optimizer = optax.contrib.muon(resumed_schedule)
    else:
        optimizer = optax.adam(resumed_schedule)
    # The loop carries the network as its arrays alone. ``static`` -- the structure and
    # everything that is not a trained array -- is fixed, and is closed over by the two
    # jitted functions below. That lets them be plain ``jax.jit``: Equinox's
    # ``filter_jit`` re-partitions its arguments in Python on every call, which on a
    # slow host costs more than the call itself, nine times a step.
    parameters, static = eqx.partition(network, eqx.is_inexact_array)
    optimizer_state = optimizer.init(parameters)

    # ---- the one differentiated function -------------------------------------------

    @jax.jit
    def iteration_loss_and_gradient(parameters, problem, carry, position, target, step_start):
        locked = problem.boundary_conditions.dirichlet_component_mask
        gradient = _objective_gradient(problem, position, target, step_start)
        gradient = jnp.where(locked, 0.0, gradient)

        def loss(parameters):
            network = eqx.combine(parameters, static)
            update, scale = propose_update(network, carry.graph, gradient, carry)
            update = jnp.where(locked, 0.0, update)
            new_position = position + update
            value = variational_energy(problem, new_position, target, step_start)
            return value, (new_position, update, scale)

        (value, (new_position, update, scale)), parameter_gradient = (
            jax.value_and_grad(loss, has_aux=True)(parameters)
        )
        # Per-instance normalisation of the backward gradient (Appendix A).
        norm = optax.global_norm(parameter_gradient)
        parameter_gradient = jax.tree_util.tree_map(
            lambda leaf: leaf / (norm + 1.0e-20), parameter_gradient
        )
        new_carry = NedoCarry(
            scale=scale,
            gradient_history=jnp.concatenate(
                [gradient[None], carry.gradient_history[:-1]], axis=0
            ),
            update_history=jnp.concatenate(
                [update[None], carry.update_history[:-1]], axis=0
            ),
            previous_velocity=carry.previous_velocity,
            gradient_floor=carry.gradient_floor,
            scale_bounds=carry.scale_bounds,
            graph=carry.graph,
        )
        gradient_rms = jnp.sqrt(jnp.mean(gradient * gradient))
        healthy = (
            jnp.isfinite(value)
            & jnp.isfinite(norm)
            & jnp.all(jnp.isfinite(new_position))
            & jnp.all(jnp.isfinite(scale))
        )
        # An unhealthy instance contributes nothing; the host discards it once it has
        # read ``report``, which is after the update has been issued.
        parameter_gradient = jax.tree_util.tree_map(
            lambda leaf: jnp.where(healthy, leaf, 0.0), parameter_gradient
        )
        travel = jnp.max(jnp.abs(new_position - problem.mesh.rest_positions))
        # Everything the host needs to know about this iteration, in one small array.
        report = jnp.stack(
            [healthy.astype(gradient_rms.dtype), gradient_rms, travel.astype(gradient_rms.dtype)]
        )
        return parameter_gradient, new_position, new_carry, report

    @jax.jit
    def apply_gradients(parameters, optimizer_state, gradients, reports):
        """Average the healthy instances' gradients and step; return the stacked reports.

        With no healthy instance the network and the optimizer state are left exactly
        as they were (an all-zero gradient would still advance the moment estimates).
        """
        reports = jnp.stack(reports)
        count = jnp.sum(reports[:, 0])
        mean = jax.tree_util.tree_map(
            lambda *leaves: sum(leaves) / jnp.maximum(count, 1.0), *gradients
        )
        updates, new_state = optimizer.update(mean, optimizer_state, parameters)
        stepped = optax.apply_updates(parameters, updates)

        def keep(new, old):
            return jnp.where(count > 0.0, new, old)

        parameters = jax.tree_util.tree_map(keep, stepped, parameters)
        new_state = jax.tree_util.tree_map(keep, new_state, optimizer_state)
        return parameters, new_state, reports

    # ---- the instance pool ---------------------------------------------------------

    @dataclasses.dataclass
    class Instance:
        template: int
        problem: object
        state: SimulationState
        carry: NedoCarry
        horizon: int
        budget: int
        timestep: int = 0
        iteration: int = 0
        detected: object = None
        position: object = None
        target: object = None
        first_rms: float = 0.0
        last_rms: float = 0.0
        extent: float = 1.0
        # Host-side copies of device scalars, so that no step has to read them back.
        time: float = 0.0
        dt: float = 0.0
        query_radius: float = 0.0
        travel: float = 0.0
        host_boundary: object = None  # boundary conditions with NumPy leaves
        host_contact: object = None
        prescribed_velocity: object = None
        host_position: object = None  # the starting position, while it is still known

    # What every instance of a template shares, fetched from the device once.
    @dataclasses.dataclass
    class TemplateHost:
        graph: object
        boundary: object
        contact: object
        extent: float
        edge_length: float
        mean_unit_mass: float
        query_radius: float

    def template_host(template):
        problem = template.problem
        return TemplateHost(
            graph=build_mesh_graph(problem.mesh.tets, template.rest.shape[0], dtype=dtype),
            boundary=jax.tree_util.tree_map(np.asarray, problem.boundary_conditions),
            contact=host_contact(problem),
            extent=float(np.linalg.norm(template.rest.max(axis=0) - template.rest.min(axis=0))),
            edge_length=mean_edge_length(template.rest, problem.mesh.tets),
            mean_unit_mass=float(template.unit_mass.mean()),
            query_radius=QUERY_RADIUS_FACTOR * template.d_hat,
        )

    template_hosts = [template_host(template) for template in templates]

    def begin_timestep(instance):
        problem, state = instance.problem, instance.state
        # Targets for this timestep; the velocity half is kept for the commit.
        prescribed, instance.prescribed_velocity = evaluate_dirichlet_targets(
            instance.host_boundary, instance.time, instance.dt
        )
        query_radius = instance.query_radius
        # A new instance's position is still on the host; afterwards it is read back.
        position = state.position if instance.host_position is None else instance.host_position
        instance.host_position = None
        instance.detected = detect_contact_set(
            problem,
            position,
            query_radius,
            reject_intersections=False,
            host=instance.host_contact,
        )
        guess = adaptive_initial_guess(problem, state, instance.carry.previous_velocity)
        instance.position = jnp.where(
            problem.boundary_conditions.dirichlet_component_mask, prescribed, guess
        )
        instance.target = predict_inertial_target(problem, state)
        instance.iteration = 0

    # Wall time per phase since the last report, so the log says where a step goes.
    phase_seconds = {"issue": 0.0, "read": 0.0, "commit": 0.0, "new_instance": 0.0}

    def timed(phase, function):
        def wrapper(*args):
            begun = time.perf_counter()
            try:
                return function(*args)
            finally:
                phase_seconds[phase] += time.perf_counter() - begun

        return wrapper

    def new_instance(step):
        while True:
            index = int(rng.integers(len(templates)))
            template, host = templates[index], template_hosts[index]
            draw = scenes.draw_instance(template, rng)
            problem, state = scenes.instantiate(template, draw)
            carry = make_carry(
                host.graph,
                state.velocity,
                arguments.history_length,
                INITIAL_SCALE_FRACTION * host.extent,
                force_scale_from(
                    host.mean_unit_mass * draw.density,
                    host.edge_length,
                    draw.dt,
                    draw.mu + draw.lam,
                ),
            )
            instance = Instance(
                template=index,
                problem=problem,
                state=state,
                carry=carry,
                horizon=int(rng.choice(unlocked_horizons(step, arguments.horizon_unlock_every))),
                budget=int(rng.choice(ITERATION_BUDGETS)),
                extent=host.extent,
                time=0.0,
                dt=draw.dt,
                query_radius=host.query_radius,
                host_boundary=host.boundary,
                host_contact=host.contact,
                host_position=draw.position.astype(np.dtype(dtype)),
            )
            try:
                begin_timestep(instance)
            except ValueError:
                continue  # contact buffers overflowed on this draw; draw again
            return instance

    def commit_timestep(instance):
        """Accept the iterate as the new state. Returns False if the instance is done."""
        problem, state = instance.problem, instance.state
        prescribed_velocity = instance.prescribed_velocity
        instance.carry = eqx.tree_at(
            lambda c: c.previous_velocity, instance.carry, state.velocity
        )
        instance.state = SimulationState(
            position=instance.position,
            velocity=update_velocity(problem, state, instance.position, prescribed_velocity),
            time=state.time + problem.solver.dt,
        )
        instance.time += instance.dt
        instance.timestep += 1
        if instance.timestep >= instance.horizon:
            return False
        # Blown up without going non-finite: a body many times its own size away from
        # where it started is no longer a state worth learning from.
        if not instance.travel < 50.0 * instance.extent:
            return False
        try:
            begin_timestep(instance)
        except ValueError:
            return False
        return True

    # ``commit`` excludes the instance creation it may trigger: that is the caller's.
    new_instance = timed("new_instance", new_instance)
    commit_timestep = timed("commit", commit_timestep)

    pool = [new_instance(first_step) for _ in range(arguments.pool_size)]
    phase_seconds.update(dict.fromkeys(phase_seconds, 0.0))

    # ---- the loop --------------------------------------------------------------------

    log = open(out / "log.jsonl", "a")
    window = {"ratio": [], "reset": 0, "committed": 0, "skipped": 0}
    started = time.time()
    last_report = started

    def save(step, name):
        save_network(
            out / name,
            eqx.combine(parameters, static),
            metadata={"step": step, "arguments": recorded_arguments(arguments)},
        )

    for step in range(first_step + 1, arguments.steps + 1):
        chosen = rng.choice(len(pool), size=min(arguments.batch_size, len(pool)), replace=False)
        # Issue every instance's iteration and the parameter update without waiting on
        # any of them, then read all the reports back at once.
        begun = time.perf_counter()
        results = [
            iteration_loss_and_gradient(
                parameters,
                pool[slot].detected,
                pool[slot].carry,
                pool[slot].position,
                pool[slot].target,
                pool[slot].state.position,
            )
            for slot in chosen
        ]
        parameters, optimizer_state, reports = apply_gradients(
            parameters,
            optimizer_state,
            [result[0] for result in results],
            [result[3] for result in results],
        )
        issued = time.perf_counter()
        reports = np.asarray(reports)  # the step's one device read
        phase_seconds["issue"] += issued - begun
        phase_seconds["read"] += time.perf_counter() - issued
        if not reports[:, 0].any():
            window["skipped"] += 1

        for slot, (_, position, carry, _), (healthy, rms, travel) in zip(
            chosen, results, reports
        ):
            instance = pool[slot]
            if not healthy:
                window["reset"] += 1
                pool[slot] = new_instance(step)
                continue
            rms = float(rms)
            if instance.iteration == 0:
                instance.first_rms = rms
            instance.last_rms = rms
            instance.travel = float(travel)
            instance.position, instance.carry = position, carry
            instance.iteration += 1
            if instance.iteration >= instance.budget:
                if instance.first_rms > 0.0:
                    window["ratio"].append(instance.last_rms / instance.first_rms)
                window["committed"] += 1
                if not commit_timestep(instance):
                    pool[slot] = new_instance(step)

        if step % arguments.log_every == 0:
            now = time.time()
            ratios = np.asarray(window["ratio"]) if window["ratio"] else np.asarray([np.nan])
            record = {
                "step": step,
                "elapsed": now - started,
                "steps_per_second": arguments.log_every / (now - last_report),
                # The paper's metric: final over initial gradient norm within a timestep.
                # (The final gradient here is the one read by the last iteration, so
                # this slightly overstates what is left.)
                "residual_ratio_median": float(np.nanmedian(ratios)),
                "residual_ratio_mean_log10": float(np.nanmean(np.log10(ratios))),
                "timesteps": window["committed"],
                "resets": window["reset"],
                "skipped": window["skipped"],
                "horizons": list(unlocked_horizons(step, arguments.horizon_unlock_every)),
                "learning_rate": float(schedule(step)),
                # Milliseconds per training step in each phase: issuing the device
                # calls, waiting for them, moving instances to their next timestep, and
                # drawing new instances. The rest is this loop's own bookkeeping.
                "ms_per_step": {
                    phase: round(1000.0 * seconds / arguments.log_every, 3)
                    for phase, seconds in phase_seconds.items()
                },
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            window = {"ratio": [], "reset": 0, "committed": 0, "skipped": 0}
            phase_seconds.update(dict.fromkeys(phase_seconds, 0.0))
            last_report = now

        if step % arguments.checkpoint_every == 0:
            save(step, f"step_{step:07d}.eqx")
            save(step, "latest.eqx")

    save(arguments.steps, "latest.eqx")
    log.close()


if __name__ == "__main__":
    main()
