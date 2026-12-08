"""Remote-side entry point of the suite. Run on a GPU host, through ``run.py``.

    python -m research.suite.cli scenes    [--tiers T1 T2] [--build]
    python -m research.suite.cli reference --tiers T1 --out DIR
    python -m research.suite.cli trace     --methods nedo:label=PATH vbd --tiers T1 \
                                           --budgets 5 10 20 30 --reference DIR --out DIR
    python -m research.suite.cli parity    --checkpoint PATH
    python -m research.suite.cli profile   --scenes T2-drop-n40 --checkpoint PATH --out DIR
    python -m research.suite.cli meanflow  --tiers T1 --reference DIR --out DIR

Methods for ``trace``:

    nedo:LABEL=CHECKPOINT            the learned solver
    WRAPPER@nedo:LABEL=CHECKPOINT    an oracle or safeguard around it (see ``oracles``)
    vbd, vbd-cheb:RHO                the production VBD solver, without and with Chebyshev
    newton                           the Newton-CG reference
    jacobi, bb, ncg, pncg, lbfgsM, plbfgsM, andersonM, cheb:RHO   (see ``classical``)

``trace`` writes ``steps.jsonl`` (one row per timestep), ``iterations.jsonl`` (one row
per iteration, methods only) and ``meta.json``. It is resumable: a (scene, method,
budget) combination already listed in ``completed.txt`` is skipped.
"""

import argparse
import json
import os
import pathlib
import socket
import sys
import time


def _parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def scene_arguments(command):
        command.add_argument("--tiers", nargs="*", default=[])
        command.add_argument("--scenes", nargs="*", default=[], help="Scene ids; overrides --tiers.")
        command.add_argument("--include-optional", action="store_true")
        command.add_argument("--precision", choices=("float32", "float64"), default="float64")

    scenes = commands.add_parser("scenes", help="List the benchmark; --build also assembles each scene.")
    scene_arguments(scenes)
    scenes.add_argument("--build", action="store_true")
    scenes.add_argument("--out", default=None)

    reference = commands.add_parser("reference", help="Solve scenes tightly and store the trajectories.")
    scene_arguments(reference)
    reference.add_argument("--out", required=True)
    reference.add_argument("--steps", type=int, default=None, help="Default: each scene's own length.")
    reference.add_argument("--tolerance", type=float, default=1.0e-10)
    reference.add_argument("--max-iterations", type=int, default=200)
    reference.add_argument("--overwrite", action="store_true")

    trace = commands.add_parser("trace", help="Run methods over scenes and record per-iteration rows.")
    scene_arguments(trace)
    trace.add_argument(
        "--methods",
        nargs="+",
        required=True,
        help="See the module docstring. Several nedo entries share one compilation.",
    )
    trace.add_argument("--reanchor", nargs="+", default=["travel"], choices=("travel", "always"),
                       help="DAT anchor rule(s); 'always' truncates only the current update (O7).")
    trace.add_argument("--guess", nargs="+", default=["adaptive"],
                       help="Initial guess(es): adaptive, previous, best (lower energy of truncated adaptive and previous), velocity, acceleration, inertial, oracle:F (O4).")
    trace.add_argument("--dt", type=float, nargs="+", default=[None],
                       help="Override the time step (free protocol only: references are per time step).")
    trace.add_argument("--stop-ratio", type=float, default=None,
                       help="Stop a step once the contact-aware residual is this fraction of the guess's.")
    trace.add_argument("--budgets", type=int, nargs="+", default=[5, 10, 20, 30])
    trace.add_argument("--protocol", choices=("forced", "free"), default="forced")
    trace.add_argument("--reference", default=None, help="Directory of references (forced protocol).")
    trace.add_argument("--steps", type=int, default=None)
    trace.add_argument("--level", type=int, choices=(0, 1, 2), default=1)
    trace.add_argument("--out", required=True)

    parity = commands.add_parser("parity", help="Check the trace driver against NedoSolver.step.")
    scene_arguments(parity)
    parity.add_argument("--checkpoint", required=True)
    parity.add_argument("--budget", type=int, default=10)
    parity.add_argument("--steps", type=int, default=3)

    profile = commands.add_parser("profile", help="E7: time each component of an iteration.")
    scene_arguments(profile)
    profile.add_argument("--checkpoint", required=True)
    profile.add_argument("--widths", type=int, nargs="*", default=[32, 48])
    profile.add_argument("--repeats", type=int, default=20)
    profile.add_argument("--out", required=True)

    meanflow = commands.add_parser("meanflow", help="O5: what stride a local network could take.")
    scene_arguments(meanflow)
    meanflow.add_argument("--reference", required=True)
    meanflow.add_argument("--at", type=int, nargs="+", default=[2, 8, 14], help="Recorded timesteps to start from.")
    meanflow.add_argument("--out", required=True)

    gate = commands.add_parser("flowgate", help="Mean-flow bound with truncation and after a coarse step.")
    scene_arguments(gate)
    gate.add_argument("--reference", required=True)
    gate.add_argument("--at", type=int, nargs="+", default=[2, 8, 14])
    gate.add_argument("--modes", nargs="+", default=["smooth"], choices=("smooth", "frozen", "live"))
    gate.add_argument("--cells", type=int, nargs="+", default=[0])
    gate.add_argument("--out", required=True)

    train = commands.add_parser("train-lc", help="Train the learned coefficients (see train_lc).")
    train.add_argument("--reference", required=True, help="Directory holding the TR references.")
    train.add_argument("--out", required=True)
    train.add_argument("--scenes", nargs="*", default=[])
    train.add_argument("--cells", type=int, default=0, help="Coarse grid cells along a body; 0 for none.")
    train.add_argument("--budgets", nargs="+", type=int, default=[5, 10, 20])
    train.add_argument("--steps", type=int, default=4000)
    train.add_argument("--batch", type=int, default=4)
    train.add_argument("--hidden", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=3.0e-3)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--resume", default=None)
    train.add_argument("--log-every", type=int, default=50)
    train.add_argument("--checkpoint-every", type=int, default=500)
    return parser.parse_args(argv)


def _meta(arguments) -> dict:
    version = pathlib.Path("SUITE_VERSION")
    return {
        "arguments": vars(arguments),
        "host": socket.gethostname(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "version": version.read_text().strip() if version.exists() else "unknown",
        "mem_fraction": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
    }


def main(argv=None):
    arguments = _parse(argv)

    if arguments.command == "train-lc":
        import jax

        jax.config.update("jax_enable_x64", True)
        from research.suite import train_lc

        def announce(message):
            print(message, flush=True)

        train_lc.main(arguments, announce)
        return

    import jax

    jax.config.update("jax_enable_x64", arguments.precision == "float64")
    import jax.numpy as jnp
    import numpy as np

    from research.suite import bench

    dtype = jnp.float64 if arguments.precision == "float64" else jnp.float32
    tiers = arguments.tiers or (["T1", "T2", "T3", "T4"] if not arguments.scenes else [])
    specs = bench.select(tiers, arguments.scenes, arguments.include_optional)

    def say(message):
        print(message, flush=True)

    # ---- scenes ------------------------------------------------------------------------
    if arguments.command == "scenes":
        records = []
        for spec in specs:
            record = spec.as_dict()
            if arguments.build:
                started = time.perf_counter()
                try:
                    scene = bench.build(spec, dtype)
                    record.update(
                        vertices=scene.num_vertices,
                        tets=int(scene.problem.mesh.tets.shape[0]),
                        fingerprint=scene.fingerprint,
                        build_seconds=round(time.perf_counter() - started, 2),
                        invalid=bench.invalid_reason(scene),
                    )
                except Exception as error:  # a size limit is a result here, not a crash
                    record.update(error=f"{type(error).__name__}: {str(error)[:200]}")
            records.append(record)
            say(json.dumps(record))
        if arguments.out:
            out = pathlib.Path(arguments.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "scenes.json").write_text(json.dumps(records, indent=2))
        return

    # ---- reference -----------------------------------------------------------------------
    if arguments.command == "reference":
        from research.suite import reference as reference_store

        out = pathlib.Path(arguments.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "meta.json").write_text(json.dumps(_meta(arguments), indent=2))
        summary_path = out / "summary.jsonl"
        for spec in specs:
            if reference_store.path_for(out, spec.id).exists() and not arguments.overwrite:
                say(f"{spec.id}: already present, skipped")
                continue
            say(f"{spec.id}: building")
            started = time.perf_counter()
            try:
                scene = bench.build(spec, dtype)
                reason = bench.invalid_reason(scene)
                if reason:
                    raise ValueError(f"invalid scene: {reason}")
                steps = arguments.steps or spec.steps
                say(f"{spec.id}: {scene.num_vertices} vertices, {steps} steps")
                result = reference_store.generate(
                    scene, steps, tolerance=arguments.tolerance, max_iterations=arguments.max_iterations, log=say
                )
                reference_store.save(out, scene, result)
                record = {
                    "scene": spec.id,
                    "vertices": scene.num_vertices,
                    "steps": steps,
                    "worst_ratio": float(result.ratio.max()),
                    "median_iterations": float(np.median(result.iterations)),
                    "seconds": round(time.perf_counter() - started, 1),
                }
            except Exception as error:
                record = {"scene": spec.id, "error": f"{type(error).__name__}: {str(error)[:300]}"}
            say(json.dumps(record))
            with open(summary_path, "a") as handle:
                handle.write(json.dumps(record) + "\n")
        return

    # ---- parity --------------------------------------------------------------------------
    if arguments.command == "parity":
        import dataclasses

        from diff_vbd.solver.nedo import NedoSolver
        from diff_vbd.solver.nedo.checkpoint import load_network
        from research.suite import trace as trace_driver
        from research.suite.methods import NedoMethod

        network = _load_network(arguments.checkpoint, dtype)
        method = NedoMethod(network.history_length)
        worst = 0.0
        for spec in specs:
            scene = bench.build(spec, dtype)
            reason = bench.invalid_reason(scene)
            if reason:
                say(f"{spec.id}: skipped, {reason}")
                continue
            problem = dataclasses.replace(
                scene.problem,
                solver=dataclasses.replace(
                    scene.problem.solver, iteration_schedule=jnp.arange(arguments.budget, dtype=jnp.int32)
                ),
            )
            solver = NedoSolver(network)
            carry, state = solver.init_carry(problem, scene.state), scene.state
            mstate, mine, previous_velocity = method.init(problem, scene.state), scene.state, scene.state.velocity
            scale = float(jnp.max(jnp.abs(scene.state.position)))
            difference = 0.0
            try:
                for _ in range(arguments.steps):
                    _, next_state, carry, _ = solver.step(problem, state, carry)
                    out = trace_driver.run_step(
                        method, network, problem, mine, mstate, previous_velocity, arguments.budget, level=0
                    )
                    previous_velocity, mine, mstate = mine.velocity, out.state, out.mstate
                    state = next_state
                    difference = max(difference, float(jnp.max(jnp.abs(state.position - mine.position))) / scale)
                    difference = max(difference, float(jnp.max(jnp.abs(carry.scale / mstate.scale - 1.0))))
            except (ValueError, FloatingPointError) as error:
                say(f"{spec.id}: stopped, {type(error).__name__}: {str(error)[:120]}")
                continue
            worst = max(worst, difference)
            say(f"{spec.id}: largest relative difference {difference:.3e}")
        say(f"PARITY worst {worst:.3e}")
        sys.exit(0 if worst < 1.0e-9 else 1)

    # ---- profile -------------------------------------------------------------------------
    if arguments.command == "profile":
        from diff_vbd.solver.nedo.network import NedoNetwork
        from research.suite import probes

        out = pathlib.Path(arguments.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "meta.json").write_text(json.dumps(_meta(arguments), indent=2))
        shipped = _load_network(arguments.checkpoint, dtype)
        networks = {f"width{shipped.width}": shipped}
        for width in arguments.widths:  # untrained: only the cost matters here
            fresh = NedoNetwork(jax.random.PRNGKey(0), history_length=shipped.history_length, width=width)
            networks[f"width{width}"] = jax.tree_util.tree_map(
                lambda leaf: leaf.astype(dtype) if hasattr(leaf, "astype") else leaf, fresh
            )
        with open(out / "profile.jsonl", "a") as handle:
            for spec in specs:
                scene = bench.build(spec, dtype)
                record = probes.profile(scene, networks, repeats=arguments.repeats)
                say(json.dumps(record))
                handle.write(json.dumps(record) + "\n")
        say("PROFILE DONE")
        return

    # ---- meanflow ------------------------------------------------------------------------
    if arguments.command == "meanflow":
        from research.suite import probes
        from research.suite import reference as reference_store

        out = pathlib.Path(arguments.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "meta.json").write_text(json.dumps(_meta(arguments), indent=2))
        with open(out / "meanflow.jsonl", "a") as handle:
            for spec in specs:
                scene = bench.build(spec, dtype)
                if bench.invalid_reason(scene):
                    continue
                reference = reference_store.load(arguments.reference, scene)
                started = time.perf_counter()
                rows = probes.meanflow(scene, reference, [step for step in arguments.at if step < reference.steps])
                for row in rows:
                    handle.write(json.dumps({"tier": spec.tier, "vertices": scene.num_vertices, **row}) + "\n")
                handle.flush()
                say(f"{spec.id}: {len(rows)} rows, {time.perf_counter() - started:.1f}s")
        say("MEANFLOW DONE")
        return

    if arguments.command == "flowgate":
        from research.suite import probes
        from research.suite import reference as reference_store

        out = pathlib.Path(arguments.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "meta.json").write_text(json.dumps(_meta(arguments), indent=2))
        with open(out / "flowgate.jsonl", "a") as handle:
            for spec in specs:
                scene = bench.build(spec, dtype)
                if bench.invalid_reason(scene):
                    continue
                reference = reference_store.load(arguments.reference, scene)
                at = [step for step in arguments.at if step < reference.steps]
                for mode in arguments.modes:
                    for cells in arguments.cells:
                        started = time.perf_counter()
                        try:
                            rows = probes.flowgate(scene, reference, at, mode=mode, cells=cells)
                        except Exception as error:  # one case must not end the run
                            say(f"{spec.id} {mode} c{cells}: FAILED {type(error).__name__}: {str(error)[:200]}")
                            continue
                        for row in rows:
                            handle.write(json.dumps({"tier": spec.tier, "vertices": scene.num_vertices, **row}) + "\n")
                        handle.flush()
                        say(f"{spec.id} {mode} c{cells}: {len(rows)} rows, {time.perf_counter() - started:.1f}s")
        say("FLOWGATE DONE")
        return

    # ---- trace ---------------------------------------------------------------------------
    import dataclasses

    from diff_vbd.solver.vbd import VbdSolver
    from research.suite import classical, oracles
    from research.suite import reference as reference_store
    from research.suite import trace as trace_driver
    from research.suite.methods import NedoMethod, NewtonCG

    if arguments.dt != [None] and arguments.protocol != "free":
        raise SystemExit("--dt needs --protocol free: a reference belongs to one time step")
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(_meta(arguments), indent=2))
    completed_path = out / "completed.txt"
    completed = set(completed_path.read_text().split("\n")) if completed_path.exists() else set()

    # One method object per architecture (and per wrapper), so checkpoints share a
    # compiled iteration.
    nedo_methods: dict = {}
    runners = []
    for entry in arguments.methods:
        wrapper, _, rest = entry.rpartition("@")
        if rest.startswith("nedo:"):
            label, _, checkpoint = rest[len("nedo:") :].partition("=")
            if not checkpoint:
                raise SystemExit(f"--methods {entry}: expected nedo:LABEL=CHECKPOINT")
            network = _load_network(checkpoint, dtype)
            key = (network.history_length, network.width, wrapper)
            if key not in nedo_methods:
                method = NedoMethod(network.history_length)
                if wrapper:
                    method = oracles.build(wrapper, method)
                    if method is None:
                        raise SystemExit(f"--methods {entry}: unknown wrapper {wrapper!r}")
                nedo_methods[key] = method
            name = f"{wrapper}@nedo:{label}" if wrapper else f"nedo:{label}"
            runners.append((name, ("method", nedo_methods[key], network)))
        elif entry == "vbd":
            runners.append(("vbd", ("solver", VbdSolver)))
        elif entry.startswith("vbd-cheb:"):
            rho = float(entry.split(":", 1)[1])

            def accelerate(problem, rho=rho):
                options = problem.solver.acceleration
                options = dataclasses.replace(
                    options,
                    enabled=jnp.asarray(True),
                    chebyshev_rho=jnp.asarray(rho, dtype=options.chebyshev_rho.dtype),
                )
                return dataclasses.replace(problem, solver=dataclasses.replace(problem.solver, acceleration=options))

            runners.append((entry, ("solver", VbdSolver, accelerate)))
        elif rest.startswith("lc") and "=" in rest and not wrapper:
            head, _, path = rest.partition("=")
            kind, _, label = head.partition(":")
            cells = int(kind[len("lc-c") :]) if kind.startswith("lc-c") else 0
            if kind not in ("lc", f"lc-c{cells}") or not label:
                raise SystemExit(f"--methods {entry}: expected lc:LABEL=PARAMS or lc-cN:LABEL=PARAMS")
            from research.suite import learned

            runners.append((f"{kind}:{label}", ("method", learned.LearnedCoefficients(cells), learned.load_params(os.path.expanduser(path)))))
        elif entry == "newton":
            runners.append(("newton", ("method", NewtonCG(), None)))
        elif classical.build(entry) is not None:
            runners.append((entry, ("method", classical.build(entry), None)))
        else:
            raise SystemExit(f"--methods {entry}: unknown method")

    with open(out / "steps.jsonl", "a") as step_file, open(out / "iterations.jsonl", "a") as iteration_file:
        for base_spec in specs:
            for dt in arguments.dt:
                spec = base_spec
                if dt is not None:
                    if base_spec.kind in ("evaluate", "train"):
                        raise SystemExit(f"{base_spec.id}: --dt cannot change a T1 scene, whose instance is drawn whole")
                    overrides = dict(base_spec.overrides)
                    overrides["dt"] = dt
                    spec = dataclasses.replace(base_spec, overrides=tuple(sorted(overrides.items())))
                scene = None
                usable = True
                for name, runner in runners:
                    if not usable:
                        break
                    for reanchor in arguments.reanchor:
                        for guess in arguments.guess:
                            if runner[0] == "solver" and (reanchor, guess) != ("travel", "adaptive"):
                                continue  # a black-box solver has neither knob
                            label = name
                            if reanchor != "travel":
                                label += f"[anchor={reanchor}]"
                            if guess != "adaptive":
                                label += f"[guess={guess}]"
                            for budget in arguments.budgets:
                                if not usable:
                                    break
                                key = f"{spec.id}|{label}|{budget}|{arguments.protocol}" + (f"|dt={dt:g}" if dt else "")
                                if key in completed:
                                    continue
                                if scene is None:
                                    scene = bench.build(spec, dtype)
                                    reason = bench.invalid_reason(scene)
                                    if reason:
                                        say(f"{spec.id}: skipped, {reason}")
                                        step_file.write(
                                            json.dumps({"scene": spec.id, "tier": spec.tier, "invalid": reason}) + "\n"
                                        )
                                        usable = False
                                        break
                                    reference = None
                                    if arguments.protocol == "forced":
                                        reference = reference_store.load(arguments.reference, scene)
                                steps = arguments.steps or spec.steps
                                if reference is not None:
                                    steps = min(steps, reference.steps)
                                started = time.perf_counter()
                                step_rows, iteration_rows, failure = trace_driver.rollout(
                                    scene, runner, budget, steps, protocol=arguments.protocol, reference=reference,
                                    level=arguments.level, reanchor=reanchor, guess=guess, stop_ratio=arguments.stop_ratio,
                                )
                                tags = {
                                    "scene": spec.id,
                                    "tier": spec.tier,
                                    "vertices": scene.num_vertices,
                                    "method": label,
                                    "budget": budget,
                                    "protocol": arguments.protocol,
                                    "dt": float(scene.problem.solver.dt),
                                }
                                for row in step_rows:
                                    step_file.write(json.dumps({**tags, **row}) + "\n")
                                for row in iteration_rows:
                                    iteration_file.write(json.dumps({**tags, **row}) + "\n")
                                if failure is not None:
                                    step_file.write(json.dumps({**tags, "step": len(step_rows), "failure": failure}) + "\n")
                                step_file.flush()
                                iteration_file.flush()
                                with open(completed_path, "a") as handle:
                                    handle.write(key + "\n")
                                ratios = [r["free_final"] / r["free_guess"] for r in step_rows if r.get("free_guess") and r.get("free_final") is not None]
                                geomean = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-300))))) if ratios else float("nan")
                                say(
                                    f"{spec.id:28s} {label:36s} K={budget:3d}"
                                    + (f" dt={dt:.5f}" if dt else "")
                                    + f"  steps {len(step_rows):3d}  ratio {geomean:.3e}  {time.perf_counter() - started:6.1f}s"
                                    + (f"  FAILED {failure}" if failure else "")
                                )
    say("TRACE DONE")


def _load_network(path, dtype):
    import jax

    from diff_vbd.solver.nedo.checkpoint import load_network

    network = load_network(os.path.expanduser(path))
    return jax.tree_util.tree_map(lambda leaf: leaf.astype(dtype) if hasattr(leaf, "astype") else leaf, network)


if __name__ == "__main__":
    main()
