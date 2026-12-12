"""Measure a trained NeDO network against VBD on held-out scenes.

    python -m diff_vbd.solver.nedo.evaluate --checkpoint latest.eqx --out report.json

Both solvers minimise the same incremental potential, so they are compared on the thing
they share: how much of the gradient of G a timestep's iteration budget removes. For
every scene and every budget each solver rolls its own trajectory, and after each step
the report records

    residual ratio = RMS(grad G at the solver's result) / RMS(grad G at the step start)

both evaluated on the free degrees of freedom, with that step's inertial target. This is
the paper's "ratio of final to initial gradient norm", measured the same way for both
solvers and *after* the last update rather than before it.

Scenes come from the training generator with a different seed: the same kinds of problem,
but meshes, materials and initial conditions the network has not seen. That makes this a
test of interpolation, not of the paper's out-of-distribution claims.

What the numbers do not show: the two solvers leave the first step in different states,
so from the second step on they are solving different problems; and wall-clock time
includes host-side collision detection, which the two solvers schedule differently.
"""

import argparse
import dataclasses
import json
import pathlib
import time


def _parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a NeDO checkpoint against VBD.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None, help="Write the full report here as JSON.")
    parser.add_argument("--seed", type=int, default=90210)
    parser.add_argument("--scenes-per-kind", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--iterations", type=int, nargs="+", default=[5, 10, 20, 30])
    parser.add_argument("--precision", choices=("float32", "float64"), default="float64")
    parser.add_argument("--skip-vbd", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    arguments = _parse_arguments(argv)

    import jax

    jax.config.update("jax_enable_x64", arguments.precision == "float64")

    import jax.numpy as jnp
    import numpy as np

    from diff_vbd.solver.nedo import NedoSolver, scenes
    from diff_vbd.solver.nedo.checkpoint import load_network, read_header
    from diff_vbd.solver.nedo.solver import _objective_gradient
    from diff_vbd.solver.stepping import predict_inertial_target
    from diff_vbd.solver.vbd import VbdSolver

    dtype = jnp.float64 if arguments.precision == "float64" else jnp.float32
    network = load_network(arguments.checkpoint)
    network = jax.tree_util.tree_map(
        lambda leaf: leaf.astype(dtype) if hasattr(leaf, "astype") else leaf, network
    )
    header = read_header(arguments.checkpoint)

    rng = np.random.default_rng(arguments.seed)
    templates = scenes.build_templates(
        rng, dtype, arguments.scenes_per_kind, max_per_vertex=256
    )
    instances = [(template, *scenes.randomize(template, rng)) for template in templates]

    @jax.jit
    def residual(problem, position, target, step_start):
        gradient = _objective_gradient(problem, position, target, step_start)
        gradient = jnp.where(
            problem.boundary_conditions.dirichlet_component_mask, 0.0, gradient
        )
        return jnp.sqrt(jnp.mean(gradient * gradient))

    def rollout(solver, problem, state):
        """Return per-step residual ratios and step times, or the reason it stopped."""
        carry = solver.init_carry(problem, state)
        ratios, seconds = [], []
        for _ in range(arguments.steps):
            target = predict_inertial_target(problem, state)
            start = time.perf_counter()
            try:
                detected, next_state, carry, _ = solver.step(problem, state, carry)
                next_state.position.block_until_ready()
            except (ValueError, FloatingPointError) as error:
                return ratios, seconds, f"{type(error).__name__}: {str(error)[:120]}"
            seconds.append(time.perf_counter() - start)
            before = float(residual(detected, state.position, target, state.position))
            after = float(residual(detected, next_state.position, target, state.position))
            if before > 0.0:
                ratios.append(after / before)
            state = next_state
        return ratios, seconds, None

    solvers = {"nedo": lambda: NedoSolver(network)}
    if not arguments.skip_vbd:
        solvers["vbd"] = VbdSolver

    rows = []
    for template, problem, state in instances:
        for budget in arguments.iterations:
            scheduled = dataclasses.replace(
                problem,
                solver=dataclasses.replace(
                    problem.solver,
                    iteration_schedule=jnp.arange(budget, dtype=jnp.int32),
                ),
            )
            for name, make in solvers.items():
                ratios, seconds, failure = rollout(make(), scheduled, state)
                # The first two steps carry compilation; the rest are the solver.
                steady = seconds[2:] or seconds
                row = {
                    "scene": template.name,
                    "vertices": int(problem.mesh.rest_positions.shape[0]),
                    "iterations": budget,
                    "solver": name,
                    "steps_completed": len(seconds),
                    "failure": failure,
                    "ratio_median": float(np.median(ratios)) if ratios else None,
                    "ratio_geomean": (
                        float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-300)))))
                        if ratios
                        else None
                    ),
                    "ratio_max": float(np.max(ratios)) if ratios else None,
                    "ms_per_step": 1000.0 * float(np.median(steady)) if steady else None,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)

    # ---- summary: geometric mean over scenes, per solver and budget -------------------
    summary = []
    for budget in arguments.iterations:
        for name in solvers:
            selected = [
                row
                for row in rows
                if row["solver"] == name and row["iterations"] == budget
            ]
            finished = [row for row in selected if row["ratio_geomean"] is not None]
            summary.append(
                {
                    "iterations": budget,
                    "solver": name,
                    "scenes": len(selected),
                    "failed": sum(row["failure"] is not None for row in selected),
                    "ratio_geomean": (
                        float(np.exp(np.mean([np.log(row["ratio_geomean"]) for row in finished])))
                        if finished
                        else None
                    ),
                    "ms_per_step_median": (
                        float(np.median([row["ms_per_step"] for row in finished]))
                        if finished
                        else None
                    ),
                }
            )
    print("\niterations  solver  scenes  failed  residual-ratio(geomean)  ms/step(median)")
    for entry in summary:
        ratio = entry["ratio_geomean"]
        speed = entry["ms_per_step_median"]
        print(
            f"{entry['iterations']:>10}  {entry['solver']:<6}  {entry['scenes']:>6}  "
            f"{entry['failed']:>6}  "
            f"{'-' if ratio is None else format(ratio, '.4g'):>23}  "
            f"{'-' if speed is None else format(speed, '.1f'):>15}"
        )

    if arguments.out:
        pathlib.Path(arguments.out).write_text(
            json.dumps(
                {
                    "checkpoint": str(arguments.checkpoint),
                    "checkpoint_header": header,
                    "arguments": vars(arguments),
                    "summary": summary,
                    "rows": rows,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
