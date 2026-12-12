"""Time the megakernel solver on its table scenes: ``python -m benchmarks.newton_mk.speed_table``.

  python -m benchmarks.newton_mk.speed_table [scene ...] [--steps 20] [--repeats 5] [--model NAME] [--json FILE]

Run from the repository root on an idle CUDA device, with the libraries built
(``python -m diff_vbd.solver.newton_mk.build``). Scenes default to all ten (``scenes.SCENES``).

Each scene is rolled out with ``NewtonMkSolver`` at the settings the table used. Every step is run
``repeats + 1`` times from the same state; the first run is left out (it may compile) and the rest
give the step's median, minimum and maximum. Two times are reported:

- **step**: the whole ``NewtonMkSolver.step`` call, as a user of the solver pays it: the target and
  guess, the coarse rebuild on the steps that have one, the megakernel, and reading the result back;
- **kernel**: the megakernel call alone, which includes measuring the stop threshold.

The recorded figures (``scenes.Scene.recorded``) charged detection, the rebuild and the
kernel loop, but not the two residual evaluations behind the stop threshold (then done in JAX) or
the read-back.

The kernel is not repeatable to the last bit (its assembly adds contributions with floating-point
atomics, in whatever order the threads arrive), so the same step can take one Newton pass or a few
CG iterations more in one repeat than in another. The spread between a step's minimum and maximum,
and small differences in the iteration counts between runs of this table, are mostly that.

``--model`` swaps the scenes' material for another constitutive law (``MODELS``: textbook rubber
coefficients, the scenes' own ``mu`` and ``lam``), to time the kernels' general law path against
the stable Neo-Hookean one. The recorded figures are stable Neo-Hookean.

A step is left out of the averages when it starts at round-off: it took no Newton pass, or the
residual at its starting guess is at or below 1e-6 of the residual at the previous state.
"""

import argparse
import dataclasses
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.newton_mk import scenes
from diff_vbd.solver import constitutive
from diff_vbd.solver.newton_mk import NewtonMkOptions, NewtonMkSolver

#: Material models the table can be run with; ``None`` is the scenes' own stable Neo-Hookean.
MODELS = {
    "stable_neo_hookean": lambda: None,
    "mooney_rivlin": lambda: constitutive.mooney_rivlin(0.3, 0.1),
    "yeoh": lambda: constitutive.yeoh(1.0, -0.05, 0.01),
    "arruda_boyce": lambda: constitutive.arruda_boyce(8.0),
    "gent": lambda: constitutive.gent(30.0),
    "ogden": lambda: constitutive.ogden([1.3, 0.012, -0.02], [1.3, 5.0, -2.0]),
    "st_venant_kirchhoff": constitutive.st_venant_kirchhoff,
}


def _timed(function):
    start = time.perf_counter()
    out = function()
    jax.block_until_ready(out)
    return out, time.perf_counter() - start


def run_scene(name: str, steps: int, repeats: int, model: str = "stable_neo_hookean") -> dict:
    problem, state, options = scenes.build(name)
    law = MODELS[model]()
    if law is not None:
        law = jax.tree_util.tree_map(lambda leaf: jnp.asarray(leaf, state.position.dtype), law)
        problem = dataclasses.replace(problem, material=dataclasses.replace(problem.material, law=law))
    solver = NewtonMkSolver(NewtonMkOptions(on_not_converged="accept", **options))
    carry = solver.init_carry(problem, state)
    records = []
    for index in range(steps):
        runs = [_timed(lambda: solver.step(problem, state, carry)) for _ in range(repeats + 1)]
        result = runs[-1][0]
        report = result.carry.report
        setup = solver.prepare(problem, state, carry)
        call = lambda: carry.step_function(  # noqa: E731
            setup.problem, setup.space, setup.first, setup.target, state.position, setup.prescribed_position, 0.0,
            budget=solver.options.max_newton_passes, guess=setup.guess, law=carry.law, **setup.device).position
        kernel = [_timed(call)[1] for _ in range(repeats + 1)][1:]
        whole = [seconds for _, seconds in runs[1:]]
        counted = report.passes > 0 and report.guess_residual > 1.0e-6 * report.start_residual
        records.append(dict(
            step=index, counted=bool(counted), converged=report.converged, stalled=report.stalled,
            passes=report.passes, cg=report.cg_iterations, pairs=report.pairs_found, rebuilt=report.rebuilt,
            step_ms=[1e3 * s for s in whole], kernel_ms=[1e3 * s for s in kernel]))
        state, carry = result.state, result.carry
    used = [r for r in records if r["counted"]]
    mean = lambda values: float(np.mean(values)) if values else float("nan")  # noqa: E731
    return dict(
        scene=name, model=model, vertices=int(problem.mesh.rest_positions.shape[0]), steps=steps, counted=len(used),
        not_converged=sum(not r["converged"] for r in records), stalled=sum(r["stalled"] for r in records),
        step_ms=mean([statistics.median(r["step_ms"]) for r in used]),
        step_ms_low=mean([min(r["step_ms"]) for r in used]), step_ms_high=mean([max(r["step_ms"]) for r in used]),
        kernel_ms=mean([statistics.median(r["kernel_ms"]) for r in used]),
        kernel_ms_low=mean([min(r["kernel_ms"]) for r in used]),
        # Newton solves as the recorded table counts them: the updates and the final stop test.
        newton=mean([r["passes"] + 1 for r in used]), cg=mean([r["cg"] for r in used]),
        options=options, recorded=list(scenes.SCENES[name].recorded), records=records)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Speed table of the newton_mk solver.")
    parser.add_argument("scenes", nargs="*", metavar="scene", help=f"any of: {', '.join(scenes.SCENES)} (default: all)")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--model", default="stable_neo_hookean", choices=list(MODELS),
                        help="constitutive law of the scenes' material (default: stable_neo_hookean)")
    parser.add_argument("--json")
    arguments = parser.parse_args(argv)
    names = arguments.scenes or list(scenes.SCENES)
    unknown = [name for name in names if name not in scenes.SCENES]
    if unknown:
        parser.error(f"unknown scene(s) {', '.join(unknown)}; choose from {', '.join(scenes.SCENES)}")
    jax.config.update("jax_enable_x64", True)
    print(f"material model: {arguments.model}")
    print("| Scene | Vertices | Steps counted | step ms, median (min-max) | kernel ms, median (min) | Newton solves, CG per step "
          "| Recorded: ms; Newton solves, CG | Not converged, stalled |")
    print("|---|---|---|---|---|---|---|---|")
    rows = []
    for name in names:
        row = run_scene(name, arguments.steps, arguments.repeats, arguments.model)
        rows.append(row)
        recorded = row["recorded"]
        print(f"| {name} | {row['vertices']} | {row['counted']}/{row['steps']} | {row['step_ms']:.1f} "
              f"({row['step_ms_low']:.1f}-{row['step_ms_high']:.1f}) | {row['kernel_ms']:.1f} ({row['kernel_ms_low']:.1f}) "
              f"| {row['newton']:.1f}, {row['cg']:.0f} | {recorded[0]}; {recorded[1]}, {recorded[2]} "
              f"| {row['not_converged']}, {row['stalled']} |", flush=True)
    if arguments.json:
        with open(arguments.json, "w") as handle:
            json.dump(rows, handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
