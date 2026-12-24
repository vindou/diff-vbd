"""Run an experiment from a configuration file: ``python -m benchmarks.siggraph2027.run CONFIG --out DIR``.

    python -m benchmarks.siggraph2027.run benchmarks/siggraph2027/configs/smoke.yaml --out ~/results [--scenes stack3]

A configuration names a protocol, scenes and one solver with its options; nothing about the solver
is set anywhere else. One result package is written per scene, ``DIR/<run id>/``:

    manifest.json            code revision, scene hash, hardware, toolchain, build flags, precision, seed
    resolved_config.yaml     the configuration as run, with the solver options resolved
    scene.json               the canonical scene's summary (the arrays are reproducible from its provenance)
    timestep_metrics.jsonl   one record per step and repetition (records.TIMESTEP_FIELDS)
    trajectory.npz           positions of the warm-up rollout, when ``save_trajectory``
    work/                    an external baseline's exported scene and logs
    summary.json             termination status, per-repetition and aggregate figures

Packages are written once and not edited; tables come from ``analysis/``. JSON lines are used
instead of ``final.md``'s Parquet to avoid a dependency; the field set is the same.

Configuration keys: ``name``; ``protocol`` (``free_rollout``); ``scenes`` (ids of ``scene.BUILDERS``);
``solver.id`` (``newton_mk``, ``stiffgipc``), ``solver.variant`` (a label), ``solver.scene_options`` (``tuned`` for
the December table's per-scene options, ``none``), ``solver.options`` (``NewtonMkOptions`` fields);
``steps``; ``repetitions`` (timed; 5 for headline tables, 3 for sweeps); ``diagnostics``;
``save_trajectory``; ``seed``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import yaml

from benchmarks.siggraph2027 import manifest, records, scene as scene_module

PROTOCOLS = ("free_rollout",)


def _adapter(solver_id: str):
    if solver_id == "newton_mk":
        from benchmarks.siggraph2027.adapters import newton_mk
        return newton_mk
    if solver_id == "stiffgipc":
        from benchmarks.siggraph2027.adapters import stiffgipc
        return stiffgipc
    raise SystemExit(f"no adapter for solver {solver_id!r}")


def summarise(rows: list[dict], facts: dict) -> dict:
    """Aggregate figures of one package. Every step is included; nothing is left out silently."""
    timed = [row for row in rows if row["repetition"] >= 0]
    by_repetition = {}
    for row in timed:
        by_repetition.setdefault(row["repetition"], []).append(row)
    per_repetition = []
    for repetition, steps in sorted(by_repetition.items()):
        steps = [row for row in steps if row["wall_time_ms"] is not None]  # a failure marker row has no time of its own
        if not steps:
            continue
        times = [row["wall_time_ms"] for row in steps]
        active = [row["wall_time_ms"] for row in steps if row["status"] != "inactive"]
        per_repetition.append(dict(
            repetition=repetition, steps=len(steps), total_ms=float(np.sum(times)), mean_step_ms=float(np.mean(times)),
            mean_active_step_ms=float(np.mean(active)) if active else None,
            p95_step_ms=float(np.percentile(times, 95)), max_step_ms=float(np.max(times)),
            newton_per_step=float(np.mean([row["newton_iterations"] or 0 for row in steps])),
            pcg_per_step=float(np.mean([row["pcg_iterations"] or 0 for row in steps])),
            statuses={status: sum(row["status"] == status for row in steps) for status in records.STATUSES
                      if any(row["status"] == status for row in steps)}))
    means = [item["mean_step_ms"] for item in per_repetition]
    failed = sum(row["status"] not in records.SUCCESS + records.UNKNOWN for row in timed)
    unknown = sum(row["status"] in records.UNKNOWN for row in timed)
    warmup = [row for row in rows if row["repetition"] < 0]
    jacobians = [row["minimum_jacobian"] for row in warmup if row["minimum_jacobian"] is not None]
    counts = lambda steps: [(row["step"], row["newton_iterations"]) for row in steps]  # noqa: E731
    return dict(
        setup_time_ms=warmup[0]["setup_time_ms"] if warmup else None,
        warmup_first_step_ms=warmup[0]["wall_time_ms"] if warmup else None,
        #: The kernel's assembly order is not fixed, so a repetition may differ from the warm-up by a pass.
        repetitions_with_warmup_newton_counts=sum(counts(steps) == counts(warmup) for steps in by_repetition.values()),
        termination="completed" if all(item["ended"] == "completed" for item in facts["repetitions"]) else "failed",
        repetitions=per_repetition, repetition_ends=facts["repetitions"],
        mean_step_ms=dict(median=statistics.median(means), minimum=min(means), maximum=max(means)) if means else None,
        timed_steps=len(timed), unsuccessful_steps=failed, failure_rate=failed / len(timed) if timed else None,
        steps_with_unreported_status=unknown,
        warmup=dict(steps=len(warmup), minimum_jacobian=min(jacobians) if jacobians else None,
                    inverted_tets_worst=max((row["inverted_tet_count"] or 0 for row in warmup), default=None),
                    statuses={status: sum(row["status"] == status for row in warmup) for status in records.STATUSES
                              if any(row["status"] == status for row in warmup)}))


def run_scene(config: dict, scene_id: str, out: Path) -> Path:
    import jax

    jax.config.update("jax_enable_x64", True)
    solver_id = config["solver"]["id"]
    adapter = _adapter(solver_id)
    variant = config["solver"].get("variant", "default")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{config['name']}-{scene_id}-{solver_id}-{variant}-{stamp}"
    package = out / run_id
    package.mkdir(parents=True, exist_ok=False)
    scene = scene_module.build(scene_id)
    baseline = adapter.baseline_info(config) if hasattr(adapter, "baseline_info") else None
    info = manifest.collect(precision="float64", seed=int(config.get("seed", 0)), baseline=baseline)
    info.update(run_id=run_id, protocol=config["protocol"], scene=scene.summary())
    (package / "manifest.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    (package / "scene.json").write_text(json.dumps(scene.summary(), indent=1, default=str) + "\n")

    rows, trajectory = [], [] if config.get("save_trajectory") else None
    with open(package / "timestep_metrics.jsonl", "w") as handle:
        def emit(record):
            rows.append(record)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
        facts = adapter.free_rollout(scene, config, run_id, emit, trajectory, workdir=package / "work")
    if trajectory:
        np.savez_compressed(package / "trajectory.npz", positions=np.stack(trajectory), dt=scene.dt)
    resolved = dict(config, scenes=[scene_id])
    resolved["solver"] = dict(config["solver"], resolved_options=facts["resolved_options"])
    (package / "resolved_config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=True))
    resolved["declared_differences"] = facts.get("declared_differences", [])
    (package / "resolved_config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=True))
    summary = dict(run_id=run_id, scene_id=scene_id, solver_id=solver_id, variant=variant,
                   declared_differences=facts.get("declared_differences", []), **summarise(rows, facts))
    (package / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    median = summary["mean_step_ms"]
    print(f"RUN {run_id} termination {summary['termination']} mean_step_ms "
          f"{'%.3f (%.3f-%.3f)' % (median['median'], median['minimum'], median['maximum']) if median else 'n/a'} "
          f"unsuccessful {summary['unsuccessful_steps']}/{summary['timed_steps']}", flush=True)
    return package


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--scenes", nargs="*", help="run only these scenes of the configuration")
    arguments = parser.parse_args(argv)
    config = yaml.safe_load(Path(arguments.config).read_text())
    if config.get("protocol") not in PROTOCOLS:
        parser.error(f"protocol must be one of {PROTOCOLS}, got {config.get('protocol')!r}")
    scenes = arguments.scenes or config["scenes"]
    unknown = [name for name in scenes if name not in config["scenes"]]
    if unknown:
        parser.error(f"not in the configuration: {unknown}")
    out = Path(arguments.out).expanduser()
    for scene_id in scenes:
        run_scene(config, scene_id, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
