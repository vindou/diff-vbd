"""Turn suite output into tables. Pure NumPy and JSON: light enough to run anywhere.

    python -m research.suite.collect research/results/<experiment> [more ...]
        [--out FILE] [--skip-steps N] [--profile DIR] [--per-scene]

Reads whatever of ``steps.jsonl``, ``iterations.jsonl``, ``profile.jsonl`` and
``meanflow.jsonl`` each directory holds and writes ``summary.md`` and ``summary.json``
next to the first. Sections appear only when their data does:

* residual ratio, energy gap and cost per method and budget, overall and by tier;
* the same per scene (``--per-scene``; the one-factor sweeps of T3 are read off this);
* failures, and for free rollouts the safe-range map over budget and time step (E3);
* iterations and cost to reach fixed residual ratios, and how they grow with mesh size
  on the T2 ladders (E5);
* the anatomy of energy-increasing iterations (E2), by budget, tier and iteration index;
* drift of NeDO's scale over long rollouts (E6);
* the cost profile (E7) and the mean-flow bound (O5).

**Residual.** The contact-aware one where the trace recorded it (``free_*``: the gradient
without contact reactions), otherwise the plain gradient RMS. Always relative to the
shared initial guess.

**Cost.** In gradient-evaluation equivalents (GE). The weights come from a cost profile
(``--profile DIR``, the output of ``cli profile``) when given; otherwise they are the
placeholders in ``GE_WEIGHTS`` and the tables say so.
"""

import argparse
import collections
import json
import pathlib
import re

import numpy as np

#: Cost of one evaluation in units of one gradient. Placeholders until E7 measures them.
GE_WEIGHTS = {"evals_gradient": 1.0, "evals_energy": 0.5, "evals_hvp": 2.0, "evals_network": 0.5, "evals_block": 3.0}
TOLERANCES = (1.0e-2, 1.0e-4, 1.0e-6)
#: A timestep is "solved by the guess" when the guess's residual is below this fraction of
#: the residual at the previous position.
TRIVIAL = 1.0e-6
_LADDER = re.compile(r"^(T2-[a-z]+)-[kn](\d+)$")


def _read(path):
    if not path.exists():
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _geomean(values):
    values = np.asarray([v for v in values if v is not None and v > 0.0], dtype=float)
    return float(np.exp(np.mean(np.log(values)))) if values.size else float("nan")


def _bootstrap(per_scene, rng, draws=2000):
    """A 95% interval for the geometric mean over scenes, resampling scenes."""
    logs = np.log(np.asarray(per_scene, dtype=float))
    if logs.size < 2:
        return float("nan"), float("nan")
    samples = rng.choice(logs, size=(draws, logs.size), replace=True).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(np.exp(low)), float(np.exp(high))


def _format(value, digits=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    return f"{value:.{digits}g}"


def load_weights(profile_directory):
    """GE weights from a cost profile, and a note on where they were measured."""
    rows = _read(pathlib.Path(profile_directory) / "profile.jsonl")
    if not rows:
        raise SystemExit(f"no profile.jsonl under {profile_directory}")
    row = max(rows, key=lambda r: r["vertices"])
    ge = row["ge"]
    networks = sorted((name for name in ge if name.startswith("network:")), key=lambda n: -int(n.split("width")[1]))
    weights = {
        "evals_gradient": 1.0,
        "evals_energy": ge["energy"],
        "evals_hvp": ge["hvp"],
        "evals_network": ge[networks[0]] if networks else GE_WEIGHTS["evals_network"],
        "evals_block": ge["block"],
    }
    return weights, f"measured on {row['scene']} ({row['vertices']} vertices)"


def _cost(row, weights):
    return sum(weight * (row.get(name) or 0.0) for name, weight in weights.items())


def summarise(directories, out=None, skip_steps=0, profile=None, per_scene=False):
    directories = [pathlib.Path(d) for d in directories]
    steps, iterations, profiles, meanflow = [], [], [], []
    for directory in directories:
        steps += _read(directory / "steps.jsonl")
        iterations += _read(directory / "iterations.jsonl")
        profiles += _read(directory / "profile.jsonl")
        meanflow += _read(directory / "meanflow.jsonl")
    if not (steps or profiles or meanflow):
        raise SystemExit(f"nothing to summarise under {', '.join(map(str, directories))}")
    rng = np.random.default_rng(0)
    lines, report = [], {}
    weights, weight_source = load_weights(profile) if profile else (dict(GE_WEIGHTS), "placeholders, not measured")

    lines.append("# Suite summary\n")
    lines.append("Sources: " + ", ".join(f"`{d}`" for d in directories) + "\n")

    invalid = sorted({f"{row['scene']}: {row['invalid']}" for row in steps if "invalid" in row})
    steps = [row for row in steps if "invalid" not in row and ("failure" in row or row["step"] >= skip_steps)]
    iterations = [row for row in iterations if row["step"] >= skip_steps]

    # ---- baselines ---------------------------------------------------------------------
    # Older traces lack the guess baseline and the contact-aware residual; fall back.
    first = {
        (row["scene"], row["step"]): (row["grad_rms_before"], row["energy_before"])
        for row in iterations
        if row["iteration"] == 0
    }
    for row in steps:
        if "failure" in row:
            continue
        if row.get("rms_guess") is None:
            fallback = first.get((row["scene"], row["step"])) or (row.get("rms_start"), row.get("energy_start"))
            row["rms_guess"], row["energy_guess"] = fallback
        if row.get("free_guess") is not None and row.get("free_final") is not None:
            row["_start"], row["_final"] = row["free_guess"], row["free_final"]
        else:
            row["_start"], row["_final"] = row.get("rms_guess"), row.get("rms_final")
    for row in iterations:
        row["_after"] = row.get("free_rms_after") if row.get("free_rms_after") is not None else row.get("grad_rms_after")

    # Cost per timestep: the method's own evaluations, or for a black-box solver what its
    # step row declares (VBD: one block pass per sweep).
    step_cost = collections.defaultdict(float)
    for row in iterations:
        step_cost[(row["scene"], row["method"], row["budget"], row.get("dt"), row["step"])] += _cost(row, weights)

    by_run = collections.defaultdict(list)  # (method, budget, tier, scene) -> ratios
    gaps = collections.defaultdict(list)
    costs = collections.defaultdict(list)
    failures = collections.defaultdict(list)
    seconds = collections.defaultdict(list)
    trivial = collections.defaultdict(list)  # (method, budget) -> final residual / residual at the previous position
    for row in steps:
        key = (row["method"], row["budget"], row["tier"], row["scene"])
        if "failure" in row:
            failures[key[:2]].append(f"{row['scene']} at step {row['step']}: {row['failure']}")
            continue
        # A step the initial guess already solves (free fall, mostly): the guess's residual
        # is rounding noise, a ratio to it means nothing, and what matters is whether the
        # solver left the solution alone. Those steps get their own table.
        if row.get("_start") is not None and row.get("rms_start") and row["_start"] < TRIVIAL * row["rms_start"]:
            if row.get("_final") is not None:
                trivial[key[:2]].append(row["_final"] / row["rms_start"])
            continue
        if row.get("_start") and row.get("_final") is not None:
            by_run[key].append(row["_final"] / row["_start"])
        reference, begun, ended = row.get("energy_reference"), row.get("energy_guess"), row.get("energy_final")
        if None not in (reference, begun, ended) and begun > reference:
            # Floored: a solver can land a hair below a reference that stopped at its tolerance.
            gaps[key].append(max((ended - reference) / (begun - reference), 1.0e-16))
        run = (row["scene"], row["method"], row["budget"], row.get("dt"), row["step"])
        costs[key].append(step_cost[run] if run in step_cost else _cost(row, weights))
        if row.get("seconds") is not None and row["step"] >= 2:  # the first steps carry compilation
            seconds[key[:2]].append(row["seconds"])

    def ratio_table(title, tier=None):
        lines.append(f"\n### {title}\n")
        lines.append(
            "| Method | Budget | Scenes | Residual ratio (geomean) | 95% interval | Worst scene | "
            "Energy gap left (geomean) | GE per step | Failures | ms/step |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|")
        table = []
        for method, budget in sorted({key[:2] for key in by_run if tier is None or key[2] == tier}):
            chosen = [key for key in by_run if key[:2] == (method, budget) and (tier is None or key[2] == tier)]
            scene_ratios = [v for v in (_geomean(by_run[key]) for key in chosen) if np.isfinite(v)]
            low, high = _bootstrap(scene_ratios, rng)
            gap = _geomean([_geomean(gaps[key]) for key in chosen if key in gaps])
            spent = [np.mean(costs[key]) for key in chosen if costs.get(key)]
            cost = float(np.mean(spent)) if spent else None
            failed = len(failures.get((method, budget), [])) if tier is None else None
            ms = 1000.0 * float(np.median(seconds[(method, budget)])) if seconds.get((method, budget)) else None
            entry = dict(
                method=method, budget=budget, scenes=len(scene_ratios), ratio=_geomean(scene_ratios), low=low, high=high,
                worst=max(scene_ratios) if scene_ratios else float("nan"), energy_gap=gap, ge_per_step=cost,
                failures=failed, ms_per_step=ms,
            )
            table.append(entry)
            lines.append(
                f"| {method} | {budget} | {entry['scenes']} | {_format(entry['ratio'])} | "
                f"{_format(low)} to {_format(high)} | {_format(entry['worst'])} | {_format(gap)} | {_format(cost)} | "
                f"{'-' if failed is None else failed} | {_format(ms)} |"
            )
        return table

    if steps:
        lines.append("Residual ratio is the residual after a timestep's solve over the residual at the shared initial guess.")
        lines.append(
            "Energy gap left is (G after the solve - reference minimum) / (G at the shared initial guess - reference "
            "minimum); it exists only for the forced protocol."
        )
        lines.append(
            f"GE is cost in gradient-evaluation equivalents; weights are {weight_source}: "
            + ", ".join(f"{name[len('evals_'):]} {_format(value)}" for name, value in weights.items())
            + "."
        )
        lines.append("Timings include measurement overhead unless the trace ran at level 0.")
        if skip_steps:
            lines.append(f"The first {skip_steps} timesteps of every rollout are excluded as warm-up.")
        if invalid:
            lines.append("\nScenes excluded as invalid: " + "; ".join(invalid) + ".")
        report["invalid"] = invalid
        report["weights"] = weights
        report["overall"] = ratio_table("All scenes")
        report["tiers"] = {}
        tiers = sorted({key[2] for key in by_run})
        if len(tiers) > 1:
            for tier in tiers:
                report["tiers"][tier] = ratio_table(f"Tier {tier}", tier)

    if per_scene and by_run:
        methods = sorted({key[0] for key in by_run})
        report["per_scene"] = {}
        for budget in sorted({key[1] for key in by_run}):
            lines.append(f"\n### Residual ratio per scene, budget {budget}\n")
            lines.append("| Scene | " + " | ".join(methods) + " |")
            lines.append("|---|" + "---:|" * len(methods))
            for tier, scene in sorted({key[2:] for key in by_run if key[1] == budget}):
                values = [_geomean(by_run.get((method, budget, tier, scene), [])) for method in methods]
                report["per_scene"][f"{scene}|{budget}"] = dict(zip(methods, values))
                lines.append(f"| {scene} | " + " | ".join(_format(v) for v in values) + " |")

    if trivial:
        lines.append("\n### Timesteps the initial guess already solves\n")
        lines.append(
            "Left out of every other table. The guess's residual is under 1e-6 of the residual at the previous "
            "position, so the solve has nothing to do. 'Residual put back' is the solver's final residual over the "
            "residual at the previous position: 1 means the solve undid the whole prediction, 1e-6 or less means it "
            "left the solution alone.\n"
        )
        lines.append("| Method | Budget | Timesteps | Residual put back (geomean) | Worst |")
        lines.append("|---|---:|---:|---:|---:|")
        report["trivial"] = []
        for (method, budget), values in sorted(trivial.items()):
            entry = dict(method=method, budget=budget, steps=len(values), put_back=_geomean(values), worst=max(values))
            report["trivial"].append(entry)
            lines.append(f"| {method} | {budget} | {len(values)} | {_format(entry['put_back'])} | {_format(entry['worst'])} |")

    if failures:
        lines.append("\n### Failures\n")
        for (method, budget), messages in sorted(failures.items()):
            for message in messages:
                lines.append(f"- {method}, budget {budget}: {message}")
    report["failures"] = {f"{m}|{b}": v for (m, b), v in failures.items()}

    # ---- safe-range map (free rollouts) ---------------------------------------------------
    free = [row for row in steps if row.get("protocol") == "free"]
    if free:
        verdict = {}  # (method, budget, steps per second, scene) -> worst thing that happened
        for row in free:
            key = (row["method"], row["budget"], round(1.0 / row["dt"]) if row.get("dt") else None, row["scene"])
            if "failure" in row:
                verdict[key] = "failed"
                continue
            verdict.setdefault(key, "safe")
            begun, ended = row.get("energy_guess"), row.get("energy_final")
            if verdict[key] == "safe" and None not in (begun, ended) and ended > begun + 1e-9 * abs(begun):
                verdict[key] = "raised"
        lines.append("\n### Safe range of free rollouts\n")
        lines.append(
            "A rollout is unsafe if it failed (non-finite or refused state) or if any timestep ended with more energy "
            "than its initial guess. Cells are unsafe scenes / scenes, with failures in brackets.\n"
        )
        rates = sorted({key[2] for key in verdict}, key=lambda r: r or 0)
        lines.append("| Method | Budget | " + " | ".join(f"1/{rate} s" if rate else "default" for rate in rates) + " |")
        lines.append("|---|---:|" + "---:|" * len(rates))
        report["safe_range"] = []
        for method, budget in sorted({key[:2] for key in verdict}):
            cells = []
            for rate in rates:
                outcomes = [v for key, v in verdict.items() if key[:3] == (method, budget, rate)]
                unsafe, failed = sum(v != "safe" for v in outcomes), sum(v == "failed" for v in outcomes)
                report["safe_range"].append(
                    dict(method=method, budget=budget, rate=rate, scenes=len(outcomes), unsafe=unsafe, failed=failed)
                )
                cells.append(f"{unsafe}/{len(outcomes)} ({failed})" if outcomes else "-")
            lines.append(f"| {method} | {budget} | " + " | ".join(cells) + " |")

    # ---- per-iteration analyses -----------------------------------------------------------
    if iterations:
        start = {
            (row["scene"], row["method"], row["budget"], row.get("dt"), row["step"]): row["_start"]
            for row in steps
            if "failure" not in row
        }
        runs = collections.defaultdict(list)
        for row in iterations:
            runs[(row["scene"], row["method"], row["budget"], row.get("dt"), row["step"])].append(row)
        largest = {}
        for _scene, method, budget, _dt, _step in runs:
            largest[method] = max(largest.get(method, 0), budget)

        reach = collections.defaultdict(lambda: collections.defaultdict(list))
        ladder = collections.defaultdict(list)  # (method, family, tolerance) -> (vertices, hit or None)
        anatomy = collections.defaultdict(collections.Counter)
        for (scene, method, budget, dt, step), rows in runs.items():
            rows.sort(key=lambda r: r["iteration"])
            tier = rows[0]["tier"]
            for row in rows:
                before, after = row.get("energy_before"), row.get("energy_after")
                if before is None or after is None:
                    continue
                index = row["iteration"]
                bucket = "01-05" if index < 5 else "06-10" if index < 10 else "11-20" if index < 20 else "21+"
                kind = None
                if after > before:
                    proposed, applied = row.get("g_dot_proposed"), row.get("g_dot_applied")
                    if proposed is not None and proposed >= 0.0:
                        kind = "direction"
                    elif applied is not None and applied >= 0.0:
                        kind = "truncation"
                    else:
                        kind = "length"
                best = row.get("best_alpha")
                for group in ((method, "budget", budget), (method, "tier", tier), (method, "iteration", bucket)):
                    counter = anatomy[group]
                    counter["iterations"] += 1
                    if kind:
                        counter["increase"] += 1
                        counter[kind] += 1
                    if best is not None:
                        counter["scanned"] += 1
                        counter["overshoot"] += best <= 0.5
                        counter["undershoot"] += best >= 2.0
            rms0 = start.get((scene, method, budget, dt, step))
            if budget != largest[method] or not rms0:
                continue
            cost = 0.0
            hit = {tolerance: None for tolerance in TOLERANCES}
            for index, row in enumerate(rows):
                cost += _cost(row, weights)
                after = row.get("_after")
                if after is None:
                    continue
                for tolerance in TOLERANCES:
                    if hit[tolerance] is None and after <= tolerance * rms0:
                        hit[tolerance] = (index + 1, cost)
            match = _LADDER.match(scene)
            for tolerance in TOLERANCES:
                reach[method][tolerance].append(hit[tolerance])
                if match:
                    ladder[(method, match.group(1), tolerance)].append((rows[0]["vertices"], hit[tolerance]))

        measured = any(row["_after"] is not None for row in iterations)  # level 0 traces record no residuals
        if measured:
            lines.append("\n### Iterations and cost to a residual ratio\n")
            lines.append("From each method's largest budget. 'Reached' is the share of timesteps that got there within it.")
            lines.append("Medians are over the timesteps that reached the tolerance.\n")
            lines.append("| Method | Budget | Tolerance | Reached | Median iterations | Median GE |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            report["to_tolerance"] = []
            for method in sorted(reach):
                for tolerance in TOLERANCES:
                    hits = reach[method][tolerance]
                    got = [h for h in hits if h is not None]
                    entry = dict(
                        method=method, budget=largest[method], tolerance=tolerance, reached=len(got) / max(len(hits), 1),
                        iterations=float(np.median([h[0] for h in got])) if got else float("nan"),
                        ge=float(np.median([h[1] for h in got])) if got else float("nan"),
                    )
                    report["to_tolerance"].append(entry)
                    lines.append(
                        f"| {method} | {entry['budget']} | {tolerance:g} | {entry['reached']:.0%} | "
                        f"{_format(entry['iterations'])} | {_format(entry['ge'])} |"
                    )


        if ladder:
            lines.append("\n### Growth with mesh size (T2 ladders)\n")
            lines.append(
                "Median iterations to the tolerance at each mesh size, and the fitted exponent p in "
                "iterations ~ vertices^p. A mesh-independent method has p = 0; CG on elasticity has p near 1/3. "
                "A size where under half the timesteps reached the tolerance shows as '>budget' and is left out of the fit.\n"
            )
            lines.append("| Method | Family | Tolerance | Iterations by vertex count | Exponent |")
            lines.append("|---|---|---:|---|---:|")
            report["scaling"] = []
            for (method, family, tolerance), samples in sorted(ladder.items()):
                if tolerance == TOLERANCES[-1]:
                    continue
                sizes = collections.defaultdict(list)
                for vertices, hit in samples:
                    sizes[vertices].append(hit)
                points, cells = [], []
                for vertices in sorted(sizes):
                    got = [h[0] for h in sizes[vertices] if h is not None]
                    if got and len(got) * 2 >= len(sizes[vertices]):
                        median = float(np.median(got))
                        points.append((vertices, median))
                        cells.append(f"{vertices}: {median:g}")
                    else:
                        cells.append(f"{vertices}: >budget")
                exponent = float("nan")
                if len(points) >= 3:
                    exponent = float(np.polyfit(np.log([p[0] for p in points]), np.log([p[1] for p in points]), 1)[0])
                report["scaling"].append(
                    dict(method=method, family=family, tolerance=tolerance, points=points, exponent=exponent)
                )
                lines.append(f"| {method} | {family} | {tolerance:g} | {'; '.join(cells)} | {_format(exponent, 2)} |")

        if anatomy:
            report["anatomy"] = []
            lines.append("\n### Energy-increasing iterations\n")
            lines.append(
                "Direction: the proposed update does not descend. Truncation: the proposal descends, the applied update "
                "does not. Length: both descend and the energy still rose. Overshoot and undershoot (level 2 traces "
                "only): the energy-minimising multiple of the applied update was at most a half, or at least two.\n"
            )
            for grouping, column in (("budget", "Budget"), ("tier", "Tier"), ("iteration", "Iteration index")):
                groups = sorted((key for key in anatomy if key[1] == grouping), key=lambda k: (k[0], str(k[2]).zfill(6)))
                if not groups:
                    continue
                lines.append(f"\nBy {column.lower()}:\n")
                lines.append(
                    f"| Method | {column} | Iterations | Increasing | Direction | Truncation | Length | Overshoot | Undershoot |"
                )
                lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
                for key in groups:
                    counter = anatomy[key]
                    total, scanned = max(counter["iterations"], 1), counter["scanned"]
                    report["anatomy"].append(dict(method=key[0], grouping=grouping, group=key[2], **counter))
                    over = f"{counter['overshoot'] / scanned:.1%}" if scanned else "-"
                    under = f"{counter['undershoot'] / scanned:.1%}" if scanned else "-"
                    lines.append(
                        f"| {key[0]} | {key[2]} | {counter['iterations']} | {counter['increase'] / total:.1%} | "
                        f"{counter['direction'] / total:.1%} | {counter['truncation'] / total:.1%} | "
                        f"{counter['length'] / total:.1%} | {over} | {under} |"
                    )

        # Drift of the learned scale over long rollouts (diag0 and diag1 are its min and max).
        drift = collections.defaultdict(dict)
        for (scene, method, budget, _dt, step), rows in runs.items():
            if method.startswith("nedo:") and rows[-1].get("diag0") is not None:
                drift[(method, budget, scene)][step] = rows[-1]["diag0"]
        long_runs = {key: value for key, value in drift.items() if len(value) >= 100}
        if long_runs:
            ratio_by_step = collections.defaultdict(dict)
            for row in steps:
                if "failure" not in row and row.get("_start"):
                    ratio_by_step[(row["method"], row["budget"], row["scene"])][row["step"]] = row["_final"] / row["_start"]
            lines.append("\n### Drift over long rollouts\n")
            lines.append("NeDO's smallest scale across bodies at the end of a timestep, and the residual ratio, early and late.\n")
            lines.append("| Method | Budget | Scene | Steps | Scale, first 20 | Scale, last 20 | Ratio, first 20 | Ratio, last 20 |")
            lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
            report["drift"] = []
            for (method, budget, scene), by_step in sorted(long_runs.items()):
                order = sorted(by_step)
                ratios = ratio_by_step.get((method, budget, scene), {})
                early, late = order[:20], order[-20:]
                entry = dict(
                    method=method, budget=budget, scene=scene, steps=len(order),
                    scale_early=_geomean([by_step[s] for s in early]), scale_late=_geomean([by_step[s] for s in late]),
                    ratio_early=_geomean([ratios.get(s) for s in early]), ratio_late=_geomean([ratios.get(s) for s in late]),
                )
                report["drift"].append(entry)
                lines.append(
                    f"| {method} | {budget} | {scene} | {len(order)} | {_format(entry['scale_early'])} | "
                    f"{_format(entry['scale_late'])} | {_format(entry['ratio_early'])} | {_format(entry['ratio_late'])} |"
                )

    # ---- cost profile ---------------------------------------------------------------------
    if profiles:
        lines.append("\n### Cost profile\n")
        lines.append("Median time per call on the GPU in this JAX testbed, and the same as a multiple of one gradient.\n")
        names = list(profiles[0]["seconds"])
        lines.append("| Scene | Vertices | " + " | ".join(names) + " |")
        lines.append("|---|---:|" + "---:|" * len(names))
        for row in profiles:
            cells = [
                f"{1000.0 * row['seconds'][n]:.3g} ms ({row['ge'][n]:.2g}×)" if n in row["seconds"] else "-" for n in names
            ]
            lines.append(f"| {row['scene']} | {row['vertices']} | " + " | ".join(cells) + " |")
        report["profile"] = profiles

    # ---- mean-flow bound ------------------------------------------------------------------
    if meanflow:
        lines.append("\n### Mean-flow bound\n")
        lines.append(
            "Horizon is the stride in units of preconditioned gradient-flow time (a Jacobi step is a stride of 1). "
            "Ring k is the neighbourhood a local map may read. Each cell is the relative error of the best such map "
            "against the true average velocity, then the share of the timestep's energy gap that one stride with the "
            "fitted velocity closes. 'Exact flow' is the share the true flow closes. Medians over recorded states.\n"
        )
        rings = sorted({row["ring"] for row in meanflow})
        lines.append("| Horizon | Exact flow | " + " | ".join(f"ring {ring}" for ring in rings) + " |")
        lines.append("|---:|---:|" + "---|" * len(rings))
        report["meanflow"] = []
        for horizon in sorted({row["horizon"] for row in meanflow}):
            chosen = [row for row in meanflow if row["horizon"] == horizon]
            cells = []
            for ring in rings:
                subset = [row for row in chosen if row["ring"] == ring]
                error = float(np.median([row["fit_error"] for row in subset]))
                removed = float(np.median([row["energy_removed_fit"] for row in subset]))
                report["meanflow"].append(
                    dict(horizon=horizon, ring=ring, fit_error=error, energy_removed=removed, states=len(subset))
                )
                cells.append(f"{error:.2g}, {removed:.2g}")
            exact = float(np.median([row["energy_removed_flow"] for row in chosen]))
            lines.append(f"| {horizon:g} | {exact:.2g} | " + " | ".join(cells) + " |")

    out = pathlib.Path(out) if out else directories[0] / "summary.md"
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarise suite output.")
    parser.add_argument("directories", nargs="+")
    parser.add_argument("--out", default=None)
    parser.add_argument("--skip-steps", type=int, default=0, help="Leave out each rollout's first N timesteps.")
    parser.add_argument("--profile", default=None, help="Directory of a cost profile; its ratios become the GE weights.")
    parser.add_argument("--per-scene", action="store_true", help="Add a scene-by-method table per budget.")
    arguments = parser.parse_args(argv)
    print(summarise(arguments.directories, arguments.out, arguments.skip_steps, arguments.profile, arguments.per_scene))


if __name__ == "__main__":
    main()
