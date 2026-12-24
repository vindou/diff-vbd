"""Tables from the update rows of ``newton_sweep`` runs: ``python -m benchmarks.siggraph2027.audit.property_table DIR...``.

One line per scene of each run folder, read from ``*.updates.jsonl`` (so a run that was stopped
early is tabulated with the steps it finished). Three blocks, one per property: feasibility,
energy descent, convergence; and the pass counts with the two causes of truncation.
"""

import json
import sys
from pathlib import Path

import numpy as np

#: An update counts as raising the energy when the rise exceeds this fraction of the energy before
#: it and of the largest energy of the run. The energies are evaluated by the JAX reference, not by
#: the kernel whose line search accepted the update; the two differ in the last digits, and updates
#: of a converged step (moves of 1e-12 m) or of a step that starts at an energy of 1e-13 would
#: otherwise be counted on rounding alone.
TOLERANCE = 1.0e-9


def cause(row) -> str:
    contact = row.get("kernel_contact_truncated_fraction", 0.0) > 0.0
    radius = row.get("kernel_radius_truncated_fraction", 0.0) > 0.0
    return {(False, False): "none", (True, False): "contact", (False, True): "radius", (True, True): "both"}[(contact, radius)]


def summarise(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ends = [row for row in rows if row.get("update") is None]
    updates = [row for row in rows if row.get("mode") == "pair"]
    measured = [row for row in updates if "energy_before" in row]
    rise = lambda row: (row["energy_after"] - row["energy_before"]) / max(abs(row["energy_before"]), 1e-300)
    scale = max((abs(row["energy_before"]) for row in measured), default=0.0)
    rose = [row for row in measured if rise(row) > TOLERANCE and row["energy_after"] - row["energy_before"] > TOLERANCE * scale]
    by_cause = {name: [sum(cause(row) == name for row in measured), sum(cause(row) == name for row in rose)]
                for name in ("none", "contact", "radius", "both")}
    converged = [row for row in ends if row["converged"] and row["passes"] > 0 and row.get("threshold", 0.0) > 0.0
                 and "reference_free_residual" in row]
    ratios = [row["reference_free_residual"] / row["threshold"] for row in converged]
    agreement = [abs(row["reference_free_residual"] - row["residual"]) / max(row["residual"], 1e-300) for row in converged]
    # Steps over which the energy at the last audited update's end is above the energy at the first one's start.
    return dict(
        scene=path.name.split(".")[0], steps=len(ends), passes=sum(row["passes"] for row in ends),
        passes_max=max((row["passes"] for row in ends), default=0),
        not_converged=sum(not row["converged"] for row in ends),
        inverted_steps=sum(row["static_inverted"] > 0 for row in ends),
        radius_dhat_max=max((row.get("query_radius", 0.0) for row in ends), default=0.0),
        contact_limited_passes=sum(row.get("contact_limited_passes", 0) for row in ends),
        radius_limited_passes=sum(row.get("radius_limited_passes", 0) for row in ends),
        advances=sum(row.get("advances", 0) for row in ends),
        pairs_max=max((row.get("kernel_found", 0) for row in updates), default=0),
        updates=len(updates), contacts=sum(row["contacts"] for row in updates),
        uncertified=sum(row["uncertified_pairs"] for row in updates),
        step_end_intersections=sum(row["static_intersections"] for row in ends),
        entered_unseen_updates=sum(row.get("entered_unseen", 0) > 0 for row in measured),
        entered_unseen_pairs=sum(row.get("entered_unseen", 0) for row in measured),
        unseen_min_distance=min((row["unseen_minimum_distance"] for row in measured
                                 if row.get("unseen_minimum_distance") is not None), default=None),
        energy_updates=len(measured), energy_rose=len(rose), energy_rose_by_cause=by_cause,
        energy_rose_with_unseen=sum(row.get("entered_unseen", 0) > 0 for row in rose),
        largest_relative_rise=max((rise(row) for row in rose), default=0.0),
        median_relative_rise=float(np.median([rise(row) for row in rose])) if rose else 0.0,
        converged_checked=len(converged), above_threshold=sum(ratio > 1.0 for ratio in ratios),
        largest_ratio=max(ratios, default=None), largest_residual_disagreement=max(agreement, default=None))


def main(argv=None) -> int:
    out = []
    for folder in (argv if argv is not None else sys.argv[1:]):
        for path in sorted(Path(folder).glob("*.updates.jsonl")):
            out.append(dict(run=Path(folder).name, **summarise(path)))
    d_hat = 0.0075
    print("| run | scene | steps | passes | max | capped | inverted steps | radius max (d_hat) | contact-limited passes | radius-limited passes | advances | pairs max |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out:
        print(f"| {r['run']} | {r['scene']} | {r['steps']} | {r['passes']} | {r['passes_max']} | {r['not_converged']} | {r['inverted_steps']} | "
              f"{r['radius_dhat_max'] / d_hat:.2f} | {r['contact_limited_passes']} | {r['radius_limited_passes']} | {r['advances']} | {r['pairs_max']} |")
    print()
    print("| run | scene | updates | contacts | uncertified | step-end intersections | updates with unseen entry | unseen pairs | energy rose / measured | none | contact | radius | both | rose with unseen | largest rise | converged steps | above threshold | largest ratio | residual disagreement |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out:
        c = r["energy_rose_by_cause"]
        cell = lambda name: f"{c[name][1]}/{c[name][0]}"
        fmt = lambda value: "n/a" if value is None else f"{value:.2e}"
        print(f"| {r['run']} | {r['scene']} | {r['updates']} | {r['contacts']} | {r['uncertified']} | {r['step_end_intersections']} | "
              f"{r['entered_unseen_updates']} | {r['entered_unseen_pairs']} | {r['energy_rose']}/{r['energy_updates']} | {cell('none')} | "
              f"{cell('contact')} | {cell('radius')} | {cell('both')} | {r['energy_rose_with_unseen']} | {r['largest_relative_rise']:.2e} | "
              f"{r['converged_checked']} | {r['above_threshold']} | {fmt(r['largest_ratio'])} | {fmt(r['largest_residual_disagreement'])} |")
    print()
    print("JSON " + json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
