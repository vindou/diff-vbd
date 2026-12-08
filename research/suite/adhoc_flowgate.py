"""Tables from ``flowgate.jsonl``: medians over recorded states, per scene group, mode and coarse cells.

    python research/suite/adhoc_flowgate.py DIR [DIR ...]

For each horizon: what the flow itself reaches (share of the energy gap closed, residual
ratio), then per ring the fitted stride and the energy-optimal element of the same span.
"""
import collections, json, pathlib, statistics, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
rows = []
for name in sys.argv[1:]:
    rows += [json.loads(line) for line in open(ROOT / "research" / "results" / name / "flowgate.jsonl")]
groups = collections.defaultdict(list)
for row in rows:
    groups[(row["scene"], row["mode"], row["cells"])].append(row)
med = statistics.median
for (scene, mode, cells), chosen in sorted(groups.items()):
    states = len({row["step"] for row in chosen})
    print(f"\n{scene}  {mode}  cells {cells}  ({states} states, {chosen[0]['vertices']} vertices, start ratio {med(r['start_ratio'] for r in chosen):.2g})")
    rings = sorted({row["ring"] for row in chosen})
    print("  horizon | flow: gap, ratio | " + " | ".join(f"ring {ring}: fit gap, fit ratio, span ratio" for ring in rings if ring in (1, 2, 4)))
    for horizon in sorted({row["horizon"] for row in chosen}):
        at = [row for row in chosen if row["horizon"] == horizon]
        line = f"  {horizon:7.0f} | {med(r['energy_removed_flow'] for r in at):5.2f} {med(r['ratio_flow'] for r in at):8.2g} | "
        cells_out = []
        for ring in rings:
            if ring not in (1, 2, 4):
                continue
            mine = [row for row in at if row["ring"] == ring]
            cells_out.append(f"{med(r['energy_removed_fit'] for r in mine):5.2f} {med(r['ratio_fit'] for r in mine):8.2g} {med(r['ratio_span'] for r in mine):8.2g}")
        print(line + " | ".join(cells_out))

# Compact view: residual ratio after one stride of 4 and 16, for the flow, the fitted
# stride at rings 1 and 4, and the span optimum at rings 1 and 4 (which has no stride).
print("\n\nCOMPACT: residual ratio (start = 1). flow@T | fit ring1@T, fit ring4@T | span ring1, ring4, ring8")
for (scene, mode, cells), chosen in sorted(groups.items()):
    def pick(key, horizon, ring):
        values = [row[key] for row in chosen if row["horizon"] == horizon and row["ring"] == ring]
        return med(values) if values else float("nan")
    parts = []
    for horizon in (4.0, 16.0, 64.0):
        parts.append(f"T={horizon:2.0f}: {pick('ratio_flow', horizon, 1):6.2g} | {pick('ratio_fit', horizon, 1):5.2g} {pick('ratio_fit', horizon, 4):5.2g}")
    print(f"{scene:18s} {mode:6s} c{cells}  " + "   ".join(parts) + f"   span {pick('ratio_span', 4.0, 1):5.2g} {pick('ratio_span', 4.0, 4):5.2g} {pick('ratio_span', 4.0, 8):5.2g}")
