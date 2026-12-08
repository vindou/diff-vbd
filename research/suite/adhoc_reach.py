"""Iterations and GE to reach a residual ratio, per scene and method (median over timesteps)."""
import json, sys, collections, statistics, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.suite import collect
root = ROOT / "research" / "results"
weights, src = collect.load_weights(root / "e7-profile")
print("weights", {k: round(v, 2) for k, v in weights.items()}, src)
thresholds = [float(t) for t in sys.argv[1].split(",")]
runs = collections.defaultdict(list)
for d in sys.argv[2:]:
    for line in open(root / d / "iterations.jsonl"):
        r = json.loads(line)
        runs[(r["scene"], r["method"], r["budget"], r["step"])].append(r)
table = collections.defaultdict(lambda: collections.defaultdict(list))
for (scene, method, budget, step), rows in runs.items():
    rows.sort(key=lambda r: r["iteration"])
    start = rows[0]["free_rms_before"]
    for t in thresholds:
        cost, hit = 0.0, None
        setup = weights["evals_hvp"] * max(0.0, (rows[0].get("evals_hvp") or 0.0) - 1.5) if "-c" in method and "lag" in method or method.startswith("lc-c") else 0.0
        for r in rows:
            cost += collect._cost(r, weights)
            if r["free_rms_after"] is None: break
            if r["free_rms_after"] <= t * start:
                hit = (r["iteration"] + 1, cost, cost - setup); break
        table[(scene, method, budget)][t].append(hit)
verts = {}
for (scene, method, budget, step), rows in runs.items(): verts[scene] = rows[0]["vertices"]
for key in sorted(table, key=lambda k: (verts[k[0]], k[0], k[1])):
    out = []
    for t in thresholds:
        hits = table[key][t]
        if any(h is None for h in hits):
            done = sum(h is not None for h in hits)
            out.append(f"  >{key[2]} ({done}/{len(hits)})        ")
        else:
            out.append(f"  {statistics.median(h[0] for h in hits):5.0f} its {statistics.median(h[1] for h in hits):6.0f} GE ({statistics.median(h[2] for h in hits):5.0f})")
    print(f"{key[0]:22s} {verts[key[0]]:6d} {key[1]:34s}" + "".join(out))
