"""Geometric-mean final ratio and median step GE per method and budget, over the scenes every method finished."""
import json, sys, collections, math, pathlib, statistics
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.suite import collect
root = ROOT / "research" / "results"
weights, _ = collect.load_weights(root / "e7-profile")
tier, methods, dirs = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
ratio = collections.defaultdict(dict); cost = collections.defaultdict(lambda: collections.defaultdict(float)); nsteps = collections.defaultdict(int); failed=set()
for d in dirs:
    for line in open(root / d / "steps.jsonl"):
        r = json.loads(line)
        if r.get("tier") != tier or r.get("method") not in methods: continue
        key = (r["method"], r["budget"], r["scene"])
        if r.get("failure") or r.get("free_final") is None: failed.add(key); continue
        ratio[key].setdefault("v", []).append(max(r["free_final"] / r["free_guess"], 1e-300)) if r.get("free_guess") else None
    for line in open(root / d / "iterations.jsonl"):
        r = json.loads(line)
        if r.get("tier") != tier or r.get("method") not in methods: continue
        cost[(r["method"], r["budget"], r["scene"])][r["step"]] += collect._cost(r, weights)
budgets = sorted({k[1] for k in ratio})
for b in budgets:
    scenes = None
    for m in methods:
        mine = {k[2] for k in ratio if k[0] == m and k[1] == b and k not in failed}
        if mine: scenes = mine if scenes is None else scenes & mine
    for m in methods:
        keys = [(m, b, s) for s in sorted(scenes or []) if (m, b, s) in ratio]
        if not keys: continue
        g = math.exp(statistics.mean(statistics.mean(math.log(v) for v in ratio[k]["v"]) for k in keys))
        c = statistics.median(statistics.median(cost[k].values()) for k in keys if cost[k])
        fails = sorted(k[2] for k in failed if k[0] == m and k[1] == b)
        print(f"K={b:3d} {m:28s} ratio {g:9.2e}  GE/step {c:6.0f}  scenes {len(keys)}" + (f"  FAILED {fails}" if fails else ""))
    print()
