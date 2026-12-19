"""Old (loop) against new (grouped) guard_points: identical outputs, and timings, on bowl and gyroid builds."""
import sys, time, types
import numpy as np
sys.path.insert(0, ".")
import contact_study as cs
from diff_vbd.solver.implicit import surface
src = open(surface.__file__).read()
i = src.index("    boxes = m ** 3"); j = src.index("    # representative hosts")
old = '''    have = {(c, s) for c, s, _ in triples.tolist()}
    missing = np.array([(c, s) for c, s in maybe.tolist() if (c, s) not in have], dtype=np.int64).reshape(-1, 2)
    if len(missing):
        order = np.argsort(cell_of, kind="stable")
        starts = np.searchsorted(cell_of[order], np.arange(len(cell_key)))
        ends = np.searchsorted(cell_of[order], np.arange(len(cell_key)), side="right")
        extra = []
        for c, s in missing.tolist():
            members = order[starts[c]:ends[c]]
            centre = lo + cell_key[c] * h + (grid[s] + 0.5) * sub
            nearest = members[np.argmin(np.sum((model.points[material][members] - centre) ** 2, axis=1))]
            extra.append((c, s, piece[nearest]))
        triples = np.unique(np.concatenate([triples, np.array(extra)]), axis=0)
'''
mod = types.ModuleType("surface_old"); mod.__dict__.update(surface.__dict__)
exec(compile(src[:i] + old + src[j:], "surface_old", "exec"), mod.__dict__)
for name, res in [("bowl", 8), ("bowl", 16), ("gyroid", 16)]:
    sc = cs.scene(name); h = float(sc["size"][0]) / res
    depth = 2 if sc["subcell"] is None else max(0, int(round(np.log2(sc["subcell"] * h))))
    model = cs.build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], h, depth=depth, split_pieces=sc["split"])
    t = time.perf_counter(); a = surface.guard_points(sc["phi"], model, sc["lo"], h, depth=2); ta = time.perf_counter() - t
    t = time.perf_counter(); b = mod.guard_points(sc["phi"], model, sc["lo"], h, depth=2); tb = time.perf_counter() - t
    same = all(np.array_equal(getattr(a, f), getattr(b, f)) for f in ("points", "nodes", "basis"))
    print(f"{name} res {res}: guards {a.count} identical {same} new {ta:.2f}s old {tb:.2f}s", flush=True)
