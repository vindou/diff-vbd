"""Does a canonical scene build the problem the December table's builder builds?

    python -m benchmarks.siggraph2027.checks.scene_roundtrip [scene ...]

For each table scene: build it with ``benchmarks.newton_mk.scenes.build``, convert it to a
``CanonicalScene``, save and load that, rebuild the problem with the adapter, and compare every
array leaf of the two problems and states. Prints the largest absolute and relative difference
per scene and the leaves that differ; exits 1 if any leaf differs in shape, dtype or beyond 1e-12 relative.
"""

import sys
import tempfile

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from benchmarks.newton_mk import scenes  # noqa: E402
from benchmarks.siggraph2027 import scene as scene_module  # noqa: E402
from benchmarks.siggraph2027.adapters import newton_mk  # noqa: E402


def leaves(tree):
    paths = jax.tree_util.tree_flatten_with_path(tree)[0]
    return {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in paths}


def main(names) -> int:
    bad = 0
    for name in names:
        problem, state, _ = scenes.build(name)
        canonical = scene_module.from_table(name)
        with tempfile.TemporaryDirectory() as directory:
            recorded = canonical.save(directory)
            loaded = scene_module.CanonicalScene.load(directory)
        assert loaded.content_hash() == recorded
        rebuilt, restate = newton_mk.build_problem(loaded)
        a, b = leaves((problem, state)), leaves((rebuilt, restate))
        notes, worst_abs, worst_rel = [], 0.0, 0.0
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                notes.append(f"{key}: only in {'table' if key in a else 'canonical'}")
                continue
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                notes.append(f"{key}: {x.dtype}{x.shape} vs {y.dtype}{y.shape}")
                continue
            if x.size == 0 or np.array_equal(x, y):
                continue
            if x.dtype.kind != "f":
                notes.append(f"{key}: {int((x != y).sum())} of {x.size} entries differ")
                continue
            difference = float(np.abs(x - y).max())
            relative = difference / max(float(np.abs(x).max()), 1e-300)
            worst_abs, worst_rel = max(worst_abs, difference), max(worst_rel, relative)
            notes.append(f"{key}: max abs {difference:.3e}, relative {relative:.3e}")
        triangles, edges = scene_module.surface(loaded.tets)
        fatal = [note for note in notes if "relative" not in note] or worst_rel > 1e-12
        bad += bool(fatal)
        print(f"ROUNDTRIP {name} hash {recorded[:16]} vertices {loaded.rest_positions.shape[0]} surface_triangles "
              f"{triangles.shape[0]} edges {edges.shape[0]} leaves {len(a)} differing {len(notes)} worst_abs {worst_abs:.3e} "
              f"worst_rel {worst_rel:.3e} {'FAIL' if fatal else 'OK'}", flush=True)
        for note in notes:
            print(f"   {note}")
    print(f"ROUNDTRIP_DONE bad {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or list(scene_module.BUILDERS)))
