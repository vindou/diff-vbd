"""Generate the fTetWild background sizing mesh for the halfspace block.

The asset spec (``validation.assets.REQUIRED_ASSETS``) wants this block GRADED: ~0.15
within radius 1.5 of the origin -- where the indentation contact patch lives -- relaxing
to ~0.8 at the boundary. fTetWild consumes that as a ``--bg-mesh``: a tet mesh whose
per-vertex ``values`` field is the absolute target edge length, barycentrically
interpolated at every point it considers refining.

The background mesh is a Kuhn-split (6 tets per cell) tensor grid over the block plus a
margin. Kuhn rather than the 5-tet split for the same reason the solver's closed-surface
validator cites: it conforms unconditionally, so the interpolation field is continuous
across every cell face. The margin matters too -- a query outside the background mesh
gets no sizing at all (fTetWild falls back to the global ``-a``), so the grid must
strictly contain everywhere the optimiser can place a vertex, envelope included.

Provenance note: the pinned fTetWild commit (d7d99bb) loads ``--bg-mesh`` but never
installs the interpolant and aborts with ``std::bad_function_call``; the binary that
consumed this file carries the one-block patch in ``ftetwild-bg-mesh-sizing.patch``
(next to this script), which resurrects upstream's own commented-out interpolation.

Usage::

    python make_bg_sizing_mesh.py            # writes bg_sizing.msh next to this script
"""

from pathlib import Path

import numpy as np

FINE_SIZE = 0.15
COARSE_SIZE = 0.8
FINE_RADIUS = 1.5   # full resolution inside this distance of the origin
RAMP_LENGTH = 3.0   # linear relaxation from FINE_SIZE to COARSE_SIZE over this distance
MARGIN = 0.5        # beyond the block's [-4, 4]^2 x [-4, 0] bounding box
SPACING = 1.0       # background grid cell size; only needs to resolve the ramp

# The Kuhn (Freudenthal) split of a unit cube: six tets around the main diagonal,
# indexed into the cube's corners as (x, y, z) bit triples.
_KUHN_TETS = (
    (0b000, 0b100, 0b110, 0b111),
    (0b000, 0b110, 0b010, 0b111),
    (0b000, 0b010, 0b011, 0b111),
    (0b000, 0b011, 0b001, 0b111),
    (0b000, 0b001, 0b101, 0b111),
    (0b000, 0b101, 0b100, 0b111),
)


def sizing(points: np.ndarray) -> np.ndarray:
    distance = np.linalg.norm(points, axis=1)
    ramp = np.clip((distance - FINE_RADIUS) / RAMP_LENGTH, 0.0, 1.0)
    return FINE_SIZE + (COARSE_SIZE - FINE_SIZE) * ramp


def main() -> None:
    xs = np.arange(-4.0 - MARGIN, 4.0 + MARGIN + 0.5 * SPACING, SPACING)
    ys = xs
    zs = np.arange(-4.0 - MARGIN, 0.0 + MARGIN + 0.5 * SPACING, SPACING)
    nx, ny, nz = len(xs), len(ys), len(zs)

    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    def node(ix, iy, iz):
        return (ix * ny + iy) * nz + iz

    tets = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            for iz in range(nz - 1):
                corners = [
                    node(ix + (c >> 2 & 1), iy + (c >> 1 & 1), iz + (c & 1))
                    for c in range(8)
                ]
                for tet in _KUHN_TETS:
                    tets.append([corners[v] for v in tet])
    tets = np.asarray(tets, dtype=np.int64)
    values = sizing(grid)

    out = Path(__file__).parent / "bg_sizing.msh"
    with out.open("w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        f.write(f"$Nodes\n{len(grid)}\n")
        for i, (x, y, z) in enumerate(grid, start=1):
            f.write(f"{i} {x:.6g} {y:.6g} {z:.6g}\n")
        f.write("$EndNodes\n")
        f.write(f"$Elements\n{len(tets)}\n")
        for i, tet in enumerate(tets, start=1):
            a, b, c, d = (v + 1 for v in tet)
            f.write(f"{i} 4 0 {a} {b} {c} {d}\n")
        f.write("$EndElements\n")
        f.write('$NodeData\n1\n"values"\n1\n0.0\n3\n0\n1\n')
        f.write(f"{len(grid)}\n")
        for i, value in enumerate(values, start=1):
            f.write(f"{i} {value:.6g}\n")
        f.write("$EndNodeData\n")
    print(f"wrote {out}: {len(grid)} nodes, {len(tets)} tets, "
          f"sizes {values.min():.3g}..{values.max():.3g}")


if __name__ == "__main__":
    main()
