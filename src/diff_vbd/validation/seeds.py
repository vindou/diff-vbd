"""Structured seed meshes for convergence families.

The convergence studies subdivide a committed seed rather than committing a family:
``subdivide.subdivision_family`` gives exactly h/2 per level in milliseconds, and the
139k-tet fine level a study actually runs does not belong in git. What must be committed
is the *seed* -- and for a box, generating it beats meshing it. The Kuhn (Freudenthal)
triangulation cuts each grid cell into six congruent tetrahedra around its main diagonal:
every element of a cubic-cell box has aspect ratio 8.42 (longest edge over inradius),
against a max of ~27 from fTetWild on the same box, and at matched h that quality gap is
worth ~3-4x in L-infinity error, ~1.5x in L2. Shape regularity is a *hypothesis* of the
convergence theorem, not a nicety -- degrading it silently depressed a measured L2 order
from 1.89 to 1.40 in this repo -- so the seed with one congruence class is the right
abscissa, and it is exactly reproducible from ~30 lines instead of a binary artifact.

Boxes only, and that is a feature: subdivision midpoints stay on flat faces, so the
family adds zero geometry error, whereas subdividing any curved domain freezes the
seed's geometry error at every level (measured: 0.0995% volume error at three successive
levels of the cylinder) and eventually reads as a convergence defect. MMS is
geometry-agnostic; give it a box.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from diff_vbd.validation.subdivide import _orient

#: The six permutations of (x, y, z): one Kuhn tetrahedron each. Walking the cell from
#: corner (0,0,0) to (1,1,1) one axis at a time in permutation order visits four grid
#: corners; those are the tet. All six share the cell's main diagonal, and every cell is
#: cut identically, so shared faces between cells carry matching diagonals -- the mesh is
#: conforming by construction.
_PERMUTATIONS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def kuhn_box(cells, *, extent=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    """Kuhn-triangulated box: ``cells`` grid cells per axis, six tets per cell.

    Returns ``(positions, tets)`` as float64 / int32 JAX arrays with every element
    positively oriented. The volume is exact by construction (six tets of V/6 per cell),
    so ``total_volume`` equals the product of ``extent`` to round-off.
    """
    nx, ny, nz = (int(n) for n in cells)
    if min(nx, ny, nz) < 1:
        raise ValueError(f"cells must be at least 1 per axis, got {cells!r}")

    axes = [
        np.linspace(o, o + e, n + 1)
        for o, e, n in zip(origin, extent, (nx, ny, nz), strict=True)
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    positions = grid.reshape(-1, 3)

    def vertex_index(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    base = np.stack(
        np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), axis=-1
    ).reshape(-1, 3)

    steps = np.eye(3, dtype=np.int64)
    corner_offsets = []  # (6, 4, 3): the four grid corners of each permutation's tet
    for permutation in _PERMUTATIONS:
        walk = np.zeros(3, dtype=np.int64)
        corners = [walk.copy()]
        for axis in permutation:
            walk = walk + steps[axis]
            corners.append(walk.copy())
        corner_offsets.append(corners)
    corner_offsets = np.asarray(corner_offsets)

    cell_corners = base[:, None, None, :] + corner_offsets[None, :, :, :]
    tets = vertex_index(
        cell_corners[..., 0], cell_corners[..., 1], cell_corners[..., 2]
    ).reshape(-1, 4)

    tets = _orient(positions, tets.astype(np.int64))
    return jnp.asarray(positions, dtype=jnp.float64), jnp.asarray(tets, dtype=jnp.int32)
