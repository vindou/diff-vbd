"""Uniform 1-to-8 tetrahedral refinement, for controlled convergence families.

A convergence order is a measurement, and its abscissa has to be *controlled*. fTetWild
does not offer that -- measured on an 8x8x4 box, requested edge lengths spanning 6x
(``-a`` 3.0 down to 0.5) delivered element sizes spanning 1.2x, and non-monotonically:
``-a 1.4`` produced a *coarser* mesh than ``-a 3.0``. That is not a defect. It is a robust
mesher for imperfect input, treating the requested length as a target for a quality
optimisation that also has to resolve the envelope and the geometry's sharp edges, which
puts a floor on coarseness. It is simply the wrong instrument for h-refinement.

Subdividing an authored mesh instead gives **exactly** h/2 per level, nested meshes, and a
noise amplification of ``1/log 2 = 1.44`` on every interval -- against 15.6 on the worst
pair of the fTetWild cylinder family. The geometry stays the one that was authored; only
the refinement is systematic.

**The construction** (Freudenthal, and Bey 1995). Each tetrahedron gains the six midpoints
of its edges. Four corner tetrahedra are cut off, each similar to the parent at half
scale, hence one eighth of its volume. What remains is an octahedron of volume ``V/2``,
which splits into four more along one of its three internal diagonals.

That diagonal is a *choice*, and it decides whether the family keeps its shape quality. All
three tile correctly and all preserve volume exactly, so a wrong choice is invisible in
every obvious check. Measured on a real seed: hardcoding one diagonal for every element ran
the worst aspect ratio 27 -> 38 -> 67 over two levels, while selecting the **shortest**
diagonal per element holds it at 27 -> 27 -> 30 with the median and 99th percentile flat or
improving. Bey's bounded-similarity-class result assumes selection consistent with the
element's own shape; applying one global choice does not qualify, and degraded elements
inflate the interpolation-error constant that a convergence study is trying to measure.

**Exact for flat boundaries, approximate for curved ones.** Midpoints of a planar face
stay on that face, so a box refines with zero added geometry error. On a curved surface the
midpoints sit on the chords rather than the surface, so geometric error is *frozen* at the
coarse mesh's level instead of falling with h. For a convergence study that matters: the
geometry error would stop being negligible and start contaminating the measured order. Use
subdivision on polyhedral domains, and ``--bg-mesh`` when the boundary is curved.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

#: The six edges of a tetrahedron, as local vertex-index pairs. Order is load-bearing: the
#: sub-tetrahedron table below indexes midpoints by position in this list.
_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))

#: The four corner children, in terms of parent corners ``v0..v3`` (0-3) and edge midpoints
#: ``m0..m5`` (4-9, following ``_EDGES``). Each is similar to the parent at half scale.
_CORNERS = ((0, 4, 6, 7), (1, 4, 5, 8), (2, 5, 6, 9), (3, 7, 8, 9))

#: The interior octahedron, tiled four ways across each of its three internal diagonals.
#: The diagonals join midpoints of *opposite* parent edges: m0-m5, m1-m3, m2-m4.
#:
#: The choice is per element and is not cosmetic. Fixing one diagonal for every tetrahedron
#: -- which this module did initially -- lets quality drift: measured on a real seed, the
#: worst aspect ratio grew 27 -> 38 -> 67 over two levels. Bey's bounded-similarity-class
#: result assumes the diagonal is selected consistently *with the element's shape*, not
#: chosen once globally. Taking the shortest diagonal is the standard rule and keeps the
#: octahedral children as close to regular as the parent allows.
#:
#: Conformity is unaffected either way: the diagonal is interior to one parent, so it never
#: touches a shared face.
_OCTAHEDRA = (
    ((4, 9, 5, 6), (4, 9, 6, 7), (4, 9, 7, 8), (4, 9, 8, 5)),  # diagonal m0-m5
    ((5, 7, 4, 6), (5, 7, 6, 9), (5, 7, 9, 8), (5, 7, 8, 4)),  # diagonal m1-m3
    ((6, 8, 4, 5), (6, 8, 5, 9), (6, 8, 9, 7), (6, 8, 7, 4)),  # diagonal m2-m4
)

#: Which midpoint pair each diagonal joins, as local slots into the 0-9 corner/midpoint list.
_DIAGONAL_ENDS = ((4, 9), (5, 7), (6, 8))


def subdivide_once(positions, tets):
    """Split every tetrahedron into eight. Returns ``(positions, tets)`` as numpy arrays.

    Midpoints are shared between neighbouring tetrahedra rather than duplicated, so the
    result is conforming: an edge midpoint is one vertex, whichever element reaches it.
    That is what ``np.unique`` over canonicalised edge keys buys, and getting it wrong
    would produce a mesh that looks right, has the right volume, and is silently cracked
    along every interior face.

    Vectorised throughout. A Python loop over elements here would cost the same per-element
    dispatch overhead that made ``build_lumped_masses`` take 83 minutes at six million tets.
    """
    points = np.asarray(positions, dtype=np.float64)
    cells = np.asarray(tets, dtype=np.int64)
    num_points = points.shape[0]

    # (M, 6, 2) global vertex pairs, canonicalised so an edge has one key from either side.
    edge_pairs = cells[:, np.asarray(_EDGES)]
    edge_keys = np.sort(edge_pairs, axis=2).reshape(-1, 2)
    unique_edges, inverse = np.unique(edge_keys, axis=0, return_inverse=True)

    midpoints = 0.5 * (points[unique_edges[:, 0]] + points[unique_edges[:, 1]])
    # Local slot 0-3 is a parent corner, 4-9 is the midpoint of _EDGES[slot - 4].
    corner_and_midpoint = np.concatenate(
        [cells, num_points + inverse.reshape(-1, 6)], axis=1
    )
    refined_points = np.concatenate([points, midpoints], axis=0)

    # Shortest diagonal per element, then gather that element's octahedral tiling.
    ends = np.asarray(_DIAGONAL_ENDS)
    heads = refined_points[corner_and_midpoint[:, ends[:, 0]]]
    tails = refined_points[corner_and_midpoint[:, ends[:, 1]]]
    choice = np.argmin(np.linalg.norm(heads - tails, axis=2), axis=1)

    corners = corner_and_midpoint[:, np.asarray(_CORNERS)]
    octahedra = np.asarray(_OCTAHEDRA)[choice]
    interior = np.take_along_axis(
        corner_and_midpoint[:, None, :].repeat(4, axis=1), octahedra, axis=2
    )
    children = np.concatenate([corners, interior], axis=1).reshape(-1, 4)

    refined_cells = _orient(refined_points, children)
    return refined_points, refined_cells.astype(np.int32)


def _orient(points, cells):
    """Flip any negatively oriented child.

    The child table is written for a positively oriented parent, but the parent mesh is an
    input and ``deformation_gradient`` takes no absolute value -- a negative rest element
    inverts ``det F`` for that element permanently and would be reported as an inversion by
    the very diagnostic built to find real ones. Cheaper to enforce than to trust.
    """
    edges = points[cells[:, 1:]] - points[cells[:, :1]]
    flipped = np.linalg.det(edges) < 0.0
    cells[flipped] = cells[flipped][:, [0, 2, 1, 3]]
    return cells


def subdivision_family(positions, tets, levels: int, *, dtype=jnp.float64):
    """A nested refinement family: the input, then ``levels`` successive 1-to-8 splits.

    Element size halves exactly at each step, so the abscissa of a convergence plot is
    known rather than measured -- and the levels are *nested*, which means the coarse
    solution lives in the fine space and the comparison is not confounded by the meshes
    resolving different geometry.

    Cost grows 8x per level; three levels is 512x the elements of the seed, so seed coarse.
    """
    if levels < 0:
        raise ValueError(f"levels must be non-negative, got {levels}")
    points = np.asarray(positions, dtype=np.float64)
    cells = np.asarray(tets, dtype=np.int64)
    family = [(jnp.asarray(points, dtype=dtype), jnp.asarray(cells, dtype=jnp.int32))]
    for _ in range(levels):
        points, cells = subdivide_once(points, cells)
        family.append((jnp.asarray(points, dtype=dtype), jnp.asarray(cells, dtype=jnp.int32)))
    return family
