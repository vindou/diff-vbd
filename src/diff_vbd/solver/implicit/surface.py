"""Surface quadrature on the zero level set, in material space, for contact (P2 of the research programme).

``marching_tetrahedra`` triangulates ``{phi = 0}`` on a lattice of spacing ``delta`` whose nodes sit at cell centres
of a grid through ``lo``: each lattice cube is split into six tetrahedra, and ``phi`` is taken as linear on each. A
plane through grid lines (the faces of a grid-aligned box) is then recovered exactly; curved parts and sharp edges
carry an O(delta^2) and O(delta) error in area respectively.

``surface_samples`` turns the triangles into quadrature samples, one per lattice cube: the area-weighted centroid of the
cube's triangles, weighted by their total area (on a planar piece it lies on the plane), attached to the trilinear cell (and, with per-piece duplication, the piece) that holds it. A sample at material point
X moves with the body as x = X + sum_k B_k(X) u_k. Its basis values are those of its own cell. With per-piece
duplication, the piece is the one of the nearest material quadrature point in the same cell.
"""

import dataclasses

import numpy as np
from scipy.spatial import cKDTree

from diff_vbd.solver.implicit.grid import trilinear_basis
from diff_vbd.solver.implicit.model import QuadratureModel

# Six tetrahedra of the unit cube around the diagonal (0,0,0)-(1,1,1); corners indexed 4a + 2b + c.
_CUBE = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=np.int64)
_TETS = np.array([[0, 4, 6, 7], [0, 4, 5, 7], [0, 1, 5, 7], [0, 1, 3, 7], [0, 2, 3, 7], [0, 2, 6, 7]])
_OTHERS = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


@dataclasses.dataclass(frozen=True)
class SurfaceSamples:
    points: np.ndarray  #: (S, 3) material positions on the zero level set
    nodes: np.ndarray  #: (S, K) int32 nodes of each sample's element
    basis: np.ndarray  #: (S, K) basis values at the sample
    weight: np.ndarray  #: (S,) area weights
    fallbacks: int = 0  #: samples whose own cell held no material point (attached to the nearest point instead)

    @property
    def count(self) -> int:
        return int(self.weight.shape[0])

    def area(self) -> float:
        return float(np.sum(self.weight))


def marching_tetrahedra(sdf, lo, hi, delta: float, *, block: int = 16, chunk: int = 1 << 20,
                        return_cubes: bool = False):
    """Triangles ``(T, 3, 3)`` of ``{sdf = 0}`` whose centroids lie in ``[lo, hi]``.

    Narrow band: the lattice is cut into blocks of ``block``^3 cubes. ``sdf`` is assumed 1-Lipschitz, so a block whose
    centre is farther from the surface than its half-diagonal holds no surface and is skipped.
    With ``return_cubes``, also a global index ``(T,)`` of the lattice cube each triangle comes from.
    """
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    cubes = np.ceil((hi - lo) / delta).astype(np.int64) + 1  # lattice cubes per axis
    origin = lo - 0.5 * delta  # lattice node (0, 0, 0)
    nblocks = -(-cubes // block)
    bidx = np.stack(np.meshgrid(*[np.arange(n) for n in nblocks], indexing="ij"), -1).reshape(-1, 3)
    centre = origin + (bidx + 0.5) * block * delta
    reach = 0.5 * np.sqrt(3.0) * block * delta * (1.0 + 1e-9)
    bidx = bidx[np.abs(np.asarray(sdf(centre), dtype=np.float64)) <= reach]
    local = np.stack(np.meshgrid(*[np.arange(block + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    per_chunk = max(1, chunk // len(local))
    all_tris, all_cubes = [], []
    for c0 in range(0, len(bidx), per_chunk):
        b = bidx[c0:c0 + per_chunk]
        nodes = b[:, None, :] * block + local[None]  # (nb, (B+1)^3, 3) global lattice node indices
        phi = np.asarray(sdf((origin + delta * nodes).reshape(-1, 3)), dtype=np.float64)
        phi = phi.reshape(len(b), block + 1, block + 1, block + 1)
        corner = np.stack([phi[:, a:a + block, bb:bb + block, cc:cc + block] for a, bb, cc in _CUBE], -1)
        neg = corner < 0
        mixed = np.argwhere(neg.any(-1) & ~neg.all(-1))  # (M, 4): block, i, j, k
        if len(mixed) == 0:
            continue
        gcube = b[mixed[:, 0]] * block + mixed[:, 1:]  # global cube index
        inside = np.all(gcube < cubes, axis=1)
        mixed, gcube = mixed[inside], gcube[inside]
        cube_phi = corner[mixed[:, 0], mixed[:, 1], mixed[:, 2], mixed[:, 3]]  # (M, 8)
        cube_pos = origin + delta * (gcube[:, None, :] + _CUBE[None])  # (M, 8, 3)
        tris, owner = _triangulate(cube_phi, cube_pos)
        all_tris.append(tris)
        all_cubes.append((gcube[owner, 0] * cubes[1] + gcube[owner, 1]) * cubes[2] + gcube[owner, 2])
    if not all_tris:
        return (np.zeros((0, 3, 3)), np.zeros(0, np.int64)) if return_cubes else np.zeros((0, 3, 3))
    tris, cube = np.concatenate(all_tris), np.concatenate(all_cubes)
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    centroid = tris.mean(1)
    keep = (area > 0) & np.all((centroid >= lo - 1e-12) & (centroid <= hi + 1e-12), axis=1)
    return (tris[keep], cube[keep]) if return_cubes else tris[keep]


def _triangulate(cube_phi, cube_pos):
    """Marching tetrahedra on cubes with corner values ``(M, 8)``: triangles and the cube each comes from."""
    tet_phi = cube_phi[:, _TETS].reshape(-1, 4)
    tet_pos = cube_pos[:, _TETS].reshape(-1, 4, 3)
    tet_cube = np.repeat(np.arange(len(cube_phi)), len(_TETS))
    neg = tet_phi < 0
    n_neg = neg.sum(1)

    def cross(p, f, i, j):  # crossing on edge (i, j) of each tet
        r = np.arange(len(f))
        fi, fj = f[r, i], f[r, j]
        t = (fi / (fi - fj))[:, None]
        return p[r, i] + t * (p[r, j] - p[r, i])

    triangles, owners = [], []
    lone = (n_neg == 1) | (n_neg == 3)
    if lone.any():
        p, f, s = tet_pos[lone], tet_phi[lone], neg[lone]
        a = np.where(s.sum(1) == 1, np.argmax(s, 1), np.argmax(~s, 1))
        others = _OTHERS[a]
        triangles.append(np.stack([cross(p, f, a, others[:, m]) for m in range(3)], axis=1))
        owners.append(tet_cube[lone])
    pair = n_neg == 2
    if pair.any():
        p, f, s = tet_pos[pair], tet_phi[pair], neg[pair]
        a, b, c, d = np.argsort(~s, axis=1, kind="stable").T  # the two negatives first
        ac, ad, bd, bc = cross(p, f, a, c), cross(p, f, a, d), cross(p, f, b, d), cross(p, f, b, c)
        triangles += [np.stack([ac, ad, bd], axis=1), np.stack([ac, bd, bc], axis=1)]
        owners += [tet_cube[pair], tet_cube[pair]]
    if not triangles:
        return np.zeros((0, 3, 3)), np.zeros(0, np.int64)
    return np.concatenate(triangles), np.concatenate(owners)


def surface_samples(sdf, model: QuadratureModel, lo, h: float, delta: float, *, hi=None,
                    material_threshold: float | None = None, neighbours: int = 16) -> SurfaceSamples:
    """Area-weighted samples on ``{sdf = 0}`` attached to a trilinear ``model`` built on the grid ``(lo, h)``.

    ``material_threshold``: quadrature weights at or below it are finite-cell (alpha) points and never host a sample;
    default ``1e-3`` times the largest weight.
    """
    lo = np.asarray(lo, dtype=np.float64)
    if hi is None:
        hi = model.rest.max(axis=0)
    tris, cube = marching_tetrahedra(sdf, lo, hi, delta, return_cubes=True)
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    _, group = np.unique(cube, return_inverse=True)
    weight = np.bincount(group, weights=area)
    points = np.stack([np.bincount(group, weights=area * tris[:, :, d].mean(axis=1)) for d in range(3)], 1)
    points = points / weight[:, None]
    nodes, basis, fallbacks = attach_points(model, points, lo, h, material_threshold=material_threshold,
                                            neighbours=neighbours)
    return SurfaceSamples(points=points, nodes=nodes, basis=basis, weight=weight, fallbacks=fallbacks)


def attach_points(model: QuadratureModel, points: np.ndarray, lo, h: float, *, material_threshold: float | None = None,
                  neighbours: int = 16):
    """Nodes ``(P, 8)``, basis values ``(P, 8)`` and the fallback count of material points in a trilinear ``model``.

    Each point takes the cell that contains it and, with per-piece duplication, the piece of the nearest material
    quadrature point in that cell. A point whose cell holds no material point among its ``neighbours`` nearest takes
    the nearest point's element, with its local coordinates clipped to the cell (counted as a fallback).
    """
    lo = np.asarray(lo, dtype=np.float64)
    threshold = 1e-3 * model.weight.max() if material_threshold is None else material_threshold
    material = np.flatnonzero(model.weight > threshold)
    hosts = model.point_nodes[material]  # (M, 8)
    host_corner = model.rest[hosts[:, 0]]  # corner k = 0 is the cell's low corner
    host_cell = np.floor((host_corner - lo) / h + 0.5).astype(np.int64)
    point_cell = np.clip(np.floor((points - lo) / h).astype(np.int64), host_cell.min(0), host_cell.max(0))
    k = min(neighbours, len(material))
    _, cand = cKDTree(model.points[material]).query(points, k=k)
    cand = cand.reshape(len(points), k)
    same = np.all(host_cell[cand] == point_cell[:, None, :], axis=-1)  # (P, k)
    found = same.any(axis=1)
    choice = np.where(found, cand[np.arange(len(points)), np.argmax(same, axis=1)], cand[:, 0])
    xi = np.clip((points - host_corner[choice]) / h, 0.0, 1.0)
    basis, _ = trilinear_basis(xi, h)
    return hosts[choice].astype(np.int32), basis, int((~found).sum())


def guard_points(sdf, model: QuadratureModel, lo, h: float, depth: int = 2, *, boundary_only: bool = True,
                 material_threshold: float | None = None) -> SurfaceSamples:
    """Corners of every sub-box that may hold boundary material: a feasibility set for convex allowed regions.

    Each kept cell is cut into ``(2^depth)^3`` sub-boxes. A sub-box may hold material if ``sdf`` at its centre is at
    most its half-diagonal (``sdf`` 1-Lipschitz), or if a material quadrature point lies in it. With
    ``boundary_only`` (default), sub-boxes whose centre is deeper than the half-diagonal, entirely interior, are left
    out. That rests on the deformation being injective: the deformed body then lies in the hull of its deformed
    boundary. Injectivity is a P4 item, and a positive local det F is not enough. The trilinear map
    restricted to a sub-box is trilinear in the sub-box's corner positions, so the sub-box's material lies in the
    convex hull of its 8 deformed corners. If every corner lies in a convex allowed region (a half-space, the inside
    of a ball), so does all the material. Corners move linearly along a Newton update, so this holds for every point
    of the step, not only at its ends.

    With per-piece duplication, a sub-box's corners are attached to every piece that has a material quadrature point
    in it; a possibly-material sub-box with none takes the piece of the cell's nearest material point. Returned as
    ``SurfaceSamples`` with zero weights (they carry no energy).
    """
    lo = np.asarray(lo, dtype=np.float64)
    threshold = 1e-3 * model.weight.max() if material_threshold is None else material_threshold
    material = np.flatnonzero(model.weight > threshold)
    hosts = model.point_nodes[material]
    corner = model.rest[hosts[:, 0]]
    m = 1 << depth
    sub = h / m
    _, piece = np.unique(hosts, axis=0, return_inverse=True)
    piece = piece.reshape(-1)
    cell_key, cell_of = np.unique(np.floor((corner - lo) / h + 0.5).astype(np.int64), axis=0, return_inverse=True)
    cell_of = cell_of.reshape(-1)
    s_idx = np.clip(np.floor((model.points[material] - corner) / sub).astype(np.int64), 0, m - 1)
    s_flat = (s_idx[:, 0] * m + s_idx[:, 1]) * m + s_idx[:, 2]
    # (cell, sub-box, piece) triples that hold a material quadrature point
    triples = np.unique(np.stack([cell_of, s_flat, piece], 1), axis=0)
    if boundary_only:
        sub_centre = lo + cell_key[triples[:, 0]] * h + (np.stack(np.unravel_index(triples[:, 1], (m, m, m)), 1) + 0.5) * sub
        depth_phi = np.asarray(sdf(sub_centre), dtype=np.float64)
        triples = triples[depth_phi >= -0.5 * np.sqrt(3.0) * sub * (1 + 1e-9)]
    # possibly-material sub-boxes by the Lipschitz test
    grid = np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3)
    centres = lo + cell_key[:, None, :] * h + (grid[None] + 0.5) * sub  # (C, m^3, 3)
    phi = np.asarray(sdf(centres.reshape(-1, 3)), dtype=np.float64).reshape(len(cell_key), -1)
    reach = 0.5 * np.sqrt(3.0) * sub * (1 + 1e-9)
    maybe = np.argwhere((phi <= reach) & ((phi >= -reach) | (not boundary_only)))  # (K, 2): cell, sub-box
    boxes = m ** 3
    missing = maybe[~np.isin(maybe[:, 0] * boxes + maybe[:, 1], triples[:, 0] * boxes + triples[:, 1])]
    if len(missing):
        # the cell's material point nearest to the sub-box centre gives the piece; grouped by cell, so each cell's
        # points are compared with all of its missing sub-boxes at once
        points_m = model.points[material]
        order = np.argsort(cell_of, kind="stable")
        starts = np.searchsorted(cell_of[order], np.arange(len(cell_key)))
        ends = np.searchsorted(cell_of[order], np.arange(len(cell_key)), side="right")
        missing = missing[np.argsort(missing[:, 0], kind="stable")]
        cells, first = np.unique(missing[:, 0], return_index=True)
        bounds = np.append(first, len(missing))
        extra_piece = np.empty(len(missing), dtype=np.int64)
        for k, c in enumerate(cells.tolist()):
            members = order[starts[c]:ends[c]]
            rows = slice(bounds[k], bounds[k + 1])
            centres_c = lo + cell_key[c] * h + (grid[missing[rows, 1]] + 0.5) * sub  # (r, 3)
            dist = np.sum((points_m[members][None, :, :] - centres_c[:, None, :]) ** 2, axis=2)  # (r, members)
            extra_piece[rows] = piece[members[np.argmin(dist, axis=1)]]
        triples = np.unique(np.concatenate([triples, np.column_stack([missing, extra_piece])]), axis=0)
    # representative hosts (node lists) per piece
    rep = np.zeros(piece.max() + 1, dtype=np.int64)
    rep[piece] = np.arange(len(piece))
    corners8 = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    local = (grid[triples[:, 1]][:, None, :] + corners8[None]) / m  # (T, 8, 3) in [0, 1]^3 of the cell
    nodes = np.repeat(hosts[rep[triples[:, 2]]][:, None, :], 8, axis=1).reshape(-1, 8)
    xi = local.reshape(-1, 3)
    if len(np.unique(model.rest, axis=0)) == len(model.rest):
        # no duplicated nodes: one continuous field, so a corner shared by cells is one guard
        key = cell_key[np.repeat(triples[:, 0], 8)] * m + np.round(xi * m).astype(np.int64)
    else:
        key = np.concatenate([np.round(xi * m).astype(np.int64), np.repeat(triples[:, [0, 2]], 8, axis=0)], 1)
    _, keep = np.unique(key, axis=0, return_index=True)
    xi, nodes = xi[keep], nodes[keep]
    basis, _ = trilinear_basis(xi, h)
    points = np.einsum("pk,pki->pi", basis, model.rest[nodes])
    return SurfaceSamples(points=points, nodes=nodes.astype(np.int32), basis=basis, weight=np.zeros(len(points)))
