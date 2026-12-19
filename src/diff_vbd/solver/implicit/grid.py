"""Sparse trilinear displacement basis over an SDF body, with cut-cell quadrature.

Cells of a regular grid of spacing ``h`` are kept when they may contain material, and each kept cell keeps all 8 of its
nodes. Every material point then lies in a cell whose basis is complete, which is what gives the hull property used for
certification (``research/implicit-elastodynamics/feasibility.md`` section 1). A cell is classified from the SDF at its
centre against its half-diagonal ``r = sqrt(3) h / 2``. With a Lipschitz-1 SDF, ``phi > r`` means empty and ``phi < -r``
means full.

Quadrature:

- full cells: 2x2x2 Gauss points;
- cut cells: octree subdivision to ``depth`` levels with the same test per sub-cell. Full sub-cells get Gauss points.
  Empty sub-cells get Gauss points weighted ``alpha`` (the finite-cell alpha method: a weak material fills the empty part
  of cut cells; this stabilises small cuts without changing the basis, and keeps the empty part from folding). Cut leaves
  get Gauss points weighted 1 or ``alpha`` by the sign of the SDF at the point.

``alpha`` also weights inertia and gravity in the empty part (``mass_weight``), so the mass matrix is positive definite.
The resulting error is of order ``alpha`` times the empty volume.
"""

import itertools

import numpy as np

from diff_vbd.solver.implicit.model import QuadratureModel

_CORNERS = np.array(list(itertools.product((0, 1), repeat=3)), dtype=np.int64)  # (8, 3), k = 4a + 2b + c
_GAUSS = 0.5 + 0.5 * np.array([-1.0, 1.0]) / np.sqrt(3.0)
_GAUSS3 = np.array(list(itertools.product(_GAUSS, repeat=3)))  # (8, 3) in [0, 1]^3


def _phi(sdf, points: np.ndarray) -> np.ndarray:
    return np.asarray(sdf(points), dtype=np.float64)


def trilinear_basis(xi: np.ndarray, h: float):
    """Values ``(M, 8)`` and material gradients ``(M, 8, 3)`` of the 8 corner hats at local coordinates ``xi`` in [0,1]^3."""
    factors = np.where(_CORNERS[None], xi[:, None, :], 1.0 - xi[:, None, :])  # (M, 8, 3)
    signs = np.where(_CORNERS == 1, 1.0, -1.0)  # (8, 3)
    values = np.prod(factors, axis=-1)
    grads = np.empty(factors.shape)
    for d in range(3):
        others = np.prod(np.delete(factors, d, axis=-1), axis=-1)
        grads[..., d] = signs[None, :, d] * others / h
    return values, grads


def _classify(sdf, lo, h, cell_ijk, sub_lo, size):
    """Quadrature classification of sub-cells: (inside, outside) masks.

    Certain by the Lipschitz test at the centre, or by agreement of the SDF sign at the 8 corners and 8 Gauss points.
    The second test can miss a feature thinner than the sample spacing; that costs quadrature accuracy only, never the
    basis (cells are kept by the conservative test alone).
    """
    base = cell_ijk + sub_lo
    centre = _phi(sdf, lo + (base + 0.5 * size) * h)
    r = np.sqrt(3.0) * 0.5 * size * h
    samples = np.concatenate([_CORNERS.astype(np.float64), _GAUSS3])  # (16, 3)
    pts = lo + (base[:, None, :] + size * samples[None]) * h
    phi = _phi(sdf, pts.reshape(-1, 3)).reshape(-1, samples.shape[0])
    inside = (centre < -r) | np.all(phi <= 0.0, axis=1)
    outside = ~inside & ((centre > r) | np.all(phi > 0.0, axis=1))
    return inside, outside


def build_trilinear(sdf, lo, hi, h: float, *, depth: int = 2, alpha: float = 1e-4, split_pieces: bool = False,
                    piece_samples: int | None = None, stats: dict | None = None) -> QuadratureModel:
    """The trilinear model of the body ``{phi < 0}`` inside the box ``[lo, hi]``, grid origin at ``lo``.

    ``split_pieces``: duplicate the nodes of a cell once per disconnected piece of material in it (virtual-node style,
    see ``_split_pieces``), so that material pieces closer than a cell are not coupled through shared coefficients.
    Pieces are found on a lattice of ``piece_samples`` per cell edge (default ``max(8, 4 * 2**depth)``, a quarter of the
    quadrature sub-cell). Its spacing must stay below half the thinnest wall: a coarser lattice breaks a connected
    sheet into fragments and splits it (a spurious crack). A gap narrower than the spacing is missed instead, which
    leaves the two sides coupled as in the unsplit basis.
    ``stats``, if given, receives counts about the split.
    """
    lo = np.asarray(lo, dtype=np.float64)
    counts = np.ceil((np.asarray(hi, dtype=np.float64) - lo) / h - 1e-9).astype(np.int64)
    ijk = np.stack(np.meshgrid(*[np.arange(c) for c in counts], indexing="ij"), -1).reshape(-1, 3)
    centres = lo + (ijk + 0.5) * h
    phi = _phi(sdf, centres)
    radius = np.sqrt(3.0) * 0.5 * h
    keep = phi <= radius
    cells, phi = ijk[keep], phi[keep]

    corner_ijk = cells[:, None, :] + _CORNERS[None]  # (C, 8, 3)
    node_ijk, inverse = np.unique(corner_ijk.reshape(-1, 3), axis=0, return_inverse=True)
    cell_nodes = inverse.reshape(-1, 8).astype(np.int32)
    rest = lo + node_ijk * h

    # Quadrature points as (cell, local xi, weight, mass weight).
    pts_cell, pts_xi, pts_w, pts_wm = [], [], [], []

    def emit(cell_ids, sub_lo, size, factor):
        """Gauss points of sub-cells (cell_ids, sub_lo (S, 3) local, size local edge), weights scaled by factor (S,)."""
        xi = sub_lo[:, None, :] + size * _GAUSS3[None]  # (S, 8, 3)
        w = np.repeat((factor * (size * h) ** 3 / 8.0)[:, None], 8, axis=1)
        pts_cell.append(np.repeat(cell_ids[:, None], 8, axis=1).reshape(-1))
        pts_xi.append(xi.reshape(-1, 3))
        pts_w.append(w.reshape(-1))
        pts_wm.append(w.reshape(-1))

    cut_ids = np.arange(cells.shape[0])
    sub_lo = np.zeros((cut_ids.size, 3))
    size = 1.0
    for level in range(depth + 1):
        if cut_ids.size == 0:
            break
        if level > 0:  # split every current sub-cell into 8
            size *= 0.5
            cut_ids = np.repeat(cut_ids, 8)
            sub_lo = (sub_lo[:, None, :] + size * _CORNERS[None]).reshape(-1, 3)
        inside, outside = _classify(sdf, lo, h, cells[cut_ids], sub_lo, size)
        emit(cut_ids[inside], sub_lo[inside], size, np.ones(int(inside.sum())))
        emit(cut_ids[outside], sub_lo[outside], size, np.full(int(outside.sum()), alpha))
        cut = ~(inside | outside)
        cut_ids, sub_lo = cut_ids[cut], sub_lo[cut]
    if cut_ids.size:  # leaves still cut at full depth: classify each Gauss point by its own sign
        xi = sub_lo[:, None, :] + size * _GAUSS3[None]
        points = lo + (cells[cut_ids][:, None, :] + xi) * h
        sign_inside = _phi(sdf, points.reshape(-1, 3)) < 0.0
        w = (size * h) ** 3 / 8.0 * np.where(sign_inside, 1.0, alpha)
        pts_cell.append(np.repeat(cut_ids[:, None], 8, axis=1).reshape(-1))
        pts_xi.append(xi.reshape(-1, 3))
        pts_w.append(w)
        pts_wm.append(w)

    cell_of = np.concatenate(pts_cell).astype(np.int64)
    xi = np.concatenate(pts_xi)
    weight, mass_weight = np.concatenate(pts_w), np.concatenate(pts_wm)
    if split_pieces:
        m = piece_samples if piece_samples is not None else max(8, 4 * 2**depth)
        point_nodes, rest, keep_points, info = _split_pieces(sdf, lo, h, cells, cell_nodes, rest, cell_of, xi, m)
        info["piece_samples"] = m
        cell_of, xi, weight, mass_weight = cell_of[keep_points], xi[keep_points], weight[keep_points], \
            mass_weight[keep_points]
        point_nodes = point_nodes[keep_points]
        if stats is not None:
            stats.update(info)
    else:
        point_nodes = cell_nodes[cell_of]
    basis, grad_basis = trilinear_basis(xi, h)
    return QuadratureModel(
        rest=rest,
        point_nodes=point_nodes,
        basis=basis,
        grad_basis=grad_basis,
        weight=weight,
        mass_weight=mass_weight,
        points=lo + (cells[cell_of] + xi) * h,
    )


def _split_pieces(sdf, lo, h, cells, cell_nodes, rest, cell_of, xi, m):
    """Per-piece node duplication on the trilinear grid (the virtual node idea of Molino et al. 2004, on hexahedra).

    1. Material pieces of each kept cell: 6-connected components of the inside samples of an m^3 lattice of sub-cell
       centres (a cell with no inside sample but with material quadrature points counts as one piece, a cell with
       neither is dropped with its alpha points).
    2. Pieces in face-adjacent cells are connected when inside samples on both sides of the shared face touch.
    3. Each (piece, corner) pair is a candidate degree of freedom; pairs at the same grid node are merged when their
       pieces are connected across a face that contains the node (connected components of that graph).
    4. Every quadrature point takes the copies of its piece: the piece of the sample it lies in, or of the nearest
       inside sample (alpha points in the empty part of a cut cell).

    Each piece then has a complete, nonnegative, partition-of-unity trilinear basis of its own, so the hull property
    holds per piece (feasibility.md section 1), and distinct pieces share no coefficient.
    """
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_cells = cells.shape[0]
    s = (np.arange(m) + 0.5) / m
    lattice = np.stack(np.meshgrid(s, s, s, indexing="ij"), -1).reshape(-1, 3)  # (m^3, 3) local
    labels = np.zeros((n_cells, m, m, m), dtype=np.int32)
    n_pieces = np.zeros(n_cells, dtype=np.int64)
    phi_points = _phi(sdf, lo + (cells[cell_of] + xi) * h)
    material_point = phi_points < 0.0
    has_material_points = np.bincount(cell_of[material_point], minlength=n_cells) > 0
    chunk = 4096
    for start in range(0, n_cells, chunk):
        idx = np.arange(start, min(start + chunk, n_cells))
        pts = lo + (cells[idx][:, None, :] + lattice[None]) * h
        inside = (_phi(sdf, pts.reshape(-1, 3)) < 0.0).reshape(-1, m, m, m)
        for j, c in enumerate(idx):
            if inside[j].all():
                labels[c] = 1
                n_pieces[c] = 1
            elif inside[j].any():
                labels[c], n_pieces[c] = ndimage.label(inside[j])
            elif has_material_points[c]:  # material thinner than the lattice: one piece covering the cell
                labels[c] = 1
                n_pieces[c] = 1
    unit_offset = np.concatenate([[0], np.cumsum(n_pieces)])
    n_units = int(unit_offset[-1])

    # face connections between pieces of adjacent cells
    span = cells.max(axis=0) + 2
    dense = -np.ones(tuple(span), dtype=np.int64)
    dense[tuple(cells.T)] = np.arange(n_cells)
    edge_a, edge_b = [], []
    for d in range(3):
        step = np.zeros(3, dtype=np.int64)
        step[d] = 1
        nb = dense[tuple((cells + step).T)]
        pairs = np.flatnonzero(nb >= 0)
        for c in pairs:
            b = nb[c]
            la = np.take(labels[c], m - 1, axis=d)
            lb = np.take(labels[b], 0, axis=d)
            both = (la > 0) & (lb > 0)
            if not both.any():
                continue
            for pa, pb in set(zip(la[both].tolist(), lb[both].tolist())):
                ua, ub = unit_offset[c] + pa - 1, unit_offset[b] + pb - 1
                for k in np.flatnonzero(_CORNERS[:, d] == 1):  # the 4 corners of c on the shared face
                    kb = k - (1 << (2 - d))  # same node seen from b (bit d cleared; k = 4a + 2b + c)
                    edge_a.append(ua * 8 + k)
                    edge_b.append(ub * 8 + kb)
    n_entries = n_units * 8
    graph = coo_matrix((np.ones(len(edge_a)), (np.asarray(edge_a, dtype=np.int64), np.asarray(edge_b, dtype=np.int64))),
                       shape=(n_entries, n_entries))
    _, dof_of_entry = connected_components(graph, directed=False)
    unit_cell = np.repeat(np.arange(n_cells), n_pieces)
    entry_node = cell_nodes[unit_cell].reshape(-1)  # grid node of each entry
    new_rest = np.zeros((int(dof_of_entry.max()) + 1 if n_entries else 0, 3))
    new_rest[dof_of_entry] = rest[entry_node]

    # assign quadrature points to pieces
    keep = n_pieces[cell_of] > 0
    point_unit = np.full(cell_of.size, -1, dtype=np.int64)
    sample = np.minimum((xi * m).astype(np.int64), m - 1)
    order = np.argsort(cell_of, kind="stable")
    bounds = np.searchsorted(cell_of[order], np.arange(n_cells + 1))
    for c in np.flatnonzero(n_pieces > 0):
        pts = order[bounds[c]:bounds[c + 1]]
        if pts.size == 0:
            continue
        lab = labels[c]
        if n_pieces[c] == 1:
            point_unit[pts] = unit_offset[c]
            continue
        nearest = ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
        si = sample[pts]
        ni = nearest[:, si[:, 0], si[:, 1], si[:, 2]]
        point_unit[pts] = unit_offset[c] + lab[ni[0], ni[1], ni[2]] - 1
    point_nodes = np.zeros((cell_of.size, 8), dtype=np.int32)
    ok = point_unit >= 0
    point_nodes[ok] = dof_of_entry[point_unit[ok][:, None] * 8 + np.arange(8)[None]]
    info = dict(cells=int(n_cells), cells_split=int((n_pieces >= 2).sum()), cells_dropped=int((n_pieces == 0).sum()),
                pieces=n_units, nodes_before=int(rest.shape[0]), nodes_after=int(new_rest.shape[0]))
    return point_nodes, new_rest, keep & ok, info


def evaluate_trilinear(model_lo, h: float, rest: np.ndarray, u: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Displacement at material ``points`` of the trilinear field ``u`` on nodes ``rest`` (grid origin ``model_lo``)."""
    lo = np.asarray(model_lo, dtype=np.float64)
    index = {tuple(k): n for n, k in enumerate(np.rint((rest - lo) / h).astype(np.int64))}
    rel = (points - lo) / h
    cell = np.floor(rel).astype(np.int64)
    upper = np.rint((rest.max(axis=0) - lo) / h).astype(np.int64) - 1
    cell = np.minimum(cell, upper)  # points on the far boundary belong to the last cell
    xi = rel - cell
    values, _ = trilinear_basis(xi, h)
    out = np.zeros((points.shape[0], 3))
    for k in range(8):
        nodes = np.array([index[tuple(c)] for c in cell + _CORNERS[k]])
        out += values[:, k : k + 1] * u[nodes]
    return out
