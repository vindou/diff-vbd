"""Per-piece coarse spaces of the trilinear basis, for a geometric multigrid preconditioner (opt-in, experimental).

The fine space is the trilinear basis of ``grid.build_trilinear`` at spacing ``h``. With ``split_pieces`` it holds one
copy of a cell's nodes per disconnected piece of material. A coarse space at ``factor * h`` must keep that splitting:
a coarse dof must never couple two pieces that the fine space keeps apart.

The construction (``research/implicit-elastodynamics/log.md`` iterations 222–224):

- fine elements are the distinct ``point_nodes`` rows, each lying in one fine cell;
- inside each coarse cell, the fine elements connected through shared fine nodes form components;
- every (component, coarse corner) pair is a candidate coarse node. Two candidates at the same coarse grid node are one
  coarse node when their components share a fine node (transitively). Unconnected pieces therefore never share one;
- the prolongation P maps coarse to fine nodes. Its row for fine node i is the coarse trilinear basis at i's rest
  position, taken in the component of an element containing i. Every element containing i lies in the same component
  of the same coarse cell, since those elements share node i and the coarse cell is fixed by i's position. The
  exception is a node on a coarse cell face, where elements from two coarse cells meet. There the trilinear weights on
  the face are the same from either side, and the face corners are merged nodes.

At ``factor`` 2 on a gyroid this space reproduces the node and element counts of the model built directly at ``2 h``
(iteration 222). ``match_coarse_model`` gives the node map to that model, so the coarse operator can be assembled from
its quadrature (rediscretisation) instead of the Galerkin product ``P^T H P``. In iteration 224 both preconditioned to
within one PCG iteration of each other at the solver's tolerance.
"""

import dataclasses
import itertools
import os

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from diff_vbd.solver.implicit.model import QuadratureModel

_CORNERS = np.array(list(itertools.product((0, 1), repeat=3)), dtype=np.int64)  # (8, 3)

#: the 4h correction by the explicit inverse of A_4 (one dense matvec) instead of two triangular solves with its
#: Cholesky factor, which were 77 % of a V-cycle (iteration 229). DIFF_VBD_IMPLICIT_MG_TRSV=1 restores the solves.
EXPLICIT_INVERSE = os.environ.get("DIFF_VBD_IMPLICIT_MG_TRSV", "0") == "0"
# transfers as padded-row gathers instead of segment_sum scatters (iteration 232)
GATHER_TRANSFER = os.environ.get("DIFF_VBD_IMPLICIT_MG_GATHER", "0") == "1"
# 3 = fine, 2h, dense 4h (default); 4 = fine, 2h, block-sparse 4h with smoothing, dense 8h (iteration 233)
LEVELS = int(os.environ.get("DIFF_VBD_IMPLICIT_MG_LEVELS", "3"))
#: opt-in (iteration 237): the explicit 4h inverse formed and stored in float32 (Cholesky and solve against the
#: identity in float32; float64 if the float32 factor is not finite). The consumer GPU's float64 rate is 1/64 of its
#: float32 rate (the float64 inverse is ~50 ms of the 59 ms setup at h = 1/32), and the float32 matrix (24 MB at
#: h = 1/32) fits the L2 of the fused V-cycle. A preconditioner needs SPD, not accuracy: the result is symmetrised.
INV32 = os.environ.get("DIFF_VBD_IMPLICIT_MG_INV32", "0") != "0"
#: opt-in (iteration 237): the restricted contact Hessians of the 2h operator by the CUDA kernel tri_ccontact (only
#: samples within a collider band scatter) instead of a vmapped jax.hessian over every sample and a dense
#: (S, kc, kc, 3, 3) scatter
CCONTACT = os.environ.get("DIFF_VBD_IMPLICIT_MG_CCONTACT", "0") != "0"


def _ell(rows, cols, vals, nrows):
    """Padded rows (ELL) of a COO matrix: out[i] = sum_k w[i, k] * x[idx[i, k]]."""
    order = np.lexsort((cols, rows))
    rows, cols, vals = np.asarray(rows)[order], np.asarray(cols)[order], np.asarray(vals)[order]
    counts = np.bincount(rows, minlength=nrows)
    width = max(int(counts.max()), 1)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    k = np.arange(rows.size) - start[rows]
    idx = np.zeros((nrows, width), np.int32)
    w = np.zeros((nrows, width))
    idx[rows, k], w[rows, k] = cols, vals
    return idx, w


@dataclasses.dataclass(frozen=True)
class CoarseSpace:
    prolongation: sp.csr_matrix  #: (N, Nc) scalar coarse-to-fine weights, rows sum to 1
    rest: np.ndarray  #: (Nc, 3) coarse node reference positions (grid nodes of spacing factor * h)
    grid: np.ndarray  #: (Nc, 3) integer coarse grid index of each coarse node
    element_component: np.ndarray  #: (E,) component of each fine element
    component_cell: np.ndarray  #: (C, 3) coarse cell of each component
    component_nodes: np.ndarray  #: (C, 8) coarse node at each corner of each component, -1 where unused

    @property
    def num_nodes(self) -> int:
        return int(self.rest.shape[0])


def _elements(model: QuadratureModel):
    rows, of = np.unique(np.asarray(model.point_nodes), axis=0, return_inverse=True)
    return rows, of.reshape(-1)


def coarse_space(model: QuadratureModel, lo, h: float, factor: int = 2) -> CoarseSpace:
    """The per-piece trilinear space at ``factor * h`` over the fine model of spacing ``h``, grid origin ``lo``."""
    lo = np.asarray(lo, float)
    rest = np.asarray(model.rest, float)
    n = rest.shape[0]
    rows, _ = _elements(model)
    e, k = rows.shape
    # fine cell of each element: its nodes span [cell, cell + 1] in grid units
    cell = np.rint((rest[rows].min(axis=1) - lo) / h).astype(np.int64)
    ccell = np.floor_divide(cell, factor)
    span = int(ccell.max()) + 2
    ckey = (ccell[:, 0] * span + ccell[:, 1]) * span + ccell[:, 2]
    inc = sp.csr_matrix((np.ones(e * k), (np.repeat(np.arange(e), k), rows.ravel())), shape=(e, n))
    adj = (inc @ inc.T).tocoo()
    same = ckey[adj.row] == ckey[adj.col]
    ncomp, comp = connected_components(sp.csr_matrix((np.ones(int(same.sum())), (adj.row[same], adj.col[same])),
                                                     shape=(e, e)), directed=False)
    comp_cell = np.zeros((ncomp, 3), np.int64)
    comp_cell[comp] = ccell
    cand = (comp_cell[:, None, :] + _CORNERS[None]).reshape(-1, 3)  # candidate a * 8 + j
    gspan = span + 1
    gkey = (cand[:, 0] * gspan + cand[:, 1]) * gspan + cand[:, 2]
    # components sharing a fine node; merge their candidates at equal grid nodes
    cnodes = sp.csr_matrix((np.ones(e * k), (np.repeat(comp, k), rows.ravel())), shape=(ncomp, n))
    share = sp.triu(cnodes @ cnodes.T, k=1).tocoo()
    a, b = share.row.astype(np.int64), share.col.astype(np.int64)
    ka = gkey.reshape(ncomp, 8)[a]  # (pairs, 8)
    kb = gkey.reshape(ncomp, 8)[b]
    hit = ka[:, :, None] == kb[:, None, :]  # (pairs, 8, 8)
    p_idx, j_idx, l_idx = np.nonzero(hit)
    src, dst = a[p_idx] * 8 + j_idx, b[p_idx] * 8 + l_idx
    ncand = ncomp * 8
    nc, cand_node = connected_components(sp.csr_matrix((np.ones(src.size), (src, dst)), shape=(ncand, ncand)),
                                         directed=False)
    # coarse nodes used by some fine node with a nonzero weight
    node_elem = np.full(n, -1)
    node_elem[rows.ravel()] = np.repeat(np.arange(e), k)
    if (node_elem < 0).any():
        raise ValueError("every fine node must belong to an element")
    xi = (rest - lo) / (factor * h) - ccell[node_elem]  # local coordinates in the element's coarse cell, [0, 1]^3
    w = np.prod(np.where(_CORNERS[None] == 1, xi[:, None, :], 1.0 - xi[:, None, :]), axis=2)  # (N, 8)
    col = cand_node[comp[node_elem][:, None] * 8 + np.arange(8)[None]]
    keep = np.abs(w) > 1e-14
    used, col_c = np.unique(col[keep], return_inverse=True)
    p = sp.csr_matrix((w[keep], (np.nonzero(keep)[0], col_c)), shape=(n, used.size))
    remap = np.full(nc, -1)
    remap[used] = np.arange(used.size)
    comp_nodes = remap[cand_node.reshape(ncomp, 8)]
    grid = np.zeros((used.size, 3), np.int64)
    live = remap[cand_node] >= 0
    grid[remap[cand_node[live]]] = cand[live]
    return CoarseSpace(prolongation=p, rest=lo + factor * h * grid, grid=grid, element_component=comp,
                       component_cell=comp_cell, component_nodes=comp_nodes)


def nested_transfer(fine_to_mid: sp.csr_matrix, fine_to_coarse: sp.csr_matrix, tol: float = 1e-10) -> sp.csr_matrix:
    """The transfer T with ``fine_to_mid @ T = fine_to_coarse``, by least squares; raises if the spaces do not nest."""
    import scipy.sparse.linalg as spla

    g = (fine_to_mid.T @ fine_to_mid).tocsc()
    t = sp.csr_matrix(spla.splu(g).solve((fine_to_mid.T @ fine_to_coarse).toarray()))
    t.data[np.abs(t.data) < 1e-12] = 0.0
    t.eliminate_zeros()
    err = abs(fine_to_mid @ t - fine_to_coarse).max() if t.nnz else 0.0
    if err > tol:
        raise ValueError(f"coarse spaces do not nest (residual {err:.2e})")
    return t


def match_coarse_model(model: QuadratureModel, space: CoarseSpace, coarse: QuadratureModel, lo, h_coarse: float):
    """``map[i]``: the coarse-space node of node i of ``coarse`` (a model built directly at ``h_coarse``).

    Each element of ``coarse`` is assigned the component holding most of the fine quadrature points nearest to its own
    points, and its corners are matched by grid index. Raises unless the map is a bijection onto the coarse space.
    Returns ``(map, mixed)``, with ``mixed`` the number of elements whose points did not vote unanimously.
    """
    lo = np.asarray(lo, float)
    _, fine_of = _elements(model)
    point_comp = space.element_component[fine_of]
    _, near = cKDTree(np.asarray(model.points)).query(np.asarray(coarse.points))
    crows, cof = _elements(coarse)
    votes = sp.csr_matrix((np.ones(cof.size), (cof, point_comp[near])),
                          shape=(crows.shape[0], space.component_cell.shape[0]))
    owner = np.asarray(votes.argmax(axis=1)).ravel()
    mixed = int(np.sum(votes.max(axis=1).toarray().ravel() != np.asarray(votes.sum(axis=1)).ravel()))
    crest = np.asarray(coarse.rest, float)
    ijk = np.rint((crest[crows] - lo) / h_coarse).astype(np.int64) - space.component_cell[owner][:, None, :]
    if ijk.min() < 0 or ijk.max() > 1:
        raise ValueError("a coarse element does not lie in its assigned coarse cell")
    corner = (ijk[..., 0] * 4 + ijk[..., 1] * 2 + ijk[..., 2])
    target = space.component_nodes[owner[:, None], corner]
    mapping = np.full(coarse.num_nodes, -1)
    for col in range(crows.shape[1]):
        prev = mapping[crows[:, col]]
        clash = (prev >= 0) & (prev != target[:, col])
        if clash.any():
            raise ValueError("conflicting node assignments between the coarse model and the coarse space")
        mapping[crows[:, col]] = target[:, col]
    if (mapping < 0).any() or np.unique(mapping).size != space.num_nodes or coarse.num_nodes != space.num_nodes:
        raise ValueError("the coarse model's nodes do not map one to one onto the coarse space")
    return mapping, mixed


# --- device V-cycle (iteration 226, opt-in: DIFF_VBD_IMPLICIT_MG=1 and DeviceProblem.enable_multigrid) -------------


def _slot_lookup(rowptr: np.ndarray, cols: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Block slot of each pair (a, b) in a CSR block pattern; raises when a pair is missing."""
    rowptr, cols = np.asarray(rowptr, np.int64), np.asarray(cols, np.int64)
    n = rowptr.size - 1
    span = int(max(n, cols.max() + 1))
    keys = np.repeat(np.arange(n), np.diff(rowptr)) * span + cols
    order = np.argsort(keys, kind="stable")
    want = (np.asarray(a, np.int64) * span + np.asarray(b, np.int64)).ravel()
    pos = np.searchsorted(keys[order], want)
    pos = np.minimum(pos, keys.size - 1)
    if not np.array_equal(keys[order][pos], want):
        raise ValueError("a coarse contact pair is missing from the coarse block pattern")
    return order[pos].reshape(np.shape(a))


def _galerkin_scatter(row_of_slot, cols, t_csr):
    """Entries of the Galerkin product T^T A T over a block pattern: (I, J, slot of A, weight) per contribution."""
    t_csr = t_csr.tocsr()
    ga, gb, gs, gw = [], [], [], []
    for slot, (a_i, b_i) in enumerate(zip(row_of_slot, cols)):
        ia = t_csr.indices[t_csr.indptr[a_i]:t_csr.indptr[a_i + 1]]
        wa = t_csr.data[t_csr.indptr[a_i]:t_csr.indptr[a_i + 1]]
        ib = t_csr.indices[t_csr.indptr[b_i]:t_csr.indptr[b_i + 1]]
        wb = t_csr.data[t_csr.indptr[b_i]:t_csr.indptr[b_i + 1]]
        ga.append(np.repeat(ia, ib.size)); gb.append(np.tile(ib, ia.size))
        gs.append(np.full(ia.size * ib.size, slot)); gw.append(np.outer(wa, wb).ravel())
    return np.concatenate(ga), np.concatenate(gb), np.concatenate(gs), np.concatenate(gw)


def make_device_vcycle(fine, coarse_model: QuadratureModel, lo, h: float, material, gravity, dt, contact,
                       omega: float = 0.6):
    """A three-level V(1,1) preconditioner on the device for the fine ``GpuOperator`` ``fine``.

    - Level 2h: ``coarse_model`` (built directly at 2h) assembled at the restricted deformation, plus the fine
      per-sample contact Hessians restricted with the coarse basis at each sample (rediscretisation, iteration 224).
    - Level 4h: the Galerkin product of the 2h operator with the nested 2h -> 4h transfer, factored densely.
    - Smoothers: damped block-Jacobi (``omega``) with the fine solver's blocks, and with the 2h operator's blocks.

    Returns ``(setup, apply)``: ``setup(u, up)`` gives the per-Newton-iteration data, ``apply(data, vals, dinv, r)``
    one V-cycle on a residual ``r`` of shape (n, 3). Fixed nodes are not supported (raises).
    """
    import jax
    import jax.numpy as jnp

    from diff_vbd.solver.implicit import contact as contact_lib
    from diff_vbd.solver.implicit.gpu import GpuOperator

    levels = LEVELS  # read once: setup and apply are traced later
    if float(np.min(np.asarray(fine.free))) < 1.0:
        raise NotImplementedError("the multigrid preconditioner does not support fixed nodes yet")
    s2 = coarse_space(_fine_model_of(fine), lo, h, 2)
    s4 = coarse_space(_fine_model_of(fine), lo, h, 4)
    t24 = nested_transfer(s2.prolongation, s4.prolongation).tocoo()
    mapping, _ = match_coarse_model(_fine_model_of(fine), s2, coarse_model, lo, 2 * h)
    n, n2, n4 = fine.n, s2.num_nodes, s4.num_nodes
    # the coarse operator works in the coarse model's node order: p maps coarse-model nodes to fine nodes
    inv = np.empty(n2, np.int64)
    inv[mapping] = np.arange(n2)
    p = s2.prolongation.tocoo()
    p_rows, p_cols, p_vals = p.row, inv[p.col], p.data
    t_rows, t_cols, t_vals = inv[t24.row], t24.col, t24.data
    cop = GpuOperator(coarse_model, material, gravity, fixed=np.zeros(n2, bool), dt=dt)
    rowptr2, cols2 = np.asarray(cop.layout.rowptr), np.asarray(cop.layout.cols)
    # coarse basis at each contact sample: sum_k basis_k P[node_k, :]
    smp = contact.samples
    sn, sb = np.asarray(smp.nodes), np.asarray(smp.basis)
    S, K = sn.shape
    ssp = sp.csr_matrix((sb.ravel(), (np.repeat(np.arange(S), K), sn.ravel())), shape=(S, n))
    pc = sp.csr_matrix((p_vals, (p_rows, p_cols)), shape=(n, n2))
    sc_ = (ssp @ pc).tocsr()
    sc_.data[np.abs(sc_.data) < 1e-14] = 0.0
    sc_.eliminate_zeros()
    kc = int(np.diff(sc_.indptr).max())
    cn = np.zeros((S, kc), np.int64)
    cb = np.zeros((S, kc))
    for s in range(S):
        lo_, hi_ = sc_.indptr[s], sc_.indptr[s + 1]
        cn[s, :hi_ - lo_], cb[s, :hi_ - lo_] = sc_.indices[lo_:hi_], sc_.data[lo_:hi_]
        cn[s, hi_ - lo_:] = cn[s, 0]
    cslots = _slot_lookup(rowptr2, cols2, np.repeat(cn[:, :, None], kc, 2), np.repeat(cn[:, None, :], kc, 1))
    # 4h Galerkin: A4[I, J] += T[a, I] T[b, J] A2[slot(a, b)]
    t_csr = sp.csr_matrix((t_vals, (t_rows, t_cols)), shape=(n2, n4))
    row_of_slot = np.repeat(np.arange(n2), np.diff(rowptr2))
    gI_, gJ_, gslot_, gw_ = _galerkin_scatter(row_of_slot, cols2, t_csr)
    gI, gJ = jnp.asarray(gI_, jnp.int32), jnp.asarray(gJ_, jnp.int32)
    gslot, gw = jnp.asarray(gslot_, jnp.int32), jnp.asarray(gw_)
    if levels == 4:
        # 4h kept block-sparse (smoothed by block-Jacobi), 8h Galerkin from it, factored densely (iteration 233)
        keys4, slot4_ = np.unique(gI_.astype(np.int64) * n4 + gJ_, return_inverse=True)
        r4, c4 = (keys4 // n4).astype(np.int64), (keys4 % n4).astype(np.int64)
        nnz4 = keys4.size
        diag4 = np.searchsorted(keys4, np.arange(n4) * n4 + np.arange(n4))
        if not np.array_equal(keys4[diag4], np.arange(n4) * (n4 + 1)):
            raise ValueError("a 4h diagonal block is missing")
        s8 = coarse_space(_fine_model_of(fine), lo, h, 8)
        t48 = nested_transfer(s4.prolongation, s8.prolongation).tocsr()
        n8 = s8.num_nodes
        hI_, hJ_, hslot_, hw_ = _galerkin_scatter(r4, c4, t48)
        t48c = t48.tocoo()
        e48 = [tuple(jnp.asarray(a) for a in _ell(r_, c_, v_, m_)) for r_, c_, v_, m_ in (
            (t48c.row, t48c.col, t48c.data, n4), (t48c.col, t48c.row, t48c.data, n8))]
        slot4, r4d, c4d, diag4d = (jnp.asarray(a, jnp.int32) for a in (slot4_, r4, c4, diag4))
        hI, hJ, hslot, hw = jnp.asarray(hI_, jnp.int32), jnp.asarray(hJ_, jnp.int32), jnp.asarray(hslot_, jnp.int32), \
            jnp.asarray(hw_)
    dev = jnp.asarray
    p_r, p_c, p_v = dev(p_rows, jnp.int32), dev(p_cols, jnp.int32), dev(p_vals)
    t_r, t_c, t_v = dev(t_rows, jnp.int32), dev(t_cols, jnp.int32), dev(t_vals)
    psum = jax.ops.segment_sum(p_v, p_c, num_segments=n2)
    cn_d, cb_d, cslots_d = dev(cn, jnp.int32), dev(cb), dev(cslots.reshape(-1), jnp.int32)
    _, c_hessians, _ = contact_lib.make_functions(contact, dt)
    cdev = contact.device()
    jac = lambda vals_: jax.ffi.ffi_call("tri_jacobi", jax.ShapeDtypeStruct((n2, 9), jnp.float64))(
        vals_, cop.diag, cop.free)

    if GATHER_TRANSFER:
        ells = [tuple(dev(a) for a in _ell(r_, c_, v_, m_)) for r_, c_, v_, m_ in (
            (p_rows, p_cols, p_vals, n), (p_cols, p_rows, p_vals, n2),
            (t_rows, t_cols, t_vals, n2), (t_cols, t_rows, t_vals, n4))]
        gather = lambda e, x: jnp.einsum("ik,ikj->ij", e[1], x[e[0]])
        prolong, restrict, prolong4, restrict4 = (lambda x, e=e: gather(e, x) for e in ells)
    else:
        def prolong(y):  # (n2, 3) -> (n, 3)
            return jax.ops.segment_sum(p_v[:, None] * y[p_c], p_r, num_segments=n)

        def restrict(x):  # (n, 3) -> (n2, 3)
            return jax.ops.segment_sum(p_v[:, None] * x[p_r], p_c, num_segments=n2)

        def prolong4(y):
            return jax.ops.segment_sum(t_v[:, None] * y[t_c], t_r, num_segments=n2)

        def restrict4(x):
            return jax.ops.segment_sum(t_v[:, None] * x[t_r], t_c, num_segments=n4)

    def stage_2h(u, up):
        """The 2h operator at the restricted deformation, plus the restricted contact Hessians."""
        uc = restrict(u) / psum[:, None]
        _, _, vals2 = cop.assemble_raw(uc, uc, 2)
        if CCONTACT:
            return jax.ffi.ffi_call("tri_ccontact", jax.ShapeDtypeStruct(vals2.shape, jnp.float64))(
                fine.cprm, fine.col, u, up, fine.snodes, fine.sbasis, fine.spoints, fine.sweight, cb_d, cslots_d, vals2)
        hc = c_hessians(cdev, contact_lib.sample_positions(cdev, u), contact_lib.sample_positions(cdev, up))
        blk = (cb_d[:, :, None] * cb_d[:, None, :])[..., None, None] * hc[:, None, None]  # (S, kc, kc, 3, 3)
        return vals2.at[cslots_d].add(blk.reshape(-1, 9))

    def stage_4h(vals2):
        """The dense, symmetrised 4h Galerkin operator (3 levels)."""
        a4 = jnp.zeros((n4, n4, 3, 3)).at[gI, gJ].add(gw[:, None, None] * vals2[gslot].reshape(-1, 3, 3))
        a4 = a4.transpose(0, 2, 1, 3).reshape(3 * n4, 3 * n4)
        return 0.5 * (a4 + a4.T)

    def stage_inv(a4):
        """What apply uses for the 4h solve: the explicit inverse (float32 with INV32) or the Cholesky factor."""
        if EXPLICIT_INVERSE and INV32:
            def inv64(_):
                return jax.scipy.linalg.cho_solve((jnp.linalg.cholesky(a4), True), jnp.eye(3 * n4)).astype(jnp.float32)

            l32 = jnp.linalg.cholesky(a4.astype(jnp.float32))
            l4 = jax.lax.cond(jnp.all(jnp.isfinite(l32)),
                              lambda _: jax.scipy.linalg.cho_solve((l32, True), jnp.eye(3 * n4, dtype=jnp.float32)),
                              inv64, None)
            l4 = 0.5 * (l4 + l4.T)
            # rows padded to a multiple of 32 floats: aligned float4 rows in the fused kernel (iteration 237)
            pad = (-(3 * n4)) % 32
            return jnp.pad(l4, ((0, 0), (0, pad))) if pad else l4
        l4 = jnp.linalg.cholesky(a4)
        if EXPLICIT_INVERSE:  # one dense matvec per cycle instead of two triangular solves (iteration 230)
            l4 = jax.scipy.linalg.cho_solve((l4, True), jnp.eye(3 * n4))
        return l4

    def setup(u, up):
        vals2 = stage_2h(u, up)
        if levels == 4:
            v4 = jnp.zeros((nnz4, 3, 3)).at[slot4].add(gw[:, None, None] * vals2[gslot].reshape(-1, 3, 3))
            d4 = v4[diag4d]
            jinv4 = jnp.linalg.inv(0.5 * (d4 + d4.transpose(0, 2, 1)))
            a8 = jnp.zeros((n8, n8, 3, 3)).at[hI, hJ].add(hw[:, None, None] * v4[hslot])
            a8 = a8.transpose(0, 2, 1, 3).reshape(3 * n8, 3 * n8)
            l8 = jnp.linalg.cholesky(0.5 * (a8 + a8.T))
            l8 = jax.scipy.linalg.cho_solve((l8, True), jnp.eye(3 * n8))
            return vals2, jac(vals2), (v4, jinv4, l8)
        return vals2, jac(vals2), stage_inv(stage_4h(vals2))

    setup.stages = (stage_2h, stage_4h, stage_inv)  # for benchmarks (3 levels)

    def apply(data, vals, dinv, r):
        vals2, jinv2, l4 = data
        bj = lambda x: jnp.einsum("nij,nj->ni", dinv.reshape(-1, 3, 3), x)
        bj2 = lambda x: jnp.einsum("nij,nj->ni", jinv2.reshape(-1, 3, 3), x)
        hv = lambda x: fine.matvec(vals, x)
        hv2 = lambda x: cop.matvec(vals2, x)

        def solve4(b):
            if EXPLICIT_INVERSE:
                # INV32: float32 product in the JAX cycle (the fused kernel accumulates in double)
                return (l4[:, :3 * n4] @ b.reshape(-1).astype(l4.dtype)).astype(jnp.float64).reshape(-1, 3)
            y = jax.scipy.linalg.solve_triangular(l4, b.reshape(-1), lower=True)
            return jax.scipy.linalg.solve_triangular(l4.T, y, lower=False).reshape(-1, 3)

        if levels == 4:
            v4, jinv4, l8 = l4
            hv4 = lambda x: jax.ops.segment_sum(jnp.einsum("sij,sj->si", v4, x[c4d]), r4d, num_segments=n4)
            bj4 = lambda x: jnp.einsum("nij,nj->ni", jinv4, x)
            g = lambda e, x: jnp.einsum("ik,ikj->ij", e[1], x[e[0]])

            def solve4(b):
                y = omega * bj4(b)
                y = y + g(e48[0], (l8 @ g(e48[1], b - hv4(y)).reshape(-1)).reshape(-1, 3))
                return y + omega * bj4(b - hv4(y))

        def coarse(rc):
            y = omega * bj2(rc)
            y = y + prolong4(solve4(restrict4(rc - hv2(y))))
            return y + omega * bj2(rc - hv2(y))

        x = omega * bj(r)
        x = x + prolong(coarse(restrict(r - hv(x))))
        return x + omega * bj(r - hv(x))

    setup.coarse_op = cop  # for benchmarks
    if levels == 3 and EXPLICIT_INVERSE:
        # the fused CUDA V-cycle (tri_pcgp_mg, iteration 236): the transfers as padded rows and the 2h pattern
        fells = [tuple(dev(a) for a in _ell(r_, c_, v_, m_)) for r_, c_, v_, m_ in (
            (p_rows, p_cols, p_vals, n), (p_cols, p_rows, p_vals, n2),
            (t_rows, t_cols, t_vals, n2), (t_cols, t_rows, t_vals, n4))]
        rp2, cl2 = dev(rowptr2, jnp.int32), dev(cols2, jnp.int32)

        def fused_args(data):
            """Inputs of tri_pcgp_mg after the fine ones: vals2, rowptr2, cols2, jinv2, P, P^T, T, T^T, A4^-1."""
            vals2, jinv2, l4 = data
            if l4.dtype == jnp.float32:
                return (vals2, rp2, cl2, jinv2, *[a for e in fells for a in e], jnp.zeros((0,)), l4)
            return (vals2, rp2, cl2, jinv2, *[a for e in fells for a in e], l4, jnp.zeros((0,), jnp.float32))

        apply.fused_args = fused_args
        apply.omega = float(omega)
        apply.sizes = (n, n2, n4)
    return setup, apply


def _fine_model_of(op):
    """The fine QuadratureModel a GpuOperator was built from (kept by ``enable_multigrid``)."""
    return op._mg_model
