"""The coarse space of the two-level preconditioner, and its rebuild.

One-time set-up on the host (NumPy): a regular grid of trilinear hat functions over each body's rest
bounding box, each vertex's node list, the block-sparse-row pattern of the mesh Hessian and the
restriction entries. ``CoarseSpace`` holds them as device arrays under the names the kernels take.

Per rebuild (``coarse_inverse``): Hessian blocks at the current iterate (JAX collider and inertia
blocks; CUDA element and Gauss-Newton pair blocks), the Galerkin product W^T H W in one CUDA call
(galerkin.cu), and a dense Cholesky factor (cuSOLVER through JAX). The megakernel takes the explicit
inverse and reuses it until the next rebuild. Not differentiated: it only builds a preconditioner.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.contact.friction import collider_friction_energy
from diff_vbd.solver.contact.potential import collider_contact_energy
from diff_vbd.solver.newton_mk.kernels import as_linear_blocks, elastic_blocks, pair_blocks, pair_params
from diff_vbd.solver.newton_mk.library import register
from diff_vbd.solver.newton_mk.stepping import connected_components


def coarse_weights(rest, component, bodies: int, cells: int):
    """Trilinear hat functions of a regular grid over each body's rest bounding box.

    The grid has ``cells`` cells along the body's longest side and cells of the same size
    (at least one) along the others. Returns ``(M, V)``: one row per grid node that
    touches a vertex, a partition of unity on every body.

    Dense: ``M x V`` doubles. This is the definition, kept for tests and small meshes; the solver
    builds the same lists without the dense array (``vertex_nodes``).
    """
    rest, component = np.asarray(rest, dtype=np.float64), np.asarray(component)
    rows = []
    for body in range(bodies):
        inside = component == body
        if not inside.any():
            continue
        low, high = rest[inside].min(axis=0), rest[inside].max(axis=0)
        extent = np.maximum(high - low, 1e-300)
        counts = np.maximum(1, np.round(extent / (extent.max() / cells))).astype(int)
        coordinate = (rest - low) / extent * counts  # in cells
        axes = [
            np.maximum(0.0, 1.0 - np.abs(coordinate[:, axis][None, :] - np.arange(counts[axis] + 1)[:, None]))
            for axis in range(3)
        ]
        weights = np.einsum("iv,jv,kv->ijkv", *axes).reshape(-1, rest.shape[0]) * inside[None, :]
        rows.append(weights[weights.sum(axis=1) > 0.0])
    return np.concatenate(rows)


def vertex_nodes(rest, component, bodies: int, cells: int):
    """``coarse_weights`` as each vertex's own list: ``(nodes (V, K) int32, values (V, K), M)``.

    A vertex touches at most the eight corners of its grid cell, so the lists are built from those
    corners directly: memory and time are linear in the vertex count, where the dense array is
    ``M x V``. Node numbers, ``M`` and the weights are those of ``coarse_weights``. Each list is
    sorted by descending weight (equal weights by node number) and padded to ``K``, the largest
    count of nonzero weights any vertex has, with zero weights on nodes the vertex does not touch,
    so that a vertex's ``K`` nodes are distinct.
    """
    rest, component = np.asarray(rest, dtype=np.float64), np.asarray(component)
    n = rest.shape[0]
    nodes, values = np.zeros((n, 8), dtype=np.int64), np.zeros((n, 8))
    total = 0
    for body in range(bodies):
        inside = np.flatnonzero(component == body)
        if inside.size == 0:
            continue
        points = rest[inside]
        low, high = points.min(axis=0), points.max(axis=0)
        extent = np.maximum(high - low, 1e-300)
        counts = np.maximum(1, np.round(extent / (extent.max() / cells))).astype(np.int64)
        coordinate = (points - low) / extent * counts  # in cells
        base = np.clip(np.floor(coordinate).astype(np.int64), 0, counts - 1)
        flat, weight = np.empty((inside.size, 8), dtype=np.int64), np.empty((inside.size, 8))
        for corner in range(8):
            index = base + np.array([(corner >> 2) & 1, (corner >> 1) & 1, corner & 1])
            hat = np.maximum(0.0, 1.0 - np.abs(coordinate - index))
            weight[:, corner] = hat[:, 0] * hat[:, 1] * hat[:, 2]
            flat[:, corner] = (index[:, 0] * (counts[1] + 1) + index[:, 1]) * (counts[2] + 1) + index[:, 2]
        used = np.unique(flat[weight > 0.0])  # the grid nodes that touch a vertex, in grid order
        nodes[inside] = total + np.minimum(np.searchsorted(used, flat), used.size - 1)
        values[inside] = weight
        total += used.size
    # Descending weight, equal weights by node number.
    by_node = np.argsort(nodes, axis=1, kind="stable")
    nodes, values = np.take_along_axis(nodes, by_node, axis=1), np.take_along_axis(values, by_node, axis=1)
    by_weight = np.argsort(-values, axis=1, kind="stable")
    nodes, values = np.take_along_axis(nodes, by_weight, axis=1), np.take_along_axis(values, by_weight, axis=1)
    count = (values > 0.0).sum(axis=1)
    k = int(max(1, count.max())) if n else 1
    nodes, values = nodes[:, :k].copy(), values[:, :k].copy()
    short = np.flatnonzero(count < k)
    if short.size:
        # Padding: the lowest-numbered nodes the vertex does not touch (2 K candidates always hold
        # enough of them, and there are at least K nodes in all).
        pool = np.arange(min(total, 2 * k))
        touched = ((nodes[short][:, None, :] == pool[None, :, None]) & (values[short][:, None, :] > 0.0)).any(axis=2)
        spare = pool[np.argsort(touched, axis=1, kind="stable")]
        slot = np.arange(k)[None, :] - count[short][:, None]
        padded = nodes[short]
        padded[slot >= 0] = np.take_along_axis(spare, np.maximum(slot, 0), axis=1)[slot >= 0]
        nodes[short] = padded
    return nodes.astype(np.int32), values, total


def body_vertex_nodes(problem, cells: int):
    """``vertex_nodes`` for every body of ``problem``."""
    rest = np.asarray(problem.mesh.rest_positions)
    component = connected_components(problem.mesh.tets, rest.shape[0])
    return vertex_nodes(rest, component, int(component.max()) + 1 if component.size else 0, cells)


def body_grid_weights(problem, cells: int):
    """``coarse_weights`` for every body of ``problem``: ``(M, V)`` as NumPy."""
    rest = np.asarray(problem.mesh.rest_positions)
    component = connected_components(problem.mesh.tets, rest.shape[0])
    return coarse_weights(rest, component, int(component.max()) + 1 if component.size else 0, cells)


def top_nodes(weights):
    """Each vertex's nonzero grid weights as ``(nodes (V, K) int32, values (V, K))``, NumPy."""
    weights = np.asarray(weights)
    k = int(max(1, (weights > 0.0).sum(axis=0).max()))
    nodes = np.argsort(-weights, axis=0)[:k].T
    values = np.take_along_axis(weights.T, nodes, axis=1)
    return nodes.astype(np.int32), values


def bsr_pattern(tets, n):
    """The block-sparse-row pattern of the mesh Hessian, on the host (numpy), for the kernels.

    ``(rowptr (V+1,), cols (nnz,), slots (T, N * N), diag (V,))``, int32, with ``N`` the nodes per
    element (4, or 10 for quadratic tets): row v holds v and its mesh neighbours in increasing
    order; ``slots[e, N a + b]`` is the position of block ``(tets[e, a], tets[e, b])`` and
    ``diag[v]`` that of ``(v, v)``. Fixed by the mesh: built once per scene.
    """
    tets = np.asarray(tets, dtype=np.int64)
    nodes = tets.shape[1]
    rows = np.repeat(tets, nodes, axis=1).reshape(-1)  # (T * N * N,): a varies slowest
    columns = np.tile(tets, (1, nodes)).reshape(-1)
    own = np.arange(n, dtype=np.int64)
    keys = np.concatenate([rows * n + columns, own * n + own])
    unique, inverse = np.unique(keys, return_inverse=True)
    if unique.size >= 2**31:
        raise ValueError("bsr_pattern: more than 2^31 blocks")
    rowptr = np.searchsorted(unique // n, np.arange(n + 1, dtype=np.int64)).astype(np.int32)
    cols = (unique % n).astype(np.int32)
    slots = inverse[: rows.size].reshape(-1, nodes * nodes).astype(np.int32)
    diag = inverse[rows.size:].astype(np.int32)
    return rowptr, cols, slots, diag


def restriction_entries(nodes, values):
    """The coarse restriction as ``(node (E,), vertex (E,), weight (E,))`` sorted by coarse node (numpy).

    ``nodes``/``values`` are the ``(V, K)`` prolongation rows (``top_nodes``); zero weights are
    dropped. ``pcgb.cu`` sums chunks of consecutive entries privately instead of one atomic each.
    """
    nodes, values = np.asarray(nodes), np.asarray(values, dtype=np.float64)
    vertex = np.repeat(np.arange(nodes.shape[0]), nodes.shape[1])
    node, weight = nodes.reshape(-1), values.reshape(-1)
    keep = weight != 0.0
    node, vertex, weight = node[keep], vertex[keep], weight[keep]
    order = np.lexsort((vertex, node))
    return node[order].astype(np.int32), vertex[order].astype(np.int32), weight[order]


def factor(reduced):
    """Cholesky factor of the coarse Hessian, or ``None``-like NaNs if it is not SPD.

    Unknowns with no curvature at all (nodes touching only prescribed components) get a
    unit diagonal so they stay at zero. Returns the *inverse* of the lower factor, L^-1, so
    that an apply solves with two matrix-vector products.
    """
    reduced = 0.5 * (reduced + reduced.T)
    diagonal = jnp.diag(reduced)
    scale = jnp.max(diagonal)
    empty = diagonal <= 1.0e-14 * scale
    # A relative shift of 1e-12 keeps nearly empty nodes (a tiny weight on one vertex) factorable.
    reduced = reduced + jnp.diag(jnp.where(empty, 1.0, 1.0e-12 * scale))
    lower = jnp.linalg.cholesky(reduced)

    def clipped(_):
        # Not positive definite (contact and friction can make the coarse Hessian
        # indefinite; stack of ten at 4 cells): clip the spectrum as
        # a pseudo-inverse does, with a floor instead of dropping, and factor that.
        values, vectors = jnp.linalg.eigh(reduced)
        floor = 1.0e-10 * jnp.maximum(jnp.max(values), 0.0)
        return jnp.linalg.cholesky((vectors * jnp.maximum(values, floor)[None, :]) @ vectors.T)

    lower = jax.lax.cond(jnp.all(jnp.isfinite(lower)), lambda _: lower, clipped, None)
    # Returned as the explicit inverse L^-1 (one triangular solve with m right-hand sides, once per
    # build), so each apply is two dense GEMVs. Two cuSOLVER trsv calls per apply were 71% of the GPU
    # time of a Newton-CG step on the stack of 10: trsv is latency-bound.
    inverse_lower = jax.scipy.linalg.solve_triangular(lower, jnp.eye(lower.shape[0], dtype=lower.dtype), lower=True)
    return inverse_lower, empty


def coarse_space(problem, cells: int, dtype=jnp.float64) -> dict:
    """The solver's fixed arrays for ``problem``, keyed as the kernels name them.

    ``Wn``/``Wv``: each vertex's coarse nodes and weights (largest weight first), the prolongation.
    ``Gn``/``Gv``: the same lists in ascending node order, which galerkin.cu's reduction needs.
    ``Br Bc Bs Bd``: block-sparse-row pattern. ``Rn Rv Rw``: restriction entries sorted by node.
    ``C``/``E``: the coarse inverse and its empty-node mask, zero until the first rebuild.
    The coarse system has ``C.shape[0]`` unknowns, three per grid node.
    """
    n = int(problem.mesh.rest_positions.shape[0])
    nodes, values, count = body_vertex_nodes(problem, cells)
    order = np.argsort(nodes, axis=1, kind="stable")
    rowptr, cols, slots, diag = bsr_pattern(problem.mesh.tets, n)
    rnode, rvert, rw = restriction_entries(nodes, values)
    m = 3 * count
    return dict(
        Wn=jnp.asarray(nodes), Wv=jnp.asarray(values, dtype=dtype),
        Gn=jnp.asarray(np.take_along_axis(nodes, order, axis=1)),
        Gv=jnp.asarray(np.take_along_axis(values, order, axis=1), dtype=dtype),
        Br=jnp.asarray(rowptr), Bc=jnp.asarray(cols), Bs=jnp.asarray(slots), Bd=jnp.asarray(diag),
        Rn=jnp.asarray(rnode), Rv=jnp.asarray(rvert), Rw=jnp.asarray(rw),
        C=jnp.zeros((m, m), dtype=dtype), E=jnp.zeros((m,), bool),
    )


def vertex_blocks(problem, x, step_start, free):
    """Per-vertex ``(V, 3, 3)`` blocks: analytic-collider contact and friction, and inertia (JAX)."""
    params, colliders, dt = problem.contact.params, problem.contact.colliders, problem.solver.dt

    def energy(xv, pv):
        return collider_contact_energy(params, colliders, xv) + collider_friction_energy(params, colliders, xv, pv, dt)

    vertex = jax.vmap(jax.hessian(energy))(x, step_start)
    vertex = vertex + (problem.topology.mass / dt**2)[:, None, None] * jnp.eye(3, dtype=x.dtype)
    return vertex * free[:, :, None] * free[:, None, :]


def hessian_blocks(problem, x, step_start, gn=None, law=None):
    """``(vertex (V,3,3), tets, tet blocks (T,4,4,3,3), pairs, pair blocks (P,4,4,3,3))`` at ``x``.

    Their sum is the Hessian of the incremental potential with rows and columns of prescribed
    components zeroed. ``gn`` (traced boolean): Gauss-Newton barrier part in the pair blocks.
    ``law``: the material law's ``laws.law_record`` when the caller holds it.
    """
    locked = problem.boundary_conditions.dirichlet_component_mask
    free = jnp.logical_not(locked).astype(x.dtype)
    free3 = jnp.broadcast_to(free if free.ndim == x.ndim else free[:, None], x.shape)
    vertex = vertex_blocks(problem, x, step_start, free3)
    tets, material, rest = problem.mesh.tets, problem.material, problem.mesh.rest_positions
    _, tet, _ = elastic_blocks(x, rest, tets, material.mu, material.lam, free3,
                               getattr(material, "law", None), law)
    state = problem.contact.state
    pairs = state.pair_vertices
    if pairs.shape[0]:
        _, pair, _ = pair_blocks(x, step_start, rest, pairs, state.pair_type, state.pair_valid, free3,
                                 pair_params(problem), gn)
    else:
        pair = jnp.zeros((0, 4, 4, 3, 3), x.dtype)
    return vertex, tets, tet, pairs, pair


def _record_count(counts, chunks):
    records = sum(-(-(-(-c // chunk)) // 32) for c, chunk in zip(counts, chunks))
    needed, level = 0, records
    while True:
        needed += level
        if level <= 32:
            return needed
        level = -(-level // 32)


def galerkin_matrix(space, vertex, tets, tet, pairs, pair, valid):
    """W^T H W, ``(3 M, 3 M)``, from the blocks in one CUDA call (galerkin.cu, assembled-row form).

    Vertex and tet blocks are summed into block-sparse rows and each vertex contributes one row
    product; pairs go element by element. Agrees with a JAX scatter to round-off (the summation
    order differs). Not differentiated.
    """
    f64, i32 = jnp.float64, jnp.int32
    nodes, values, count = space["Gn"], space["Gv"], space["C"].shape[0] // 3
    n, k = vertex.shape[0], nodes.shape[1]
    tets, tet, slots = as_linear_blocks(tets, tet, space["Bs"])  # quadratic elements: repacked
    args = jax.lax.stop_gradient((values.astype(f64), vertex.reshape(n, 9).astype(f64),
                                  tet.reshape(-1, 144).astype(f64), pair.reshape(-1, 144).astype(f64)))
    # Elements per thread: about 131,072 chunks per kind. The kernel sizes its reduction records from
    # the same numbers; the work buffer here must hold them.
    counts = (n, pairs.shape[0])
    chunks = tuple(min(max(-(-c // 131072), 1), 64) for c in counts)
    stride = k * k * 9 + k + 1
    work = max(_record_count(counts, chunks), 1) * stride + 9 * space["Bc"].shape[0]
    register("galerkin", "GalerkinBsr", "newton_mk_galerkin_bsr")
    out = jax.ffi.ffi_call(
        "newton_mk_galerkin_bsr",
        (jax.ShapeDtypeStruct((3 * count, 3 * count), f64), jax.ShapeDtypeStruct((work,), f64)),
    )(nodes.astype(i32), args[0], args[1], tets.astype(i32), args[2], pairs.astype(i32), args[3], valid.astype(i32),
      space["Br"].astype(i32), space["Bc"].astype(i32), slots.astype(i32), space["Bd"].astype(i32),
      chunk_vertex=np.int32(chunks[0]), chunk_pair=np.int32(chunks[1]))
    return out[0].astype(vertex.dtype)


@functools.lru_cache(maxsize=1)
def make_coarse_inverse():
    """The jitted rebuild ``(problem, space, x, step_start, law=None) -> (C, E)``.

    ``problem`` carries the pair set to build with. Gauss-Newton pair blocks: the megakernel's
    hybrid switch is on at a step's first Newton pass, which is when the inverse is used first.
    One compiled function serves every carry.
    """

    @jax.jit
    def rebuild(problem, space, x, step_start, law=None):
        vertex, tets, tet, pairs, pair = hessian_blocks(problem, x, step_start, gn=jnp.asarray(True), law=law)
        reduced = galerkin_matrix(space, vertex, tets, tet, pairs, pair, problem.contact.state.pair_valid)
        lower, empty = factor(reduced)
        return lower.T @ lower, empty

    return rebuild
