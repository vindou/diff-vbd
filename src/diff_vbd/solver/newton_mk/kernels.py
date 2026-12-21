"""JAX bindings of the CUDA kernels the solver calls outside the megakernel.

``detect_pairs`` (detect.cu), ``elastic_blocks`` (elastic.cu) and ``pair_blocks`` (pair.cu). The
megakernel includes the same device code; these stand-alone calls serve the per-step detection that
fixes the pair set, the coarse rebuild and the step gradient. None of them carries a derivative:
their inputs are cut from the tape, and the step's one derivative rule is ``gradient.py``.
"""

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.newton_mk.laws import checked_record, law_dims
from diff_vbd.solver.newton_mk.library import register


def next_power_of_two(n: int) -> int:
    size = 64
    while size < n:
        size *= 2
    return size


def detect_pairs(positions, surface_vertices, triangles, edges, band, capacity: int, table: int | None = None):
    """GPU broad + narrow phase: ``(pair_vertices, pair_type, pair_valid, found, min_sq)``.

    Same pair set as ``detect_contact_pairs`` (order differs). The outputs are integer and carry no
    gradient; ``found`` may exceed ``capacity`` (overflow, checked by the caller) and ``min_sq`` is
    the smallest squared distance among found pairs, for the already-intersecting check.
    Jittable; ``capacity`` and ``table`` are static.
    """
    register("detect", "Detect", "newton_mk_detect")
    nt, ne = int(triangles.shape[0]), int(edges.shape[0])
    table = table or next_power_of_two(2 * max(nt, ne, 1))
    positions = jnp.asarray(positions, jnp.float64)
    corners = positions[triangles]
    centroid = corners.mean(axis=1)
    triangle_radius = jnp.max(jnp.linalg.norm(corners - centroid[:, None], axis=-1), initial=0.0)
    edge_radius = jnp.max(jnp.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=-1), initial=0.0) / 2.0
    band = jnp.maximum(jnp.asarray(band, jnp.float64), 1.0e-12)
    params = jax.lax.stop_gradient(jnp.stack([band, band + triangle_radius, band + 2.0 * edge_radius]))
    shapes = (
        jax.ShapeDtypeStruct((capacity, 4), jnp.int32),
        jax.ShapeDtypeStruct((capacity,), jnp.int32),
        jax.ShapeDtypeStruct((capacity,), jnp.bool_),
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.float64),
        jax.ShapeDtypeStruct((4 + 2 * table + nt + ne,), jnp.int32),
        jax.ShapeDtypeStruct((3 * (nt + ne),), jnp.int64),
        jax.ShapeDtypeStruct((4 * (nt + ne),), jnp.float64),
    )
    out = jax.ffi.ffi_call("newton_mk_detect", shapes)(
        jax.lax.stop_gradient(positions),
        jnp.asarray(surface_vertices, jnp.int32),
        jnp.asarray(triangles, jnp.int32),
        jnp.asarray(edges, jnp.int32),
        params,
        table=np.int64(table),
    )
    return out[0], out[1], out[2], out[3][0], out[4][0]


def elastic_blocks(x, rest, tets, mu, lam, free, law=None, record=None):
    """Per-tet elastic energy, gradient and masked 12x12 blocks in one kernel.

    ``law`` is ``material.law`` (``None``: stable Neo-Hookean); ``record`` its ``laws.law_record``
    when the caller already holds it.

    Returns ``(gradient (V,3), blocks (T,4,4,3,3), energy (T,))``. ``mu`` and ``lam`` broadcast
    to one value per tet; ``free`` is the (V,3) 0/1 mask of unprescribed components, applied
    to the blocks as the JAX Hessian does (the gradient is unmasked). Not differentiated:
    the blocks reach the adjoint only through the linear solve, whose VJP is checked there.
    """
    if tets.shape[1] == 10:
        return _quadratic_elastic_blocks(x, rest, tets, mu, lam, free, law)
    register("elastic", "Elastic", "newton_mk_elastic")
    nt = tets.shape[0]
    mu = jnp.broadcast_to(jnp.asarray(mu, jnp.float64), (nt,))
    lam = jnp.broadcast_to(jnp.asarray(lam, jnp.float64), (nt,))
    record = checked_record(law, record)
    kind, law_n0, law_n1 = law_dims(law)
    grad, blocks, energy = jax.ffi.ffi_call(
        "newton_mk_elastic",
        (
            jax.ShapeDtypeStruct(x.shape, jnp.float64),
            jax.ShapeDtypeStruct((nt, 144), jnp.float64),
            jax.ShapeDtypeStruct((nt,), jnp.float64),
        ),
    )(x, rest, tets.astype(jnp.int32), mu, lam, jax.lax.stop_gradient(record), free.astype(jnp.float64),
      law_kind=np.int32(kind), law_n0=np.int32(law_n0), law_n1=np.int32(law_n1))
    return grad, blocks.reshape(nt, 4, 4, 3, 3), energy


def _quadratic_elastic_blocks(x, rest, tets, mu, lam, free, law):
    """``elastic_blocks`` for quadratic tets, in JAX: ``(gradient (V,3), blocks (T,10,10,3,3), energy (T,))``.

    The megakernel has its own quadratic element (elastic.cu, ``tet10_*``) for the Newton loop.
    This serves what is not on that loop: the coarse rebuild and the linearization behind the
    tangent and the adjoint. It differentiates the same ``materials.tet10_energy`` the JAX
    potential uses, so the two cannot disagree; the megakernel's blocks are checked against it.
    """
    from diff_vbd.model import MaterialParams
    from diff_vbd.solver.materials import tet10_energy

    if law is not None:
        raise NotImplementedError("newton_mk: quadratic tets take the stable Neo-Hookean law only")
    nt = tets.shape[0]
    f64 = jnp.float64
    mu = jnp.broadcast_to(jnp.asarray(mu, f64), (nt,))
    lam = jnp.broadcast_to(jnp.asarray(lam, f64), (nt,))
    density = jnp.asarray(1.0, f64)

    def one(element_x, element_rest, m, l):
        energy = lambda q: tet10_energy(MaterialParams(mu=m, lam=l, density=density), element_rest, q)  # noqa: E731
        return energy(element_x), jax.grad(energy)(element_x), jax.hessian(energy)(element_x)

    energy, gradient, hessian = jax.vmap(one)(x[tets].astype(f64), rest[tets].astype(f64), mu, lam)
    mask = free.astype(f64)[tets]  # (T, 10, 3)
    blocks = jnp.transpose(hessian, (0, 1, 3, 2, 4)) * mask[:, :, None, :, None] * mask[:, None, :, None, :]
    total = jnp.zeros(x.shape, f64).at[tets].add(gradient)
    return total, blocks, energy


def as_linear_blocks(tets, tet, slots):
    """Element blocks of any node count in the layout the block-sparse kernels read.

    ``pcgb.cu`` and ``galerkin.cu`` sum element blocks into the block-sparse matrix as a flat
    list: block ``t`` goes to ``slots[t]``, sixteen to a "tet", and the connectivity is only
    counted. Blocks of quadratic elements (a hundred to an element) are therefore passed as that
    flat list, padded with zero blocks to a multiple of sixteen. Linear tets pass through.
    Returns ``(tets (T', 4), blocks (T', 4, 4, 3, 3), slots (T', 16))``.
    """
    if tets.shape[1] == 4:
        return tets, tet, slots
    count = tet.shape[0] * tet.shape[1] * tet.shape[2]
    padding = -count % 16
    blocks = jnp.concatenate([tet.reshape(count, 3, 3), jnp.zeros((padding, 3, 3), tet.dtype)])
    flat = jnp.concatenate([jnp.reshape(slots, (count,)), jnp.zeros((padding,), slots.dtype)])
    groups = (count + padding) // 16
    return jnp.zeros((groups, 4), tets.dtype), blocks.reshape(groups, 4, 4, 3, 3), flat.reshape(groups, 16)


def pair_params(problem):
    """``[kappa, d_hat, mu, eps_v, dt, use_barrier, use_cubic, enabled]`` as float64, for ``pair_blocks``."""
    p = problem.contact.params
    return jnp.stack([jnp.asarray(v, jnp.float64) for v in (
        p.kappa, p.d_hat, p.friction_mu, p.eps_v, problem.solver.dt, p.use_barrier, p.use_cubic, p.enabled)])


def pair_blocks(x, previous, rest, pairs, types, valid, free, params, gn=None):
    """Per-pair barrier + lagged friction energy, gradient and masked 12x12 blocks in one kernel.

    Returns ``(gradient (V,3), blocks (P,4,4,3,3), energy (P,))``, matching the JAX Hessian's
    pair blocks (masked by ``free`` and ``valid``) and the gradient of the summed pair energies.
    The pair set is not differentiated; the blocks reach the adjoint only through the linear solve.
    With ``gn`` (a traced boolean scalar; ``PairGn``) the barrier part of each
    block is its Gauss-Newton part where ``gn`` is true, as the JAX Gauss-Newton blocks; energy and gradient
    are unchanged.
    """
    n = pairs.shape[0]
    shapes = (
        jax.ShapeDtypeStruct(x.shape, jnp.float64),
        jax.ShapeDtypeStruct((n, 144), jnp.float64),
        jax.ShapeDtypeStruct((n,), jnp.float64),
    )
    args = (x, previous, rest, pairs.astype(jnp.int32), types.astype(jnp.int32), valid.astype(jnp.bool_),
            free.astype(jnp.float64), params)
    if gn is None:
        register("pair", "Pair", "newton_mk_pair")
        grad, blocks, energy = jax.ffi.ffi_call("newton_mk_pair", shapes)(*args)
    else:
        register("pair", "PairGn", "newton_mk_pair_gn")
        flag = jnp.reshape(jnp.asarray(gn, jnp.float64), (1,))
        grad, blocks, energy = jax.ffi.ffi_call("newton_mk_pair_gn", shapes)(*args, flag)
    return grad, blocks.reshape(n, 4, 4, 3, 3), energy


def pcg_bsr(g, vertex, tets, tet, pairs, pair, proj, jinv, free, space, *, forcing: float, max_cg: int):
    """Projected, preconditioned CG in one kernel (pcgb.cu): ``(d (V,3), [iterations, bad curvature])``, d ~ -A^-1 g.

    A is the sum of the blocks (vertex and tet blocks assembled into block-sparse rows in the kernel,
    pairs element by element), projected by ``proj``; the preconditioner is block-Jacobi (``jinv``)
    plus the coarse correction with ``space``'s inverse. Double precision. This is the adjoint solve
    of the step gradient; inputs are not differentiated.
    """
    register("pcgb", "PcgBsr", "newton_mk_pcg_bsr")
    tets, tet, slots = as_linear_blocks(tets, tet, space["Bs"])  # quadratic elements: repacked
    n, m = g.shape[0], space["C"].shape[0]
    f64, i32 = jnp.float64, jnp.int32
    shapes = (
        jax.ShapeDtypeStruct((n, 3), f64),
        jax.ShapeDtypeStruct((2,), i32),
        jax.ShapeDtypeStruct((5 * 3 * n + 2 * max(m, 1) + 16 + 9 * space["Bc"].shape[0],), f64),
    )
    out = jax.ffi.ffi_call("newton_mk_pcg_bsr", shapes)(
        g.astype(f64), vertex.reshape(n, 9).astype(f64), tets.astype(i32), tet.reshape(-1, 144).astype(f64),
        pairs.astype(i32), pair.reshape(-1, 144).astype(f64), proj.reshape(n, 9).astype(f64),
        jinv.reshape(n, 9).astype(f64), free.astype(f64), space["Wn"].astype(i32), space["Wv"].astype(f64),
        space["C"].astype(f64), space["E"].astype(i32),
        space["Br"].astype(i32), space["Bc"].astype(i32), slots.astype(i32), space["Bd"].astype(i32),
        jnp.reshape(jnp.asarray(max_cg, i32), (1,)),
        space["Rn"].astype(i32), space["Rv"].astype(i32), space["Rw"].astype(f64),
        forcing=np.float64(forcing), max_cg=np.int32(max_cg),
    )
    return out[0], out[1]
