"""The linear system of a converged step, assembled once and solved for any right-hand side.

A step solves ``P g(x; theta) = 0`` on the free subspace: ``g`` is the gradient of the incremental
potential and ``P`` the contact frame's projector at the converged state. Its derivative in either
direction needs the same operator, ``(P H P)^+``, with ``H`` the raw Hessian of the incremental
potential at ``x``:

    adjoint (``gradient``)   (P H P)^+ P dL/dx        one solve per loss
    tangent (``tangent``)    (P H P)^+ P (-dg/dtheta . dtheta)     one solve per direction

``make_linearize`` assembles the operator and its two-level preconditioner; ``solve`` applies it
(``pcgb.cu``). Nothing here is differentiated: the pair set and the contact frame are those of the
converged state and are held fixed.
"""

import functools

import jax
import jax.numpy as jnp

from diff_vbd.solver.newton_mk import coarse, frame
from diff_vbd.solver.newton_mk.kernels import pcg_bsr
from diff_vbd.solver.newton_mk.solver import SEPARATION_FRACTION


def _diagonal_blocks(vertex, tets, tet, pairs, pair):
    out = vertex.at[tets].add(jnp.einsum("eaaij->eaij", tet))
    if pairs.shape[0]:
        out = out.at[pairs].add(jnp.einsum("eaaij->eaij", pair))
    return out


def _jacobi_inverse(diagonal, locked, eps):
    """PSD-clamped inverse of each vertex's diagonal block; identity on prescribed components."""
    free = jnp.logical_not(locked).astype(diagonal.dtype)
    blocks = free[:, :, None] * diagonal * free[:, None, :] + jax.vmap(jnp.diag)(1.0 - free)
    values, vectors = jnp.linalg.eigh(blocks)
    return jnp.einsum("vik,vk,vjk->vij", vectors, 1.0 / jnp.maximum(values, eps), vectors)


def _projector(contact, n):
    """The contact frame's projection as per-vertex 3x3 matrices ``(V, 3, 3)``."""
    eye = jnp.eye(3)
    return jnp.stack([contact.project(jnp.broadcast_to(eye[k], (n, 3))) for k in range(3)], axis=-1)


@functools.lru_cache(maxsize=8)
def make_linearize(options):
    """The jitted ``(detected, space, x, residual, previous_position) -> linearization``.

    ``detected`` is the problem with the pair set of the converged position ``x`` and the material
    the step was solved with; ``space`` the solver's coarse arrays (its stored inverse is not used:
    the preconditioner is rebuilt from the raw Hessian at ``x``); ``residual`` the gradient of the
    incremental potential at ``x`` with prescribed components zeroed, which the contact frame is
    read from. The result is a dict of arrays for ``solve``. Cached by ``options``.
    """
    near, probe = options.near_separations, options.probe_separations

    @jax.jit
    def linearize(detected, space, x, residual, previous_position):
        dtype = x.dtype
        d_hat = detected.contact.params.d_hat
        query_radius = jnp.asarray(options.query_radius_factor, dtype) * d_hat
        relaxation = jnp.asarray(options.gap_fraction, dtype)
        separation = jnp.asarray(SEPARATION_FRACTION, dtype) * d_hat
        locked = detected.boundary_conditions.dirichlet_component_mask
        n = x.shape[0]

        contact = frame.contact_frame(detected, x, residual, query_radius, relaxation, separation,
                                      near_separations=near, probe_separations=probe)
        free = jnp.logical_not(locked).astype(dtype)
        proj = _projector(contact, n)

        vertex, tets, tet, pairs, pair = coarse.hessian_blocks(detected, x, previous_position)  # raw Hessian
        inverse = _jacobi_inverse(_diagonal_blocks(vertex, tets, tet, pairs, pair), locked, detected.solver.eps)
        reduced = coarse.galerkin_matrix(space, vertex, tets, tet, pairs, pair, detected.contact.state.pair_valid)
        lower, empty = coarse.factor(reduced)
        return {
            "vertex": vertex, "tets": tets, "tet": tet, "pairs": pairs, "pair": pair,
            "proj": proj, "inverse": inverse, "free": free,
            "space": {**space, "C": lower.T @ lower, "E": empty},
        }

    return linearize


def solve(linearization, rhs, *, forcing: float, max_cg: int):
    """``((P H P)^+ P rhs, [CG iterations, bad curvature])`` for a ``(V, 3)`` right-hand side.

    ``rhs`` is projected, and zeroed on prescribed components (the blocks are masked there; a
    right-hand side left on them makes the system singular). ``pcg_bsr`` follows the Newton
    direction convention and returns about ``-A^-1 g``; the sign is undone here, so this is the
    plain solve. Traceable: call it inside ``jax.jit``.
    """
    lin = linearization
    projected = jnp.einsum("vij,vj->vi", lin["proj"], rhs) * lin["free"]
    d, info = pcg_bsr(projected, lin["vertex"], lin["tets"], lin["tet"], lin["pairs"], lin["pair"],
                      lin["proj"], lin["inverse"], lin["free"], lin["space"], forcing=forcing, max_cg=max_cg)
    return -d, info
