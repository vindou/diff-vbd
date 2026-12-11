"""The derivative of one time step: one implicit rule at the converged state.

A step solves ``P g(x; theta) = 0`` on the free subspace: ``g`` is the gradient of the incremental
potential, ``P`` the contact frame's projector at the converged state, and ``theta`` the material
parameters (``mu`` and ``lam`` per tet) and the previous state (position and velocity). For a loss
``L(x)``:

    adjoint    = (P H P)^+ P dL/dx           one PCG solve with the step's own raw Hessian (pcgb.cu)
    dL/dtheta  = -adjoint^T dg/dtheta        one VJP of the residual, with the adjoint as cotangent

**What is not differentiated.** Nothing flows through the Newton iterations, the PCG iterations,
DAT truncation, the line search, the contact frame or the contact pair set: the pair set and the
frame are those of the converged state and are held fixed. The friction lag is differentiated with
respect to the previous position (``differentiable_lag``).

**When to trust it.** The rule is exact only at a converged state. Measured against finite
differences on the test scenes, the error is 2e-7 or less when the forward
step reached a free-residual ratio of ``GRADIENT_TRUST_STOP_RATIO`` (1e-6), and rises to 1e-6..1e-5
at 1e-4. ``differentiable_step`` refuses a forward step that did not converge, and an adjoint solve
that met bad curvature or ran out of iterations.

**Eager only.** The forward step calls the solver on concrete values (it reads device flags on the
host), so ``differentiable_step`` works under ``jax.grad`` / ``jax.vjp`` but not inside ``jax.jit``.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.newton_mk import coarse, frame
from diff_vbd.solver.newton_mk.kernels import pcg_bsr
from diff_vbd.solver.newton_mk.options import GRADIENT_TRUST_STOP_RATIO
from diff_vbd.solver.newton_mk.solver import SEPARATION_FRACTION, _without_pair_buffers
from diff_vbd.solver.newton_mk.stepping import objective_gradient

#: The adjoint solve's relative residual and iteration cap.
ADJOINT_FORCING = 1.0e-8
ADJOINT_CAP = 3000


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


def make_implicit_gradient(options, adjoint_forcing: float = ADJOINT_FORCING, adjoint_cap: int = ADJOINT_CAP):
    """The jitted rule ``(detected, space, x, mu, lam, previous_position, previous_velocity, cotangent)
    -> ((d_mu, d_lam), (d_previous_position, d_previous_velocity), [adjoint CG iterations, bad curvature])``.

    ``detected`` is the problem with the pair set of the converged position ``x``; ``space`` the
    solver's coarse arrays (its stored inverse is not used: the preconditioner is rebuilt from the
    raw Hessian at ``x``).
    """
    near, probe = options.near_separations, options.probe_separations

    @jax.jit
    def rule(detected, space, x, mu, lam, previous_position, previous_velocity, cotangent):
        dtype = x.dtype
        d_hat = detected.contact.params.d_hat
        query_radius = jnp.asarray(options.query_radius_factor, dtype) * d_hat
        relaxation = jnp.asarray(options.gap_fraction, dtype)
        separation = jnp.asarray(SEPARATION_FRACTION, dtype) * d_hat
        locked = detected.boundary_conditions.dirichlet_component_mask
        dt = detected.solver.dt
        n = x.shape[0]

        def residual(position, mu_, lam_, xp, vp, lag=False):
            material = dataclasses.replace(detected.material, mu=mu_, lam=lam_)
            target = xp + dt * vp + dt**2 * detected.solver.external_acceleration
            return jnp.where(locked, 0.0, objective_gradient(
                dataclasses.replace(detected, material=material), position, target, xp, differentiable_lag=lag))

        g = residual(x, mu, lam, previous_position, previous_velocity)
        contact = frame.contact_frame(detected, x, g, query_radius, relaxation, separation,
                                      near_separations=near, probe_separations=probe)
        free = jnp.logical_not(locked).astype(dtype)
        proj = _projector(contact, n)

        problem_at = dataclasses.replace(detected, material=dataclasses.replace(detected.material, mu=mu, lam=lam))
        vertex, tets, tet, pairs, pair = coarse.hessian_blocks(problem_at, x, previous_position)  # raw Hessian
        inverse = _jacobi_inverse(_diagonal_blocks(vertex, tets, tet, pairs, pair), locked, detected.solver.eps)
        reduced = coarse.galerkin_matrix(space, vertex, tets, tet, pairs, pair, detected.contact.state.pair_valid)
        lower, empty = coarse.factor(reduced)
        solve_space = {**space, "C": lower.T @ lower, "E": empty}
        # Projected, and zero on prescribed components (the blocks are masked there; a cotangent left
        # on them makes the adjoint system singular).
        cot = jnp.einsum("vij,vj->vi", proj, cotangent) * free
        d, info = pcg_bsr(cot, vertex, tets, tet, pairs, pair, proj, inverse, free, solve_space,
                          forcing=adjoint_forcing, max_cg=adjoint_cap)
        adjoint = -d  # (P H P)^+ P cotangent
        _, pull_material = jax.vjp(lambda a, b: residual(x, a, b, previous_position, previous_velocity), mu, lam)
        _, pull_state = jax.vjp(lambda a, b: residual(x, mu, lam, a, b, lag=True), previous_position, previous_velocity)
        return pull_material(-adjoint), pull_state(-adjoint), info

    return rule


def detect_at(solver, problem, carry, x):
    """``problem`` with the mesh pairs of position ``x`` (the converged state's pair set)."""
    if carry.detector is None:
        return _without_pair_buffers(problem)
    radius = solver.options.query_radius_factor * float(problem.contact.params.d_hat)
    return carry.detector(problem, x, jnp.asarray(radius, x.dtype))


def differentiable_step(solver, problem, state, carry=None, *, require_converged: bool = True):
    """One time step as one differentiable function: ``x = step(mu, lam, previous_position, previous_velocity)``.

    ``mu`` and ``lam`` are per-tet arrays shaped like ``problem.material.mu``; the previous state
    defaults are ``state.position`` and ``state.velocity``. Returns the ``jax.custom_vjp`` function;
    its ``.last`` attribute holds the most recent ``StepResult`` and ``.last_adjoint`` the adjoint
    solve's ``(CG iterations, bad curvature)``. With ``require_converged=False`` neither a forward step
    above its threshold nor a failed adjoint solve raises.

    Forward: ``solver.step`` to its stop ratio. Backward: the implicit rule of this module at the
    converged state. See the module docstring for what is not differentiated, the trust tolerance
    (stop ratio 1e-6) and why this is for eager ``jax.grad`` only.
    """
    if solver.options.stop_ratio > GRADIENT_TRUST_STOP_RATIO:
        raise ValueError(
            f"differentiable_step: solver.newton_mk.stop_ratio is {solver.options.stop_ratio:g}; the implicit "
            f"gradient is trusted only at {GRADIENT_TRUST_STOP_RATIO:g} or below"
        )
    carry = solver.init_carry(problem, state) if carry is None else carry
    rule = make_implicit_gradient(solver.options)
    material = problem.material

    def setting(mu, lam, previous_position, previous_velocity):
        problem_ = dataclasses.replace(problem, material=dataclasses.replace(material, mu=mu, lam=lam))
        state_ = dataclasses.replace(state, position=previous_position, velocity=previous_velocity)
        return problem_, state_

    def forward(mu, lam, previous_position, previous_velocity):
        nonlocal carry
        problem_, state_ = setting(mu, lam, previous_position, previous_velocity)
        result = solver.step(problem_, state_, carry)
        if result.carry.detector is not carry.detector:  # the pair buffer grew: keep the larger one
            carry = solver.with_detector(carry, result.carry.detector)
        if require_converged and not result.carry.report.converged:
            raise RuntimeError("differentiable_step: the forward step did not converge; its implicit gradient is not valid")
        step.last = result
        return result.state.position

    @jax.custom_vjp
    def step(mu, lam, previous_position, previous_velocity):
        return forward(mu, lam, previous_position, previous_velocity)

    def step_fwd(mu, lam, previous_position, previous_velocity):
        x = forward(mu, lam, previous_position, previous_velocity)
        return x, (x, mu, lam, previous_position, previous_velocity)

    def step_bwd(saved, cotangent):
        x, mu, lam, previous_position, previous_velocity = saved
        problem_, _ = setting(mu, lam, previous_position, previous_velocity)
        detected = detect_at(solver, problem_, carry, x)
        (d_mu, d_lam), (d_position, d_velocity), info = rule(
            detected, carry.space, x, mu, lam, previous_position, previous_velocity, cotangent)
        iterations, bad_curvature = (int(value) for value in np.asarray(info)[:2])
        step.last_adjoint = (iterations, bool(bad_curvature))
        if require_converged and (bad_curvature or iterations >= ADJOINT_CAP):
            raise RuntimeError(
                f"differentiable_step: the adjoint solve did not converge ({iterations} CG iterations of "
                f"{ADJOINT_CAP}, bad curvature: {bool(bad_curvature)}); its gradient is not valid")
        return d_mu, d_lam, d_position, d_velocity

    step.defvjp(step_fwd, step_bwd)
    step.last = None
    step.last_adjoint = None  # (CG iterations, bad curvature) of the most recent backward pass
    return step
