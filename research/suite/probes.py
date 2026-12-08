"""Experiments that are not solver traces: the cost profile (E7) and the mean-flow bound (O5).

``profile`` times each component of an iteration on one scene and reports it as a ratio
to one gradient evaluation. Those ratios are the gradient-evaluation-equivalent (GE)
weights ``collect`` charges with. They are JAX-on-GPU timings of unoptimised code: good
enough to compare methods inside this testbed, not a prediction of CUDA costs.

``meanflow`` asks how long a stride a *local* network could take in one pass. From a
recorded state it integrates the preconditioned gradient flow ``dx/dt = -P grad G(x)``
finely to several horizons ``T``, which gives the true average velocity
``u_T = (x(T) - x(0)) / T`` -- the quantity a MeanFlow-style network would be trained to
output. It then fits ``u_T`` with the best element of ``span{(P H)^j P g, j = 0..k}``:
every linear map that reads only a k-ring neighbourhood of the preconditioned gradient
lies in a space like this one, so the fit error at ring size ``k`` bounds what a network
with ``k`` rounds of message passing can represent at that stride, and the energy the
fitted step removes says what the stride would buy.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.setup.boundary_conditions import evaluate_dirichlet_targets
from diff_vbd.solver.contact import dat
from diff_vbd.solver.nedo.solver import (
    QUERY_RADIUS_FACTOR,
    _objective_gradient,
    adaptive_initial_guess,
    detect_contact_set,
    host_contact,
    initial_carry,
    propose_update,
)
from diff_vbd.solver.potential import variational_energy
from diff_vbd.solver.stepping import predict_inertial_target
from research.suite import trace
from research.suite.classical import _apply, jacobi_inverse


def step_setup(problem, state, previous_velocity):
    """The quantities ``trace.run_step`` computes before its first iteration."""
    dtype = state.position.dtype
    device = trace._device(problem, dtype)
    prescribed, _ = evaluate_dirichlet_targets(problem.boundary_conditions, float(state.time), float(problem.solver.dt))
    locked = problem.boundary_conditions.dirichlet_component_mask
    target = predict_inertial_target(problem, state)
    detected = detect_contact_set(
        problem, state.position, QUERY_RADIUS_FACTOR * float(problem.contact.params.d_hat), host=host_contact(problem)
    )
    guess = jnp.where(locked, prescribed, adaptive_initial_guess(problem, state, previous_velocity))

    def gradient(position):
        return jnp.where(locked, 0.0, _objective_gradient(detected, position, target, state.position))

    def energy(position):
        return variational_energy(detected, position, target, state.position)

    def hvp(position, vector):
        return jax.jvp(gradient, (position,), (jnp.where(locked, 0.0, vector),))[1]

    env = trace._Env(
        energy=energy, gradient=gradient, hvp=hvp, locked=locked, problem=detected, target=target,
        step_start=state.position, relaxation=device["relaxation"], separation=device["separation"],
    )
    return env, guess, detected, device


def _time(function, *arguments, repeats: int = 20):
    """Median seconds of a jitted call, after one warm-up."""
    jax.block_until_ready(function(*arguments))
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        jax.block_until_ready(function(*arguments))
        samples.append(time.perf_counter() - started)
    return float(np.median(samples))


def profile(scene, networks: dict, repeats: int = 20) -> dict:
    """Seconds per call of each component at ``scene``'s start, and ratios to a gradient.

    ``networks`` maps a label to a network; each is timed for one forward pass through
    ``propose_update`` (features, network, scale).
    """
    problem, state = scene.problem, scene.state
    env, guess, detected, device = step_setup(problem, state, state.velocity)
    x = guess
    g = env.gradient(x)
    seconds = {}
    seconds["gradient"] = _time(jax.jit(env.gradient), x, repeats=repeats)
    seconds["energy"] = _time(jax.jit(env.energy), x, repeats=repeats)
    seconds["hvp"] = _time(jax.jit(env.hvp), x, g, repeats=repeats)
    seconds["block"] = _time(jax.jit(lambda position, vector: _apply(jacobi_inverse(env, position), vector)), x, g, repeats=repeats)
    seconds["truncation"] = _time(
        jax.jit(
            lambda displacement: dat.truncate_displacement(
                detected.contact.params, detected.contact.colliders, detected.contact.state, state.position,
                displacement, device["query_radius"], device["relaxation"], device["separation"],
            )[0]
        ),
        x - state.position,
        repeats=repeats,
    )
    for label, network in networks.items():
        carry = initial_carry(problem, state, network.history_length)
        seconds[f"network:{label}"] = _time(
            jax.jit(lambda gradient, net=network, c=carry: propose_update(net, c.graph, gradient, c)[0]), g, repeats=repeats
        )
    started = time.perf_counter()
    for _ in range(3):
        detect_contact_set(problem, state.position, QUERY_RADIUS_FACTOR * float(problem.contact.params.d_hat), host=host_contact(problem))
    seconds["detection"] = (time.perf_counter() - started) / 3.0
    return {
        "scene": scene.spec.id,
        "vertices": scene.num_vertices,
        "seconds": seconds,
        "ge": {name: value / seconds["gradient"] for name, value in seconds.items()},
    }


def meanflow(scene, reference, steps, horizons=(1, 2, 4, 8, 16, 32, 64), rings=(0, 1, 2, 4, 8), euler: float = 0.2):
    """Rows of the mean-flow bound for ``scene`` at the recorded timesteps ``steps``."""
    problem = scene.problem
    max_ring = max(rings)
    rows = []

    for step in steps:
        state = reference.state(step, scene.state)
        previous = reference.state(step - 1, scene.state).velocity if step > 0 else state.velocity
        env, x0, _detected, _device = step_setup(problem, state, previous)
        inverse = jacobi_inverse(env, x0)
        g0 = env.gradient(x0)
        e0 = float(env.energy(x0))
        gap = e0 - float(reference.energy_min[step])
        if not gap > 0.0:
            continue

        flow = jax.jit(lambda position: position - euler * _apply(inverse, env.gradient(position)))
        # Krylov-like basis: b_0 = -P g, b_{j+1} = P H b_j, all at x0.
        power = jax.jit(lambda vector: _apply(inverse, env.hvp(x0, vector)))
        basis = [-_apply(inverse, g0)]
        for _ in range(max_ring):
            basis.append(power(basis[-1]))
        basis = np.stack([np.asarray(b).reshape(-1) for b in basis])
        scale = np.linalg.norm(basis, axis=1, keepdims=True)
        basis = basis / np.where(scale > 0.0, scale, 1.0)

        position, time_now = x0, 0.0
        for horizon in sorted(horizons):
            while time_now < horizon - 1e-9:
                position = flow(position)
                time_now += euler
            if not bool(jnp.all(jnp.isfinite(position))):
                break
            velocity = (np.asarray(position) - np.asarray(x0)).reshape(-1) / horizon
            norm = float(np.linalg.norm(velocity))
            removed_true = (e0 - float(env.energy(position))) / gap
            for ring in rings:
                columns = basis[: ring + 1].T
                coefficients, *_ = np.linalg.lstsq(columns, velocity, rcond=None)
                fitted = columns @ coefficients
                stepped = x0 + jnp.asarray((horizon * fitted).reshape(np.asarray(x0).shape), dtype=x0.dtype)
                rows.append(
                    {
                        "scene": scene.spec.id,
                        "step": int(step),
                        "horizon": float(horizon),
                        "ring": int(ring),
                        "fit_error": float(np.linalg.norm(velocity - fitted) / max(norm, 1e-300)),
                        "energy_removed_fit": (e0 - float(env.energy(stepped))) / gap,
                        "energy_removed_flow": removed_true,
                    }
                )
    return rows


def flowgate(
    scene, reference, steps, mode: str = "smooth", cells: int = 0,
    horizons=(1, 2, 4, 8, 16, 32, 64), rings=(0, 1, 2, 4, 8), euler: float = 0.2,
):
    """The mean-flow bound again, in the regimes that matter after the two-level results.

    ``mode`` is the flow a stride network would be taught:

    * ``"smooth"``: ``dx/dt = -P grad G``, no truncation (what ``meanflow`` measures);
    * ``"frozen"``: every Euler step is truncated from the timestep's start with the
      contact set detected there, as inside one solver iteration without re-detection;
    * ``"live"``: the same, but the contact set is re-detected and the truncation anchor
      moved to the current position once per unit of flow time.

    With ``cells > 0`` one coarse-grid Newton step (``coarse``) is taken first, so the flow
    and the fits see only the error the coarse grid leaves.

    Per horizon it records what the flow itself reaches; per ring also the stride fitted
    in ``span{(P H)^j P g}`` (what a linear map reading ``ring`` rings can output) and the
    energy-optimal element of the same span under the quadratic model at the start (what
    ``ring + 1`` iterations of a Krylov method could reach with the same information). Fitted and optimal strides are
    truncated in the contact modes, as a solver would apply them.
    """
    from diff_vbd.solver.nedo.solver import _truncate_from_anchor
    from research.suite import coarse

    if mode not in ("smooth", "frozen", "live"):
        raise ValueError(f"unknown mode {mode!r}")
    problem = scene.problem
    max_ring = max(rings)
    host = host_contact(problem)
    radius = QUERY_RADIUS_FACTOR * float(problem.contact.params.d_hat)
    rows = []

    for step in steps:
        state = reference.state(step, scene.state)
        previous = reference.state(step - 1, scene.state).velocity if step > 0 else state.velocity
        env, guess, detected, device = step_setup(problem, state, previous)
        locked, target, step_start = env.locked, env.target, state.position
        contact = mode != "smooth"

        def clip(position, contact_set=detected, anchor=step_start):
            if not contact:
                return position
            return _truncate_from_anchor(contact_set, anchor, position, **device)[0]

        def measure(position, contact_set=detected):
            _, energy, free = trace.residual_and_energy(contact_set, position, target, step_start, device)
            return float(energy), float(free)

        x0 = clip(guess)
        inverse = jacobi_inverse(env, x0)
        if cells:
            weights = jnp.asarray(coarse.body_grid_weights(problem, cells), dtype=x0.dtype)
            reduced = coarse.setup(env, x0, weights)
            x0 = clip(x0 - coarse.apply(weights, reduced, env.gradient(x0), locked))
        g0 = env.gradient(x0)
        e0, free0 = measure(x0)
        _, free_guess = measure(clip(guess))
        gap = e0 - float(reference.energy_min[step])
        if not (gap > 1.0e-9 * max(abs(e0), 1.0e-30) and free0 > 0.0):
            continue

        @jax.jit
        def flow(contact_set, anchor, position):
            gradient = jnp.where(locked, 0.0, _objective_gradient(contact_set, position, target, step_start))
            moved = position - euler * _apply(inverse, gradient)
            if not contact:
                return moved
            return _truncate_from_anchor(contact_set, anchor, moved, **device)[0]

        power = jax.jit(lambda vector: _apply(inverse, env.hvp(x0, vector)))
        directions = [-_apply(inverse, g0)]
        for _ in range(max_ring):
            directions.append(power(directions[-1]))
        basis = np.stack([np.asarray(b).reshape(-1) for b in directions])
        scale = np.linalg.norm(basis, axis=1, keepdims=True)
        basis = basis / np.where(scale > 0.0, scale, 1.0)

        # Energy-optimal element of each span under the quadratic model at x0, with
        # directions of negligible curvature dropped.
        products = np.stack([np.asarray(env.hvp(x0, jnp.asarray(b.reshape(np.asarray(x0).shape), dtype=x0.dtype))).reshape(-1) for b in basis])
        slope = basis @ np.asarray(g0).reshape(-1)
        optimal = {}
        for ring in rings:
            reduced = basis[: ring + 1] @ products[: ring + 1].T
            values, vectors = np.linalg.eigh(0.5 * (reduced + reduced.T))
            usable = values > 1.0e-10 * max(values.max(), 0.0)
            coefficients = -(vectors[:, usable] / values[usable]) @ (vectors[:, usable].T @ slope[: ring + 1])
            update = jnp.asarray((coefficients @ basis[: ring + 1]).reshape(np.asarray(x0).shape), dtype=x0.dtype)
            energy, free = measure(clip(x0 + update))
            optimal[ring] = ((e0 - energy) / gap, free / free0)

        position, time_now, current, anchor, units = x0, 0.0, detected, step_start, 0
        for horizon in sorted(horizons):
            while time_now < horizon - 1e-9:
                position = flow(current, anchor, position)
                time_now += euler
                if mode == "live" and time_now >= units + 1 - 1e-9:
                    units += 1
                    anchor = position
                    current = detect_contact_set(problem, position, radius, host=host)
            if not bool(jnp.all(jnp.isfinite(position))):
                break
            velocity = (np.asarray(position) - np.asarray(x0)).reshape(-1) / horizon
            norm = float(np.linalg.norm(velocity))
            energy_flow, free_flow = measure(position, current)
            for ring in rings:
                columns = basis[: ring + 1].T
                coefficients, *_ = np.linalg.lstsq(columns, velocity, rcond=None)
                fitted = columns @ coefficients
                stepped = clip(x0 + jnp.asarray((horizon * fitted).reshape(np.asarray(x0).shape), dtype=x0.dtype))
                energy_fit, free_fit = measure(stepped)
                rows.append(
                    {
                        "scene": scene.spec.id,
                        "step": int(step),
                        "mode": mode,
                        "cells": int(cells),
                        "horizon": float(horizon),
                        "ring": int(ring),
                        "start_ratio": free0 / max(free_guess, 1e-300),
                        "fit_error": float(np.linalg.norm(velocity - fitted) / max(norm, 1e-300)),
                        "energy_removed_flow": (e0 - energy_flow) / gap,
                        "ratio_flow": free_flow / free0,
                        "energy_removed_fit": (e0 - energy_fit) / gap,
                        "ratio_fit": free_fit / free0,
                        "energy_removed_span": optimal[ring][0],
                        "ratio_span": optimal[ring][1],
                    }
                )
    return rows
