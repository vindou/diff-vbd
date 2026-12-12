"""Static equilibrium: VBD as a warm start, Newton-CG to the exact discrete minimiser.

``solve_static`` is the entry point: it runs the problem's own VBD solver at a large time
step, then polishes, and returns the positions with the certificate that they are an
equilibrium. ``polish_problem`` and ``polish_to_equilibrium`` are the second half on its
own. All three minimise whatever constitutive law the material carries.

This module began in ``validation`` (which still re-exports it), and the reasoning below
is written from there; it applies unchanged to any use that needs the equilibrium itself
and not a solver's approximation of it, such as fitting material parameters to it.

**Why polishing is required at all.** A convergence study measures discretisation error,
and that only works if the solve contributes nothing to the measurement. VBD does not
grant that for free: it is a local Gauss-Seidel method, its error on the smoothest modes
decays like ``1 - O(1/N^2)`` per sweep, and on fine meshes the leftover *solver* residual
sits right where the *discretisation* error has fallen to. Measured on this repo: on a
well-conditioned mesh family the per-interval L-infinity order collapsed to 0.09 against
a solver floor, when the error at the true discrete equilibrium was 2.2x lower and still
converging. L2 is more forgiving -- which is exactly how "the study is not
under-converged" once got written down as fact: it was true in L2 and false in
L-infinity, the norm actually under investigation. Fine-level error norms taken from raw
VBD output are measurements of the sweep budget, not of the discretisation.

**What the polish is.** The quasi-static configuration VBD is asked for is the minimiser
of the solver's own static energy

    E(x) = elastic_potential(x) - sum_i m_i a_i . x_i

with the Dirichlet vertices pinned: the inertia term of the step objective carries the
weight ``m / dt^2``, which at the ``dt = 1000`` used throughout the validation suite is
~5e-11 of the elastic scale -- the fixed point of the stepping and the minimiser of E
are the same point to more digits than any norm here resolves. So this module finishes
the job directly: Newton-CG on E over the free vertices, using JAX for the exact
gradient and Hessian-vector products of the very ``elastic_potential`` the solver
defines. Reached in the committed tests: free-vertex gradients of 1e-11 to 1e-14 of the
load scale in 1-5 Newton iterations from a VBD warm start, against ~1e-2 to 1e-4 for a
converged-looking VBD run.

Sharing the energy with the solver is deliberate and is NOT the circularity that
``validation.manufactured`` guards against. The manufactured *load* must come from an
independent statement of the continuum model, or the test could not catch a wrong
discretisation. The polish has the opposite contract: it must find the minimiser of
exactly the discrete functional the solver minimises -- same element energies, same
lumped load -- so that the polished configuration is *the* discrete solution whose
distance to the manufactured field is pure discretisation error. An "independent" energy
here would measure the wrong minimiser.

The gradient this module drives to zero is, at the free vertices, exactly the static
reaction ``solver.reactions.reaction_forces`` reports (elastic gradient minus
``m_i a_i``), so ``gradient_ratio`` is the same equilibrium certificate the rest of the
suite gates on -- just actually small.

Contact is intentionally outside the functional: the convergence cases this exists for
are contact-free, and E above is the whole of ``potential_energy`` only then.
``polish_problem`` refuses a problem with active colliders or contact pairs rather than
silently minimising a truncated energy.

Nothing here is differentiable by tracing: the loop is a Python loop on host floats. The
derivative of the equilibrium with respect to material parameters comes from the
equilibrium condition itself, by implicit differentiation at the returned positions.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.model import MaterialParams, SimulationProblem, SimulationState
from diff_vbd.solver.potential import elastic_potential


@dataclass(frozen=True)
class PolishedEquilibrium:
    """The polished configuration plus the certificate that it is an equilibrium."""

    #: (V, 3) float64 positions; pinned vertices bit-identical to the input.
    position: np.ndarray
    #: max |dE/dx| over the free DOFs at ``position``.
    gradient_infinity: float
    #: max |m_i a_i| over all DOFs -- the same normaliser the residual gates use.
    #: Per-mesh only: it shrinks like h^3 under refinement, so ratios of it are not
    #: comparable across levels.
    load_scale: float
    #: ``gradient_infinity / force_scale``: the equilibrium certificate. Solver-floor
    #: values are ~3e-3; a successful polish sits at 1e-10 to 1e-13.
    gradient_ratio: float
    #: E at ``position`` (elastic minus external work), for cross-pipeline comparison.
    energy: float
    #: Newton iterations actually spent.
    newton_iterations: int
    #: max |polished - initial| over all DOFs: how far the starting point was from the
    #: true equilibrium, i.e. the very contamination the polish removes.
    moved: float
    #: The normaliser of ``gradient_ratio``: ``load_scale`` when there is a load. With no
    #: load (a body held deformed by its Dirichlet data alone) it is the largest elastic
    #: nodal force at the starting configuration, reactions at pinned vertices included,
    #: so that the ratio stays a ratio. If the start carries no force either (to rounding:
    #: nothing is loaded at all), it is the nodal force a unit strain would produce.
    force_scale: float = 1.0
    #: Whether ``gradient_ratio`` reached the target.
    converged: bool = False
    #: Why the loop ended: ``"converged"``; ``"round-off floor"`` (no step lowers the
    #: gradient and it is within rounding of the forces it is a difference of);
    #: ``"line search failed"`` (no step lowers it and it is well above that);
    #: ``"iteration limit"``; or ``"non-finite gradient"`` (at the starting point).
    reason: str = ""


def polish_to_equilibrium(
    rest_positions,
    tets,
    *,
    material: MaterialParams | None = None,
    mu: float | None = None,
    lam: float | None = None,
    mass,
    external_acceleration,
    initial_position,
    free,
    gradient_ratio_target: float = 1.0e-10,
    max_newton_iterations: int = 400,
) -> PolishedEquilibrium:
    """Newton-CG minimisation of the static energy over the free vertices.

    ``material`` is the solver's material object, constitutive law included; only its
    ``density`` is unused, since the load arrives through ``mass``. ``mu`` and ``lam`` are
    the older spelling of a default stable Neo-Hookean material and cannot be combined
    with it.

    ``free`` is a boolean mask, ``(V,)`` for whole-vertex freedom or ``(V, 3)`` per
    component (a roller frees two of three). Pinned slots keep their values from
    ``initial_position`` bit-for-bit -- Dirichlet data is *input* here, so the caller
    bakes it into the start configuration.

    ``external_acceleration`` is ``(3,)`` or per-vertex ``(V, 3)``; the load enters as
    the nodal force ``m_i a_i``, matching the solver's step path exactly.

    Termination: at ``gradient_ratio_target`` (of the force scale: the load scale, or
    without a load an elastic force scale of the start, see ``force_scale``), when no step
    lowers the gradient, or at ``max_newton_iterations``. The call does not raise when it
    stops short: the result says so (``converged``, ``reason``) and always carries the
    achieved ratio -- assert on ``converged`` or ``gradient_ratio``.
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "polish_to_equilibrium needs jax_enable_x64: in float32 the energy "
            "differences near the minimum round to zero long before the gradient "
            "target is reached, and outside pytest the flag is OFF by default -- "
            "float64 inputs are silently truncated with only a warning."
        )

    if (material is None) == (mu is None and lam is None):
        raise ValueError("pass either material or both mu and lam")
    if material is None:
        if mu is None or lam is None:
            raise ValueError("mu and lam must be given together")
        material = MaterialParams(mu=mu, lam=lam, density=1.0)
    material = jax.tree_util.tree_map(
        lambda leaf: jnp.asarray(leaf, dtype=jnp.float64), material
    )

    rest = jnp.asarray(rest_positions, dtype=jnp.float64)
    tets = jnp.asarray(tets, dtype=jnp.int32)
    mass = np.asarray(mass, dtype=np.float64)
    num_vertices = rest.shape[0]

    acceleration = np.broadcast_to(
        np.asarray(external_acceleration, dtype=np.float64), (num_vertices, 3)
    )
    load = mass[:, None] * acceleration
    load_scale = float(np.abs(load).max())

    free = np.asarray(free, dtype=bool)
    if free.ndim == 1:
        free = np.broadcast_to(free[:, None], (num_vertices, 3))
    free_slots = np.flatnonzero(free.ravel())
    if free_slots.size == 0:
        raise ValueError("no free DOFs: everything is pinned, nothing to polish")

    base_flat = jnp.asarray(initial_position, dtype=jnp.float64).ravel()
    load_device = jnp.asarray(load)
    slots_device = jnp.asarray(free_slots, dtype=jnp.int32)

    def objective(params):
        x = base_flat.at[slots_device].set(params).reshape(num_vertices, 3)
        return elastic_potential(material, tets, rest, x) - jnp.sum(load_device * x)

    gradient = jax.jit(jax.grad(objective))
    hessian_vector = jax.jit(
        lambda params, vector: jax.jvp(jax.grad(objective), (params,), (vector,))[1]
    )

    # Newton-CG, hand-rolled for one load-bearing reason: steps are accepted on
    # GRADIENT decrease, never on energy decrease. Near the minimum the energy
    # difference between candidate steps is ~|g|^2/H below E itself, which falls under
    # float64 resolution while the gradient -- the quantity being certified -- still has
    # five orders of magnitude of headroom. Any energy-valued line search (scipy's
    # Newton-CG Wolfe search, trust-region rho tests, VBD's own line search) therefore
    # stalls around 1e-7 of the load scale; measured here, this loop continues to
    # 1e-11 and below on the same problem.
    # The elastic nodal forces at the start, over every DOF (at pinned ones, the reactions),
    # and the forces per unit strain there (from a dilation of 0.1% about the centroid).
    elastic_forces = jax.grad(
        lambda x: elastic_potential(material, tets, rest, x.reshape(num_vertices, 3))
    )
    start = base_flat.reshape(num_vertices, 3)
    dilated = (start + 1.0e-3 * (start - jnp.mean(start, axis=0))).ravel()
    internal = np.asarray(elastic_forces(base_flat))
    per_strain = (np.asarray(elastic_forces(dilated)) - internal) / 1.0e-3
    finite = bool(np.all(np.isfinite(internal)) and np.all(np.isfinite(per_strain)))
    internal_scale = float(np.abs(internal).max()) if finite else 0.0
    unit_scale = float(np.abs(per_strain).max()) if finite else 0.0
    # What a force must exceed to be more than the rounding of the forces it is a difference of.
    resolution = 1.0e3 * np.finfo(np.float64).eps * max(internal_scale, load_scale, unit_scale)
    if load_scale > 0.0:
        force_scale = load_scale
    elif internal_scale > resolution:
        force_scale = internal_scale
    else:
        force_scale = unit_scale if unit_scale > 0.0 else 1.0
    target = gradient_ratio_target * force_scale
    params = base_flat[slots_device]
    grad = gradient(params)
    grad_infinity = float(jnp.abs(grad).max())
    iterations = 0
    reason = "converged" if grad_infinity <= target else "iteration limit"
    if not np.isfinite(grad_infinity):
        reason = "non-finite gradient"  # nothing to iterate on; NaN would also skip the loop
    while np.isfinite(grad_infinity) and grad_infinity > target and iterations < max_newton_iterations:
        # Inexact Newton: the CG tolerance tightens with progress (Dembo-Eisenstat-
        # Steihaug forcing), which keeps early iterations cheap without capping the
        # final accuracy.
        forcing = min(0.5, float(jnp.linalg.norm(grad)) ** 0.5)
        step, _ = jax.scipy.sparse.linalg.cg(
            lambda vector: hessian_vector(params, vector),
            -grad,
            tol=min(1.0e-2, forcing),
            maxiter=1000,
        )
        iterations += 1
        scale, accepted = 1.0, False
        for _ in range(30):  # plain backtracking; full steps once Newton contracts
            trial = params + scale * step
            trial_grad = gradient(trial)
            trial_infinity = float(jnp.abs(trial_grad).max())
            if trial_infinity < grad_infinity:
                params, grad, grad_infinity, accepted = (
                    trial, trial_grad, trial_infinity, True,
                )
                break
            scale *= 0.5
        if not accepted:
            # No step lowers the gradient. At the round-off floor that is the expected end:
            # the gradient is a difference of nodal forces and cannot be resolved below
            # their rounding. Well above it, the Newton direction or the search failed.
            reason = "round-off floor" if grad_infinity <= resolution else "line search failed"
            break
        if grad_infinity <= target:
            reason = "converged"

    final_value = float(objective(params))
    position = np.asarray(
        base_flat.at[slots_device].set(jnp.asarray(params)).reshape(num_vertices, 3)
    )
    return PolishedEquilibrium(
        position=position,
        gradient_infinity=grad_infinity,
        load_scale=load_scale,
        gradient_ratio=grad_infinity / force_scale,
        energy=final_value,
        newton_iterations=iterations,
        moved=float(np.abs(position - np.asarray(initial_position)).max()),
        force_scale=force_scale,
        converged=reason == "converged",
        reason=reason,
    )


def polish_problem(
    problem: SimulationProblem, position, **options
) -> PolishedEquilibrium:
    """Polish a solved state of an assembled problem: the assemble+VBD+polish pipeline.

    Everything -- rest shape, material, lumped masses, per-vertex load, pinned set -- is
    read from the problem the solver actually stepped, so the minimised functional is the
    one whose fixed point the VBD run was approaching. ``position`` is the state to
    polish (typically ``final.position``), which also supplies the Dirichlet values.
    """
    contact = problem.contact
    if bool(np.any(np.asarray(contact.colliders.enabled))) or bool(
        np.any(np.asarray(contact.state.pair_valid))
    ):
        raise ValueError(
            "polish_problem minimises the elastic static energy only; this problem has "
            "active contact, whose barrier terms would be silently dropped from E"
        )
    if problem.boundary_conditions.rigid_region_specs:
        raise ValueError(
            "rigid regions couple vertices; the free-DOF parametrisation here cannot "
            "represent them"
        )
    return polish_to_equilibrium(
        problem.mesh.rest_positions,
        problem.mesh.tets,
        material=problem.material,
        mass=problem.topology.mass,
        external_acceleration=problem.solver.external_acceleration,
        initial_position=position,
        free=~np.asarray(problem.boundary_conditions.dirichlet_component_mask),
        **options,
    )


def solve_static(
    problem: SimulationProblem,
    *,
    initial_position=None,
    warm_start_steps: int = 20,
    static_dt: float = 1000.0,
    solver=None,
    **polish_options,
) -> PolishedEquilibrium:
    """The static equilibrium of ``problem`` under its load and Dirichlet data.

    Two stages. VBD first: ``warm_start_steps`` steps of the problem's own solver from
    ``initial_position`` (the rest shape by default) at zero velocity, with the time step
    replaced by ``static_dt`` so the inertia term is negligible and each step is a
    quasi-static solve. That is the globally robust half. Then ``polish_problem`` takes the
    result to the exact discrete minimiser, which VBD approaches but does not reach.

    The return value carries the certificate: assert on ``converged`` (or on
    ``gradient_ratio``), do not assume convergence; ``reason`` says why the polish stopped.
    ``polish_options`` go to ``polish_to_equilibrium``.

    Dirichlet values are those of the state the warm start ends in. A time-dependent
    Dirichlet expression is therefore evaluated at multiples of ``static_dt``; give a
    problem whose Dirichlet data is the static configuration wanted. With
    ``warm_start_steps=0`` nothing applies the Dirichlet data, so ``initial_position``
    must be given and must already hold it.

    The same limits as ``polish_problem``: no active contact, no rigid regions, and
    ``jax_enable_x64`` on.
    """
    if warm_start_steps < 0:
        raise ValueError("warm_start_steps must be non-negative")
    if warm_start_steps == 0 and initial_position is None:
        raise ValueError(
            "warm_start_steps=0 skips the stage that applies the Dirichlet data; pass an "
            "initial_position that already holds it"
        )
    rest = problem.mesh.rest_positions
    position = rest if initial_position is None else jnp.asarray(initial_position, dtype=rest.dtype)
    if position.shape != rest.shape:
        raise ValueError(f"initial_position must have shape {rest.shape}, got {position.shape}")

    if warm_start_steps > 0:
        from diff_vbd.solver.stepping import simulate

        static_problem = dataclasses.replace(
            problem,
            solver=dataclasses.replace(
                problem.solver, dt=jnp.asarray(static_dt, dtype=problem.solver.dt.dtype)
            ),
        )
        state = SimulationState(
            position=position,
            velocity=jnp.zeros_like(rest),
            time=jnp.zeros((), dtype=rest.dtype),
        )
        final, _ = simulate(
            static_problem,
            state,
            warm_start_steps,
            show_progress=False,
            keep_history=False,
            solver=solver,
        )
        position = final.position
    return polish_problem(problem, np.asarray(position), **polish_options)
