"""Constraint reaction forces, read off the whole-mesh energies.

A displacement-controlled experiment produces its measurement here. There is no traction
API: an indenter is driven by prescribing depth, a bore by prescribing radial displacement,
and the *load* those prescriptions transmit exists only as the residual of the equilibrium
equations at the driven vertices -- the force the constraint had to supply to hold them
where they are. This module states that residual once, on top of ``potential`` (which
already states the energies once), so the reaction cannot drift away from the energy the
solver actually minimises.

Which terms belong is the entire design question, so it is answered explicitly:

* **elastic** -- yes: the internal force is what the constraint reacts against.
* **contact** -- yes: a driven vertex resting on a collider is held against the barrier
  force too, and both live in ``potential_energy``, so one gradient collects both.
* **external acceleration** -- yes, subtracted: gravity on a clamped vertex is carried by
  the clamp, and a reaction that omitted it would misreport every hanging test by exactly
  the specimen's weight.
* **inertia** -- only on request. The discrete inertia force ``M (x - y) / dt**2`` needs
  the inertial target ``y`` of the step that produced the state, which the end state does
  not carry; and in the quasi-static regime every validation case runs in, it is exactly
  the term that vanishes. Callers doing dynamics pass ``inertial_target`` explicitly --
  and then the external term must NOT be subtracted again, because ``y`` already contains
  ``dt**2 * a_ext`` (see ``vbd.predict_inertial_target``). Taking ``y`` as an argument
  rather than recomputing it also keeps the dependency one-way: this module knows the
  energies, never the solver.

Sign convention: the returned vector is the force the constraint applies **to the body**.
At a free vertex of a converged solve it is the equilibrium residual, so it also doubles
as a convergence diagnostic; the total load on a rigid driver is ``-sum`` of the returned
rows over the driven set (Newton's third law, driver side).
"""

import jax
import jax.numpy as jnp

from diff_vbd.model import SimulationProblem, SimulationState
from diff_vbd.solver.potential import potential_energy

_potential_gradient = jax.jit(jax.grad(potential_energy, argnums=1))


@jax.jit
def _static_reaction(
    problem: SimulationProblem,
    positions: jnp.ndarray,
    previous_position: jnp.ndarray,
) -> jnp.ndarray:
    internal = _potential_gradient(problem, positions, previous_position)
    external = problem.topology.mass[:, None] * problem.solver.external_acceleration
    return internal - external


@jax.jit
def _variational_reaction(
    problem: SimulationProblem,
    positions: jnp.ndarray,
    previous_position: jnp.ndarray,
    inertial_target: jnp.ndarray,
) -> jnp.ndarray:
    internal = _potential_gradient(problem, positions, previous_position)
    inertia = (
        problem.topology.mass[:, None]
        * (positions - inertial_target)
        / problem.solver.dt**2
    )
    # No external subtraction here: the target already carries dt**2 * a_ext, so the
    # inertia term above reduces to exactly -M a_ext in the quasi-static limit. Adding
    # the static form's subtraction on top would double-count every external load.
    return internal + inertia


def reaction_forces(
    problem: SimulationProblem,
    state: SimulationState,
    *,
    previous_position: jnp.ndarray | None = None,
    inertial_target: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return the per-vertex constraint reaction, ``(V, 3)``.

    ``previous_position`` is the friction lag reference (the mesh at the start of the
    step that produced ``state``). It defaults to ``state.position``, which evaluates
    friction at zero slip and therefore reports **zero friction contribution** -- exact
    whenever ``friction_mu == 0``, and the honest default otherwise, since the true slip
    is unknowable from the end state alone. Callers with friction on must pass the real
    step-start positions to get the tangential part of the reaction.

    ``inertial_target`` switches from the static reading (elastic + contact - external)
    to the full variational residual of one implicit-Euler step; see the module
    docstring for why external loads are then folded into the target rather than
    subtracted.
    """
    if previous_position is None:
        previous_position = state.position
    if inertial_target is None:
        return _static_reaction(problem, state.position, previous_position)
    return _variational_reaction(
        problem, state.position, previous_position, inertial_target
    )
