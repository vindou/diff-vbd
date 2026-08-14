"""Manufactured solutions: an exact displacement field and the body force earning it.

The Method of Manufactured Solutions inverts the usual direction of a solve: pick a
smooth displacement field ``u(X)``, push it through the CONTINUUM equations to obtain
the body force ``b = -Div P(F)`` that makes it an exact equilibrium, then hand the
solver ``b`` plus boundary data and ask it to reproduce ``u``. The measured error is
then pure discretisation error, and its convergence order under refinement is the
verdict on the discretisation -- the one property no other test in this suite can see.

**Independence is the entire value of this module, so here is how it is kept.** The
energy density below is written from the published statement of the stable Neo-Hookean
model (Smith et al. 2018), with the same parameter remapping the solver uses, but it
never imports ``diff_vbd.solver.materials`` -- exactly like
``analytical.stable_neo_hookean_reference``, and for the same reason: a reference that
shares code with the thing it validates cannot detect an error in the shared part.
Everything downstream is derived from this analytic density as a function of
*position* with ``jax.grad`` / ``jax.jacfwd``:

    F(X) = I + du/dX,     P(F) = dPsi/dF,     b(X) = -Div_X P(F(X)).

That is differentiation of the continuum model, which is fine and encouraged. What
would be circular -- and is deliberately impossible from here, since the solver modules
are never imported -- is deriving ``b`` from the solver's DISCRETE energy
(``elastic_potential`` / ``vertex_local_gradient``): the solver would then be asked to
reproduce its own residual and would pass with an arbitrarily wrong discretisation,
which is precisely the failure MMS exists to catch. The two Psi implementations are
pinned against each other to 1e-8 by ``ConstitutiveVerificationTests``, so agreement
is *verified* rather than obtained by sharing.

Loading enters the solver as ``external_acceleration``: the step path applies the nodal
force ``m_i a_i``, so any nodal load vector ``f_i`` is delivered exactly by
``a_i = f_i / m_i`` and no new solver API is involved. Two weightings are provided,
because which one preserves the theoretical convergence order is an empirical question
this module exists to answer:

* **lumped**: ``a_i = b(X_i) / rho``, i.e. ``f_i = V_i b(X_i)`` with ``V_i`` the
  row-sum (lumped) volume. One evaluation per vertex, but only an O(h^2)-accurate
  quadrature of ``integral(N_i b dV)`` -- the same order as the displacement error
  itself.
* **consistent**: ``f_i = integral(N_i b dV)`` by a degree-2 (4-point) rule per tet,
  exact for linear ``b`` over the element and O(h^3) per element for smooth ``b``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

#: Degree-2 quadrature on the reference tetrahedron: four symmetric points, equal
#: weights. The barycentric rows double as the P1 shape-function values N_i at each
#: point, which is what makes the consistent load a two-line contraction below.
_TET4_A = 0.5854101966249685
_TET4_B = 0.13819660112501053
_TET4_BARYCENTRIC = np.array(
    [
        [_TET4_A, _TET4_B, _TET4_B, _TET4_B],
        [_TET4_B, _TET4_A, _TET4_B, _TET4_B],
        [_TET4_B, _TET4_B, _TET4_A, _TET4_B],
        [_TET4_B, _TET4_B, _TET4_B, _TET4_A],
    ]
)
_TET4_WEIGHT = 0.25


def _plain_stable_neo_hookean_energy(
    mu: float, lam: float, f: jnp.ndarray
) -> jnp.ndarray:
    """Stable Neo-Hookean density in the plain textbook form (Smith et al. 2018).

    Physical Lame parameters in, the solver's own 4/3 and 5/6 remapping applied, no
    cancellation-avoiding rearrangement -- this is the *reference* statement of the
    model, kept independent of ``solver.materials`` (see module docstring). The
    rest-state constant is not subtracted: ``P = dPsi/dF`` and ``Div P`` are blind to
    constants, and forces are all this module derives.
    """
    model_mu = (4.0 / 3.0) * mu
    model_lam = lam + (5.0 / 6.0) * mu
    alpha = 1.0 + 0.75 * model_mu / model_lam
    first_invariant = jnp.sum(f * f)
    jacobian = jnp.linalg.det(f)
    return (
        0.5 * model_mu * (first_invariant - 3.0)
        + 0.5 * model_lam * (jacobian - alpha) ** 2
        - 0.5 * model_mu * jnp.log(first_invariant + 1.0)
    )


@dataclass(frozen=True)
class ManufacturedSolution:
    """An exact displacement field with everything needed to impose and verify it."""

    mu: float
    lam: float
    displacement: Callable[[jnp.ndarray], jnp.ndarray]
    _displacement_at: Callable = field(repr=False)
    _gradient_at: Callable = field(repr=False)
    _body_force_at: Callable = field(repr=False)

    def displacement_at(self, points) -> np.ndarray:
        """``u(X)`` at ``(N, 3)`` reference points."""
        return np.asarray(self._displacement_at(jnp.asarray(points)))

    def displacement_gradient_at(self, points) -> np.ndarray:
        """``du/dX`` at ``(N, 3)`` reference points, shape ``(N, 3, 3)``."""
        return np.asarray(self._gradient_at(jnp.asarray(points)))

    def body_force_at(self, points) -> np.ndarray:
        """``b = -Div P`` per unit *reference* volume at ``(N, 3)`` points.

        Reference volume because ``P`` is the first Piola-Kirchhoff stress and the
        solver's lumped masses are reference-volume quantities -- the two conventions
        have to match or every load is wrong by ``det F``.
        """
        return np.asarray(self._body_force_at(jnp.asarray(points)))


def manufactured_solution(
    displacement: Callable[[jnp.ndarray], jnp.ndarray], *, mu: float, lam: float
) -> ManufacturedSolution:
    """Build the manufactured body force for an analytic displacement field.

    ``displacement`` must be a JAX-traceable map from one reference point ``(3,)`` to
    its displacement ``(3,)``; everything else is derived from it by autodiff of the
    plain continuum energy, never from the solver's discrete one.
    """

    def deformation_gradient(point):
        return jnp.eye(3) + jax.jacfwd(displacement)(point)

    piola = jax.grad(lambda f: _plain_stable_neo_hookean_energy(mu, lam, f))

    def piola_at(point):
        return piola(deformation_gradient(point))

    def body_force(point):
        # dP[i, j, k] = dP_ij / dX_k; the divergence contracts j with k.
        piola_jacobian = jax.jacfwd(piola_at)(point)
        return -jnp.einsum("ijj->i", piola_jacobian)

    return ManufacturedSolution(
        mu=float(mu),
        lam=float(lam),
        displacement=displacement,
        _displacement_at=jax.jit(jax.vmap(displacement)),
        _gradient_at=jax.jit(jax.vmap(jax.jacfwd(displacement))),
        _body_force_at=jax.jit(jax.vmap(body_force)),
    )


def _tet_volumes(positions: np.ndarray, tets: np.ndarray) -> np.ndarray:
    corners = positions[tets]
    return np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0


def lumped_load_acceleration(
    solution: ManufacturedSolution, positions, *, density: float
) -> np.ndarray:
    """``a_i = b(X_i) / rho``: the row-sum load, one body-force sample per vertex."""
    positions = np.asarray(positions)
    return solution.body_force_at(positions) / float(density)


def consistent_load_acceleration(
    solution: ManufacturedSolution, positions, tets, mass, *, density: float
) -> np.ndarray:
    """``a_i = f_i / m_i`` with ``f_i = integral(N_i b dV)`` by 4-point quadrature.

    Delivered through the same ``external_acceleration`` channel as every other load:
    the solver applies ``m_i a_i``, so dividing the consistent nodal force by the
    lumped mass reproduces it exactly -- the weighting lives entirely in setup, and the
    step path is untouched. ``density`` is unused beyond the mass already carrying it;
    it is accepted for symmetry with the lumped variant and validated against the mesh
    so a mismatched material cannot slip through silently.
    """
    positions = np.asarray(positions)
    tets = np.asarray(tets)
    mass = np.asarray(mass)
    volumes = _tet_volumes(positions, tets)
    expected_mass = float(density) * volumes.sum()
    if not np.isclose(mass.sum(), expected_mass, rtol=1.0e-6):
        raise ValueError(
            f"mass ({mass.sum():g}) does not match density * volume "
            f"({expected_mass:g}); the load would be silently misscaled"
        )

    forces = np.zeros_like(positions)
    corners = positions[tets]  # (T, 4, 3)
    for barycentric in _TET4_BARYCENTRIC:
        points = np.einsum("q,tqi->ti", barycentric, corners)
        values = solution.body_force_at(points)  # (T, 3)
        contribution = _TET4_WEIGHT * volumes[:, None] * values  # (T, 3)
        for local, shape_value in enumerate(barycentric):
            np.add.at(forces, tets[:, local], shape_value * contribution)
    return forces / mass[:, None]


def mms_error_norms(
    solution: ManufacturedSolution, positions, tets, computed_positions
) -> dict:
    """Discretisation-error norms of a computed configuration against ``u`` exact.

    * ``l2``: ``sqrt(integral |u_h - u|^2 dV)`` by the same 4-point rule -- ``u_h`` is
      interpolated to the quadrature points, so this is the true finite-element L2
      error, not a vertex sum (which superconverges and would flatter the order).
    * ``linf``: the worst nodal error, the quantity a user actually looks at.
    * ``energy``: the linear-elasticity energy seminorm of the displacement-gradient
      error, ``sqrt(sum_q w_q V [2 mu |sym G|^2 + lam tr(G)^2])`` with the *physical*
      constants. For the nonlinear regime this is the standard H1-weighted surrogate
      rather than an exact nonlinear energy distance; what matters for a convergence
      study is that it scales like the gradient error, which it does.

    Norms are reported both raw and relative (divided by the same norm of ``u``), so a
    study can quote either without recomputing.
    """
    positions = np.asarray(positions)
    tets = np.asarray(tets)
    computed = np.asarray(computed_positions)
    displacement_h = computed - positions
    volumes = _tet_volumes(positions, tets)
    corners = positions[tets]

    l2_error_sq = 0.0
    l2_exact_sq = 0.0
    energy_error_sq = 0.0
    energy_exact_sq = 0.0

    # Per-tet gradient of u_h: constant, from Ds @ inv(Dm) - I of the displacement.
    reference_edges = np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1))
    displaced_edges = np.transpose(
        displacement_h[tets][:, 1:] - displacement_h[tets][:, :1], (0, 2, 1)
    )
    gradient_h = displaced_edges @ np.linalg.inv(reference_edges)  # (T, 3, 3)

    def energy_density(gradient):
        symmetric = 0.5 * (gradient + np.transpose(gradient, (0, 2, 1)))
        trace = np.trace(gradient, axis1=1, axis2=2)
        return 2.0 * solution.mu * np.sum(symmetric**2, axis=(1, 2)) + solution.lam * trace**2

    for barycentric in _TET4_BARYCENTRIC:
        points = np.einsum("q,tqi->ti", barycentric, corners)
        exact = solution.displacement_at(points)
        interpolated = np.einsum("q,tqi->ti", barycentric, displacement_h[tets])
        weight = _TET4_WEIGHT * volumes
        l2_error_sq += np.sum(weight * np.sum((interpolated - exact) ** 2, axis=1))
        l2_exact_sq += np.sum(weight * np.sum(exact**2, axis=1))
        exact_gradient = solution.displacement_gradient_at(points)
        energy_error_sq += np.sum(weight * energy_density(gradient_h - exact_gradient))
        energy_exact_sq += np.sum(weight * energy_density(exact_gradient))

    nodal_error = np.linalg.norm(
        displacement_h - solution.displacement_at(positions), axis=1
    )
    nodal_exact = np.linalg.norm(solution.displacement_at(positions), axis=1)

    return {
        "l2": float(np.sqrt(l2_error_sq)),
        "l2_relative": float(np.sqrt(l2_error_sq / l2_exact_sq)),
        "linf": float(nodal_error.max()),
        "linf_relative": float(nodal_error.max() / nodal_exact.max()),
        "energy": float(np.sqrt(energy_error_sq)),
        "energy_relative": float(np.sqrt(energy_error_sq / energy_exact_sq)),
    }


def fit_convergence_order(element_sizes, errors) -> float:
    """Least-squares slope of log(error) against log(h): the observed order."""
    return float(np.polyfit(np.log(np.asarray(element_sizes)), np.log(np.asarray(errors)), 1)[0])


def per_interval_orders(element_sizes, errors) -> list[float]:
    """Order estimated from each consecutive mesh pair, ``log(e_i/e_j) / log(h_i/h_j)``.

    Report these next to the least-squares fit, always. A single fitted slope reads like a
    measurement when it can easily be an average over wildly inconsistent pairs, and the two
    failure modes it hides are both live here:

    **Closely spaced levels.** The denominator is the lever arm in log-h, so the estimate
    divides by it. Two meshes 6.6% apart give ``log(1.066) = 0.064``, and a 3% wobble in
    either error -- an incompletely converged solve, a mesh that is not quite a scaled copy
    -- moves that pair's order by 0.46, against 0.08 for a pair 45% apart. On this suite's
    cylinder family the first pair returns an L-infinity order of 7.2 where theory says 2;
    that is arithmetic on a near-zero denominator, not physics.

    **A genuine effect averaged away.** Fitting all levels at once let a real order
    difference between lumped and consistent loading (L-infinity 1.56/1.70 against
    1.89/1.95 on the well-conditioned pairs) disappear into fitted values of 1.94 and 2.19,
    which then read as a difference of constants rather than of rates.

    Scatter across these values is the honest error bar on the fit.
    """
    h = np.log(np.asarray(element_sizes, dtype=np.float64))
    e = np.log(np.asarray(errors, dtype=np.float64))
    return [float((e[i] - e[i + 1]) / (h[i] - h[i + 1])) for i in range(len(h) - 1)]
