"""Validation of the solver against closed-form results.

Three tiers, separated because they fail for different reasons and are fixed in different
places.

**Constitutive and reference verification** needs no mesh at all and always runs: the energy
against its own textbook statement, the small-strain remapping against linear elasticity, and
the beam reference policing its own domain of validity.

**Mesh and kinematic verification** runs against the author-supplied asset in
``assets/validation/``. It first checks the mesh itself -- an external mesh can arrive with
inverted tetrahedra or dimensions drifted from nominal, and both would surface later
disguised as solver defects -- and then makes exact statements about the discretisation that
hold to machine precision regardless of how well the solver converges.

**Analytical validation** compares a solved deflection to beam theory. That needs the solver
to reach equilibrium, which it currently does not, so the assertion is recorded as a strict
expected failure. Strict matters: if convergence is fixed the test XPASSes and the suite goes
red, forcing the marker off. A known gap cannot decay into a forgotten one.

Tests needing geometry **skip** with the authoring spec when it is absent. They never
substitute a generated mesh -- the point of authoring the geometry is that the discretisation
under test is the designed one.
"""

import functools
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_vbd import (
    assemble_dirichlet_boundary_conditions,
    assemble_problem,
    initial_state,
    reaction_forces,
    simulate,
)
from diff_vbd.model import DirichletSpec, MaterialParams
from diff_vbd.setup.selector_io import SelectorVertexMembership
from diff_vbd.solver.kinematics import deformation_gradient
from diff_vbd.solver.materials import stable_neo_hookean_energy_density
from diff_vbd.solver.potential import elastic_potential
from diff_vbd.validation import (
    MissingValidationAsset,
    aspect_ratios,
    beam_dimensions,
    beam_reference,
    clamped_end_mask,
    cone_reference,
    consistent_load_acceleration,
    fit_convergence_order,
    face_at_extreme,
    flat_punch_reference,
    hanging_bar_reference,
    hertz_sphere_reference,
    kuhn_box,
    lame_thick_cylinder_reference,
    linear_elastic_energy_density,
    load_mesh,
    lumped_load_acceleration,
    manufactured_solution,
    mms_error_norms,
    per_interval_orders,
    polish_problem,
    polish_to_equilibrium,
    stable_neo_hookean_reference,
    subdivision_family,
    surface_volume,
    tet_orientations,
    total_volume,
)

def setUpModule():
    # conftest declares x64 for the whole suite, but ``diff_vbd.runtime_config`` flips
    # the *global* ``jax_enable_x64`` flag, so the CLI tests in test_diff_vbd leave the
    # process in float32 -- the same order-dependent pollution that already hits
    # test_potential. This module's verification tier asserts machine precision and its
    # validation tier compares percent-level field errors; neither claim survives
    # inheriting whatever precision the previous test file happened to leave behind, so
    # the declared state is restored here.
    jax.config.update("jax_enable_x64", True)


# nu = 0.30, E = 3.06e7: chosen with the geometry so slenderness, small deflection and
# away-from-locking hold at once. See BeamReference.violations for why each is load-bearing.
_MU = 1.1772e7
_LAM = 1.7658e7
_DENSITY = 1.04
_GRAVITY = 9.81
_CANTILEVER = "cantilever_slender"


@functools.lru_cache(maxsize=None)
def _asset(name=_CANTILEVER, level=0):
    """Load one refinement level of a validation mesh, or skip with the authoring spec.

    Cached because the Gmsh parser is a pure-Python loop over every node and element, and a
    mesh resolved finely enough for bending is parsed once per test otherwise. ``lru_cache``
    does not cache exceptions, so a missing asset still skips every test that needs it.
    """
    try:
        return load_mesh(name, level)
    except MissingValidationAsset as error:
        raise unittest.SkipTest(str(error)) from error


def _material():
    return MaterialParams(
        mu=jnp.asarray(_MU), lam=jnp.asarray(_LAM), density=jnp.asarray(_DENSITY)
    )


def _reference_for(mesh):
    """Beam reference computed from the mesh's *measured* extent, never from nominal."""
    length, height, depth = beam_dimensions(mesh.positions)
    return beam_reference(
        length=length,
        height=height,
        depth=depth,
        mu=_MU,
        lam=_LAM,
        density=_DENSITY,
        gravity=_GRAVITY,
    )


@jax.jit
def _tet_gradients_device(positions, deformed, tets):
    return jax.vmap(deformation_gradient)(positions[tets], deformed[tets])


def _tet_gradients(positions, deformed, tets):
    """F for every tetrahedron, in one dispatch.

    Vectorised rather than looped for the same reason ``build_lumped_masses`` is: a Python
    loop calling a jitted function per tetrahedron costs a device dispatch each time, which
    is ~0.8 ms of pure overhead independent of mesh size. On the 12.8k-tet cantilever, across
    the handful of tests that need gradients, that was minutes of dispatch and nothing else.
    """
    return np.asarray(_tet_gradients_device(positions, deformed, tets))


class ConstitutiveVerificationTests(unittest.TestCase):
    """The material model against its own textbook statement. Needs no mesh."""

    _CASES = {
        "rest": np.eye(3),
        "uniaxial stretch": np.diag([1.1, 1.0, 1.0]),
        "triaxial": np.diag([1.5, 0.8, 0.9]),
        "inverted": np.diag([-1.1, 1.0, 1.0]),
        "shear": np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    }

    def test_optimised_energy_matches_the_plain_textbook_form(self):
        """``materials`` rearranges the energy to avoid cancellation near F = I and claims
        the result is algebraically identical. That claim is true when written and easy to
        break later, so it is compared against the unrearranged form here."""
        material = _material()
        for name, gradient in self._CASES.items():
            with self.subTest(case=name):
                solver_value = float(
                    stable_neo_hookean_energy_density(material, jnp.asarray(gradient))
                )
                reference = stable_neo_hookean_reference(_MU, _LAM, gradient)
                self.assertAlmostEqual(
                    solver_value, reference, delta=1e-8 * max(abs(reference), 1.0)
                )

    def test_rest_state_energy_is_exactly_zero(self):
        self.assertEqual(
            float(stable_neo_hookean_energy_density(_material(), jnp.eye(3))), 0.0
        )

    def test_small_strain_converges_to_linear_elasticity_at_first_order(self):
        """Validates the 4/3 and 5/6 parameter remapping, which exists precisely so the
        small-strain response matches linear elasticity in the *physical* mu and lam.

        The energy is O(eps^2) and the first neglected term is O(eps^3), so the relative
        error must fall linearly in eps. Asserting the *rate* rather than a single magnitude
        is what distinguishes a correct remapping from a merely small constant offset.
        """
        material = _material()
        direction = np.array([[1.0, 0.5, 0.0], [0.5, -0.3, 0.0], [0.0, 0.0, 0.2]])
        errors = []
        for eps in (1e-3, 1e-4, 1e-5):
            gradient = np.eye(3) + eps * direction
            actual = float(
                stable_neo_hookean_energy_density(material, jnp.asarray(gradient))
            )
            linear = linear_elastic_energy_density(_MU, _LAM, gradient)
            errors.append(abs(actual - linear) / linear)

        for coarse, fine in zip(errors, errors[1:]):
            self.assertAlmostEqual(coarse / fine, 10.0, delta=1.0)
        self.assertLess(errors[-1], 1e-5)


class BeamReferenceValidityTests(unittest.TestCase):
    """The reference must police its own domain of validity. Needs no mesh."""

    def test_shipped_example_is_rejected_as_a_beam_theory_case(self):
        """``examples/beam.msh`` is 100x20x20 -- slenderness 5, with nu = 0.45. Beam theory
        does not describe it, and validating against it would measure the theory's error."""
        reference = beam_reference(
            length=100.0, height=20.0, depth=20.0, mu=4.638e5, lam=4.174e6, density=1.04
        )
        self.assertFalse(reference.is_valid)
        self.assertTrue(any("slenderness" in v for v in reference.violations))
        self.assertTrue(any("poisson" in v for v in reference.violations))

    def test_thinning_the_shipped_beam_trades_one_violation_for_another(self):
        """Slenderness 20 at the original stiffness sags 45% of the beam's length, which is
        geometrically nonlinear. Fixing slenderness alone is not enough, which is why the
        asset spec constrains the material as well as the shape."""
        reference = beam_reference(
            length=100.0, height=5.0, depth=5.0, mu=4.638e5, lam=4.174e6, density=1.04
        )
        self.assertFalse(reference.is_valid)
        self.assertTrue(any("deflection" in v for v in reference.violations))

    def test_specified_case_satisfies_every_assumption_at_once(self):
        reference = beam_reference(
            length=100.0, height=5.0, depth=5.0, mu=_MU, lam=_LAM, density=_DENSITY,
            gravity=_GRAVITY,
        )
        self.assertTrue(reference.is_valid, reference.describe())


class MeshAssetQualityTests(unittest.TestCase):
    """Check the supplied mesh before trusting anything computed on it."""

    def test_every_tet_is_positively_oriented(self):
        """A flipped rest element inverts det F for that element permanently, and would then
        be reported as an inverted element by the ``jacobian`` field and by
        ``diagnostics.csv`` -- corrupting the diagnostic built to detect real inversions."""
        mesh = _asset()
        orientations = tet_orientations(mesh.positions, mesh.tets)
        negative = int((orientations <= 0.0).sum())
        self.assertEqual(
            negative, 0, f"{negative}/{mesh.num_tets} tets are inverted or degenerate"
        )

    def test_tet_volume_matches_the_source_surface(self):
        """The tetrahedralisation must reproduce the CAD solid it came from.

        Compared against the source STL rather than the bounding box, because only the box
        assets fill their box -- the cone fills pi/12 of its own, the punch pi/4, the thick
        cylinder 0.589 -- so a bounding-box check rejects correct meshes for every asset that
        is not a prism.

        The tolerance is 0.5%, not machine precision. fTetWild fits the surface inside an
        envelope whose size is set by ``-e`` **relative to the bounding-box diagonal**, so a
        slender part gets a loose envelope on its small cross-section: the 50 x 2.5 x 2.5
        cantilever at the default ``-e 1e-3`` came out 1.1% under volume, and needed
        ``-e 1e-4`` to reach 4e-6. This bound is what catches that.
        """
        mesh = _asset()
        if not mesh.surface_path.is_file():
            self.skipTest(f"no source surface at {mesh.surface_path}")
        expected = surface_volume(mesh.surface_path)
        actual = total_volume(mesh.positions, mesh.tets)
        self.assertGreater(expected, 0.0, f"{mesh.surface_path} is wound inward")
        self.assertAlmostEqual(
            actual / expected,
            1.0,
            delta=5e-3,
            msg=f"{mesh.describe()}: tet volume {actual:.4f} vs surface {expected:.4f}",
        )

    def test_clamp_face_is_planar_and_populated(self):
        mesh = _asset()
        _free_mask, clamped = clamped_end_mask(mesh.positions)
        self.assertGreaterEqual(
            len(clamped), 4, "clamp face has too few vertices to restrain the end"
        )
        points = np.asarray(mesh.positions)[clamped]
        self.assertLess(
            float(np.ptp(points[:, 0])), 1e-5, "clamp face is not planar in x"
        )

    def test_slenderness_meets_the_asset_specification(self):
        mesh = _asset()
        length, height, _depth = beam_dimensions(mesh.positions)
        self.assertGreaterEqual(
            length / height,
            20.0,
            f"{mesh.describe()}: slenderness below 20 puts the case outside beam theory",
        )

    def test_aspect_ratios_are_reported_and_bounded(self):
        """Slivers make ``inv(Dm)`` ill-conditioned. The bound is loose on purpose -- this is
        a smell test so a disagreement with theory can be checked against mesh quality first."""
        mesh = _asset()
        ratios = aspect_ratios(mesh.positions, mesh.tets)
        self.assertLess(
            float(np.max(ratios)),
            50.0,
            f"worst aspect ratio {float(np.max(ratios)):.1f} (median "
            f"{float(np.median(ratios)):.1f}) suggests slivers in the mesh",
        )


class KinematicVerificationTests(unittest.TestCase):
    """Exact statements about the discretisation, independent of any solve."""

    def test_patch_test_reproduces_a_linear_field_exactly(self):
        """The classical patch test. Under ``u = A x + b`` every element must see exactly
        ``F = I + A``, on any mesh, to machine precision -- it follows from
        ``Ds = (I + A) Dm``. Failure indicts the shape functions or the assembly, and it is
        independent of how well the solver converges, which is what makes it the first thing
        worth asserting while convergence is unresolved.
        """
        mesh = _asset()
        transform = np.array([[0.02, 0.01, 0.00], [0.00, -0.01, 0.03], [0.01, 0.00, 0.02]])
        offset = np.array([1.5, -2.0, 0.5])
        deformed = jnp.asarray(
            np.asarray(mesh.positions) @ (np.eye(3) + transform).T + offset
        )
        gradients = _tet_gradients(mesh.positions, deformed, mesh.tets)
        expected = np.broadcast_to(np.eye(3) + transform, gradients.shape)
        np.testing.assert_allclose(gradients, expected, atol=1e-9)

    def test_rigid_translation_costs_no_energy(self):
        mesh = _asset()
        moved = mesh.positions + jnp.asarray([13.0, -7.0, 2.5])
        energy = float(elastic_potential(_material(), mesh.tets, mesh.positions, moved))
        self.assertAlmostEqual(energy / max(total_volume(mesh.positions, mesh.tets), 1.0), 0.0, places=6)

    def test_rigid_rotation_costs_no_energy(self):
        """Frame indifference. A model failing this stores energy for merely turning the
        object around, which no amount of solver convergence would ever reveal."""
        mesh = _asset()
        angle = 0.7
        cos, sin = np.cos(angle), np.sin(angle)
        rotation = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
        rotated = jnp.asarray(np.asarray(mesh.positions) @ rotation.T)
        energy = float(elastic_potential(_material(), mesh.tets, mesh.positions, rotated))
        self.assertAlmostEqual(energy / max(total_volume(mesh.positions, mesh.tets), 1.0), 0.0, places=6)

    def test_uniform_scaling_gives_the_exact_jacobian(self):
        mesh = _asset()
        for scale in (0.5, 1.0, 1.3):
            with self.subTest(scale=scale):
                gradients = _tet_gradients(mesh.positions, mesh.positions * scale, mesh.tets)
                np.testing.assert_allclose(
                    np.linalg.det(gradients), scale**3, rtol=1e-9
                )

    def test_lumped_mass_equals_density_times_volume(self):
        """End-to-end check of the density path: ``build_lumped_masses`` computes volume with
        an implicit density of 1 and ``assemble_problem`` scales by the real density, so the
        total is only right if both halves agree."""
        mesh = _asset()
        free_mask, _clamped = clamped_end_mask(mesh.positions)
        problem = assemble_problem(
            mesh.positions, mesh.tets, free_mask,
            mu=_MU, lam=_LAM, density=_DENSITY, dt=0.01, num_iterations=1,
        )
        expected = _DENSITY * total_volume(mesh.positions, mesh.tets)
        self.assertAlmostEqual(
            float(jnp.sum(problem.topology.mass)) / expected, 1.0, places=8
        )


@functools.lru_cache(maxsize=None)
def _run_cantilever(steps=100, sweeps=10, dt=100.0):
    """Quasi-static sag under self-weight: large dt drives the inertia weight m/dt^2 to zero,
    so the sweeps minimise the potential alone. Returns ``(tip deflection, reference)``.

    Cached: the two cantilever tests ask the same question of the same configuration and
    differ only in what they assert about the answer. Without this the suite pays for the
    solve twice, which on a mesh resolved finely enough for bending dominates its runtime.
    """
    mesh = _asset()
    free_mask, _clamped = clamped_end_mask(mesh.positions)
    problem = assemble_problem(
        mesh.positions, mesh.tets, free_mask,
        dt=dt, num_iterations=sweeps,
        external_acceleration=(0.0, 0.0, -_GRAVITY),
        mu=_MU, lam=_LAM, density=_DENSITY, eps=1.0e-6,
    )
    final, _history = simulate(
        problem, initial_state(problem), num_steps=steps, show_progress=False
    )
    displacement = np.asarray(final.position) - np.asarray(mesh.positions)
    return float(-displacement[:, 2].min()), _reference_for(mesh)


@functools.lru_cache(maxsize=None)
def _run_hanging_bar(level=1, steps=200, sweeps=10, dt=1000.0):
    """Quasi-static sag of a bar hanging from its top face, under self-weight.

    Chebyshev acceleration is *on* here, and it is not cosmetic: measured on this case it
    is worth roughly 85x on the equilibrium residual (5.7e-2 without at 9000 sweeps,
    6.6e-4 with at 6000). It buys almost nothing on the cantilever, which is itself part
    of the mode story -- semi-iterative acceleration helps where the iteration is already
    contracting, and the bending mode is not.
    """
    mesh = _asset("bar_axial", level)
    positions = np.asarray(mesh.positions)
    length = positions[:, 2].max() - positions[:, 2].min()
    width = positions[:, 0].max() - positions[:, 0].min()
    clamped = face_at_extreme(mesh.positions, axis=2, side="max")
    free_mask = np.ones(mesh.num_vertices)
    free_mask[clamped] = 0.0

    problem = assemble_problem(
        mesh.positions,
        mesh.tets,
        jnp.asarray(free_mask, dtype=mesh.positions.dtype),
        dt=dt,
        num_iterations=sweeps,
        external_acceleration=(0.0, 0.0, -_GRAVITY),
        mu=_MU, lam=_LAM, density=_DENSITY, eps=1.0e-6,
        acceleration_enabled=True, chebyshev_rho=0.95,
    )
    final, _history = simulate(
        problem, initial_state(problem), num_steps=steps, show_progress=False
    )
    free = np.asarray(free_mask) > 0
    reactions = np.asarray(reaction_forces(problem, final))
    load_scale = float(np.max(np.abs(np.asarray(problem.topology.mass) * _GRAVITY)))
    return {
        "reference": hanging_bar_reference(
            length=length, width=width, mu=_MU, lam=_LAM,
            density=_DENSITY, gravity=_GRAVITY,
        ),
        "positions": positions,
        "displacement": np.asarray(final.position) - positions,
        "free": free,
        "residual": float(np.linalg.norm(reactions[free], axis=-1).max()) / load_scale,
    }


class HangingBarValidationTests(unittest.TestCase):
    """The axial counterpart to the cantilever, and the control that makes it readable.

    Same solver, same material, same quasi-static setup as ``CantileverValidationTests``
    -- and it converges, while the cantilever does not. That contrast is the point: it
    localises the solver's limitation to smooth long-wavelength *bending* rather than to
    statics in general, which a bending-only suite would have wrongly indicted.
    """

    def test_solve_reaches_equilibrium(self):
        """The certificate the accuracy assertions below depend on. Free-vertex reactions
        are the equilibrium residual, so this says the answer is converged rather than
        merely stopped -- measured 6.9e-3 of the load scale, asserted at 2e-2."""
        run = _run_hanging_bar()
        self.assertLess(run["residual"], 2.0e-2, f"residual {run['residual']:.3e}")

    def test_displacement_profile_matches_the_closed_form(self):
        """The whole quadratic field ``u(z) = (rho g / 2E)(L^2 - z^2)``, not just the tip.

        Compared only below ``valid_below``: a fully clamped end forbids Poisson
        contraction, so within about one cross-section width of the clamp the material is
        stiffer than one-dimensional theory and the discrepancy there is Saint-Venant, a
        property of the boundary condition rather than solver error. Measured 1.8%
        relative L2 at this refinement, asserted at 4%.
        """
        run = _run_hanging_bar()
        reference, positions = run["reference"], run["positions"]
        zone = run["free"] & (positions[:, 2] < reference.valid_below)
        self.assertGreater(zone.sum(), 20, "comparison zone is too small to be meaningful")
        exact = reference.displacement(positions[zone, 2])
        measured = -run["displacement"][zone, 2]
        relative = np.linalg.norm(measured - exact) / np.linalg.norm(exact)
        self.assertLess(relative, 0.04, f"profile relative L2 {relative:.4f}")

    def test_tip_elongation_approaches_the_closed_form_from_below(self):
        """Linear tetrahedra are stiffer than the continuum, and the clamped end adds more
        stiffness still, so the discrete bar must under-elongate. Overshoot would mean a
        soft element or a mis-scaled load, not a better answer -- hence the one-sided
        bound. Measured 98.7% of exact."""
        run = _run_hanging_bar()
        tip = float(-run["displacement"][:, 2].min())
        ratio = tip / run["reference"].tip_displacement
        self.assertGreater(ratio, 0.95, f"tip only {ratio:.1%} of the closed form")
        self.assertLess(ratio, 1.02, f"tip overshot to {ratio:.1%} of the closed form")


class CantileverValidationTests(unittest.TestCase):
    def test_beam_sags_downward_without_overshooting_the_reference(self):
        """Weaker than the real assertion, and it passes today. It still catches a sign
        error, a units error, or a runaway -- the failure modes that would otherwise hide
        behind the convergence gap and be blamed on it."""
        deflection, reference = _run_cantilever()
        self.assertGreater(deflection, 0.0, "beam did not sag downward under gravity")
        self.assertLess(
            deflection,
            reference.value * 1.05,
            "beam sagged past the analytical equilibrium, which a self-weight solve "
            "approaching equilibrium from rest should never do",
        )

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "VBD does not reach static equilibrium on THIS MODE. The failure is specific "
            "to smooth long-wavelength bending, not to statics in general, and the rest of "
            "this file is the evidence: HangingBarValidationTests solves an axial mode to "
            "1.1% of the closed form, the Lame case solves a radial one, and the "
            "indentation cases solve localised ones -- same solver, same material, same "
            "quasi-static setup. Only bending fails. That is the expected weakness of a "
            "local Gauss-Seidel method, whose error on the smoothest mode decays like "
            "1 - O(1/N^2) per sweep. "
            "Measured here (12805-tet cantilever, self-weight, checkpointed cumulatively): "
            "the equilibrium residual from ``reaction_forces`` at free vertices stays FLAT "
            "at ~1.2x the load scale from 510 to 9000 sweeps -- it does not fall at all -- "
            "while tip deflection grows exactly linearly in sweep count (doubling the "
            "sweeps doubles the deflection, to three figures) and reaches 0.09% of the "
            "analytical value. A flat residual with linear growth is a solver adding a "
            "constant increment per sweep, not one approaching a fixed point; linear "
            "extrapolation puts equilibrium near 1e7 sweeps. For contrast the axial bar's "
            "residual falls 14.5x over the same budget. Chebyshev acceleration is worth "
            "~85x on that bar and next to nothing here, which is itself diagnostic: "
            "semi-iterative acceleration helps where the iteration already contracts. "
            "These numbers were re-measured AFTER the vertex-0 colour-scatter fix, so they "
            "are not an artifact of it. The verification tiers pass to machine precision, "
            "placing the fault in the solve rather than the constitutive model, the mesh, "
            "or the assembly. Remove this marker when bending convergence is fixed; "
            "strict=True makes an unexpected pass fail the suite so it cannot be left "
            "behind."
        ),
    )
    def test_tip_deflection_matches_beam_theory(self):
        deflection, reference = _run_cantilever()
        self.assertAlmostEqual(
            deflection / reference.value,
            1.0,
            delta=reference.modelling_tolerance,
            msg=f"{reference.describe()}, measured {deflection:.4f}",
        )


def _require_x64():
    """Restore the float64 mode conftest declares for the whole suite.

    ``diff_vbd.runtime_config`` flips the *global* ``jax_enable_x64`` flag, so a CLI
    test that configures float32 earlier in the process silently downgrades every
    later trace -- the known order-dependent pollution this suite already carries.
    The solves below assert percent-level field errors against closed forms and must
    not inherit whatever precision the previous test happened to leave behind.
    """
    jax.config.update("jax_enable_x64", True)


@functools.lru_cache(maxsize=None)
def _asset_level(name, level):
    """Load a specific refinement level, or skip with the authoring spec."""
    try:
        return load_mesh(name, level)
    except MissingValidationAsset as error:
        raise unittest.SkipTest(str(error)) from error


def _selector_membership(name, mask):
    mask = np.asarray(mask, dtype=bool)
    return SelectorVertexMembership(
        selector_name=name,
        vertex_indices=jnp.asarray(np.flatnonzero(mask), dtype=jnp.int32),
        vertex_mask=jnp.asarray(mask),
    )


def _linear_cauchy_stress(gradients):
    """Small-strain Cauchy stress from per-tet deformation gradients.

    Deliberately the *linear* law in the physical Lame parameters, not the solver's
    energy: at the ~1% strains these cases run at, the stable Neo-Hookean response
    matches linear elasticity to first order (asserted by
    ``test_small_strain_converges_to_linear_elasticity_at_first_order``), and the
    closed forms being compared against are linear-elastic. Using the solver's own
    stress here would let a constitutive error cancel out of the comparison.
    """
    strain = 0.5 * (gradients + np.transpose(gradients, (0, 2, 1))) - np.eye(3)
    trace = np.trace(strain, axis1=1, axis2=2)
    return 2.0 * _MU * strain + _LAM * trace[:, None, None] * np.eye(3)


# --- Lame thick-walled cylinder -------------------------------------------------------

_CYLINDER = "thick_cylinder"
_CYLINDER_LEVEL = 2  # h2: fine enough that stress error is ~6% of peak, still ~2.5 min
_CYLINDER_INNER, _CYLINDER_OUTER, _CYLINDER_HEIGHT = 5.0, 10.0, 10.0
_BORE_DELTA = 0.05  # 1% hoop strain at the bore: comfortably in the linear regime
_FACE_TOL = 0.05  # fTetWild's envelope keeps boundary vertices within ~0.024 of nominal


@functools.lru_cache(maxsize=None)
def _run_thick_cylinder():
    """Drive the bore radially, solve to equilibrium, return everything the tests assert.

    The boundary conditions are the point of the exercise:

    * The bore is driven by ``u = delta * r_hat`` -- a *direction field*, expressible
      only because Dirichlet expressions can now reference the reference coordinates.
      It takes the whole lateral surface including the end rims: the ideal problem
      prescribes ``u_r = delta`` there too, and the rims satisfy ``u_z = 0`` identically.
    * The end faces are honest plane-strain **rollers**: ``constrained_axes=(F, F, T)``
      pins ``u_z = 0`` while the radial slip is left to the solve. Nothing on those
      faces is borrowed from the closed form -- their radial displacement is an output
      and is compared below like any interior value.

    Quasi-static via large dt (the inertia weight m/dt^2 vanishes), with Chebyshev
    acceleration on: measured on this problem it reaches a ~100x smaller equilibrium
    residual than the same sweep budget unaccelerated. Cached because every test in the
    class asks a different question about the same solve.
    """
    _require_x64()
    mesh = _asset_level(_CYLINDER, _CYLINDER_LEVEL)
    reference = lame_thick_cylinder_reference(
        mu=_MU,
        lam=_LAM,
        inner_radius=_CYLINDER_INNER,
        outer_radius=_CYLINDER_OUTER,
        bore_displacement=_BORE_DELTA,
    )
    positions = np.asarray(mesh.positions)
    radius = np.hypot(positions[:, 0], positions[:, 1])
    axial = positions[:, 2]

    bore = np.abs(radius - _CYLINDER_INNER) < 0.1
    ends = ((axial < _FACE_TOL) | (axial > _CYLINDER_HEIGHT - _FACE_TOL)) & ~bore
    boundary_conditions = assemble_dirichlet_boundary_conditions(
        mesh.positions,
        [_selector_membership("bore", bore), _selector_membership("ends", ends)],
        [
            DirichletSpec(
                "bore",
                "position",
                (f"{_BORE_DELTA!r} * x / r", f"{_BORE_DELTA!r} * y / r", "0.0"),
            ),
            DirichletSpec(
                "ends",
                "position",
                ("0.0", "0.0", "0.0"),
                (False, False, True),
            ),
        ],
    )
    problem = assemble_problem(
        mesh.positions,
        mesh.tets,
        boundary_conditions,
        dt=1000.0,
        num_iterations=10,
        external_acceleration=(0.0, 0.0, 0.0),
        mu=_MU,
        lam=_LAM,
        density=_DENSITY,
        eps=1.0e-6,
        acceleration_enabled=True,
        chebyshev_rho=0.95,
    )
    final, _history = simulate(
        problem, initial_state(problem), num_steps=30, show_progress=False
    )
    reactions = np.asarray(reaction_forces(problem, final))
    return {
        "mesh": mesh,
        "reference": reference,
        "positions": positions,
        "radius": radius,
        "axial": axial,
        "bore": bore,
        "ends": ends,
        "component_mask": np.asarray(
            boundary_conditions.dirichlet_component_mask
        ).astype(bool),
        "final_positions": np.asarray(final.position),
        "reactions": reactions,
    }


class LameThickCylinderValidationTests(unittest.TestCase):
    """The primary pointwise-field validation case, now expressible end to end."""

    def test_solve_reaches_equilibrium(self):
        """Free-DOF reactions are the equilibrium residual, so the reaction API doubles
        as the convergence certificate for everything asserted below. Per DOF rather
        than per vertex: a roller's sliding components are solver unknowns too, and a
        vertex-level mask would silently exempt exactly the DOFs this case adds. The
        scale is the force a bore vertex actually carries (pressure times its tributary
        area), so the threshold means 'residual under a tenth of a percent of the loads
        in play'."""
        run = _run_thick_cylinder()
        free_dofs = ~run["component_mask"]
        residual = np.abs(run["reactions"] * free_dofs).max()
        tributary = (2 * np.pi * _CYLINDER_INNER * _CYLINDER_HEIGHT) / run["bore"].sum()
        force_scale = run["reference"].bore_pressure * tributary
        self.assertLess(residual / force_scale, 1.0e-3)

    def test_radial_displacement_matches_the_closed_form(self):
        """Compared over every vertex the bore does not prescribe -- including the end
        faces, whose radial slip the rollers leave to the solve. That inclusion is the
        point of the roller formulation: nothing in this field was fed the answer."""
        run = _run_thick_cylinder()
        reference = run["reference"]
        free = ~run["bore"]
        displacement = run["final_positions"] - run["positions"]
        u_r = (
            displacement[:, 0] * run["positions"][:, 0]
            + displacement[:, 1] * run["positions"][:, 1]
        ) / run["radius"]
        error = u_r[free] - reference.u_r(run["radius"][free])
        rel_l2 = np.linalg.norm(error) / np.linalg.norm(reference.u_r(run["radius"][free]))
        # Measured 0.43% / 1.1% at this refinement; asserted with ~2x headroom so the
        # test detects regressions rather than noise.
        self.assertLess(rel_l2, 0.01, f"u_r relative L2 error {rel_l2:.4f}")
        self.assertLess(np.abs(error).max() / _BORE_DELTA, 0.025)

    def test_bore_reaction_recovers_the_equivalent_pressure(self):
        """The bore covers the whole lateral surface, so its summed radial reaction must
        be the equivalent internal pressure times the bore area: the displacement-driven
        problem's pressure is an *output*, and this is where it is read. Measured 1.4%
        high at this refinement."""
        run = _run_thick_cylinder()
        bore = run["bore"]
        radial = (
            run["reactions"][bore][:, 0] * run["positions"][bore, 0]
            + run["reactions"][bore][:, 1] * run["positions"][bore, 1]
        ) / run["radius"][bore]
        expected = run["reference"].bore_pressure * (
            2.0 * np.pi * _CYLINDER_INNER * _CYLINDER_HEIGHT
        )
        self.assertAlmostEqual(radial.sum() / expected, 1.0, delta=0.05)

    def test_stress_profiles_match_the_closed_form(self):
        """Volume-weighted radial bins rather than raw elements: P1 stress is piecewise
        constant and noisy element to element, and the closed form is a radial profile.
        The reference is averaged with the same weights over the same centroids, so the
        binning itself cancels out of the comparison."""
        run = _run_thick_cylinder()
        mesh, reference = run["mesh"], run["reference"]
        tets = np.asarray(mesh.tets)
        gradients = _tet_gradients(
            mesh.positions, jnp.asarray(run["final_positions"]), mesh.tets
        )
        stress = _linear_cauchy_stress(gradients)

        centroids = run["positions"][tets].mean(axis=1)
        centroid_radius = np.hypot(centroids[:, 0], centroids[:, 1])
        radial_direction = np.stack(
            [
                centroids[:, 0] / centroid_radius,
                centroids[:, 1] / centroid_radius,
                np.zeros_like(centroid_radius),
            ],
            axis=1,
        )
        hoop_direction = np.stack(
            [
                -centroids[:, 1] / centroid_radius,
                centroids[:, 0] / centroid_radius,
                np.zeros_like(centroid_radius),
            ],
            axis=1,
        )
        sigma_rr = np.einsum("ti,tij,tj->t", radial_direction, stress, radial_direction)
        sigma_tt = np.einsum("ti,tij,tj->t", hoop_direction, stress, hoop_direction)
        volumes = np.abs(tet_orientations(mesh.positions, mesh.tets)) / 6.0

        peak = abs(reference.sigma_tt(_CYLINDER_INNER))
        bin_edges = np.linspace(_CYLINDER_INNER, _CYLINDER_OUTER, 9)
        for measured, exact, label in (
            (sigma_rr, reference.sigma_rr, "sigma_rr"),
            (sigma_tt, reference.sigma_tt, "sigma_tt"),
        ):
            for low, high in zip(bin_edges, bin_edges[1:]):
                selected = (centroid_radius >= low) & (centroid_radius < high)
                weights = volumes[selected]
                mean_measured = np.sum(measured[selected] * weights) / weights.sum()
                mean_exact = (
                    np.sum(exact(centroid_radius[selected]) * weights) / weights.sum()
                )
                # Measured worst-bin error is ~6-7% of the peak stress at this
                # refinement (16% one level coarser: the error is discretisation).
                self.assertLess(
                    abs(mean_measured - mean_exact) / peak,
                    0.12,
                    f"{label} bin [{low:.2f}, {high:.2f}): "
                    f"{mean_measured:.4g} vs {mean_exact:.4g}",
                )

    def test_end_face_reaction_recovers_the_plane_strain_axial_force(self):
        """Plane strain makes sigma_zz = 2 lam A -- constant -- so the summed axial
        reaction over one end face must be sigma_zz times the annulus area. This closes
        the loop between the two new APIs: the prescribed field creates the state, and
        the reaction reads the load back out of it."""
        run = _run_thick_cylinder()
        reference = run["reference"]
        sigma_zz = 2.0 * _LAM * reference.A
        annulus = np.pi * (_CYLINDER_OUTER**2 - _CYLINDER_INNER**2)
        top = run["axial"] > _CYLINDER_HEIGHT - _FACE_TOL
        bottom = run["axial"] < _FACE_TOL
        top_force = run["reactions"][top][:, 2].sum()
        bottom_force = run["reactions"][bottom][:, 2].sum()
        self.assertAlmostEqual(top_force / (sigma_zz * annulus), 1.0, delta=0.1)
        self.assertAlmostEqual(-bottom_force / (sigma_zz * annulus), 1.0, delta=0.1)


# --- Indentation: load recovered from prescribed depth --------------------------------

_HALFSPACE = "halfspace_block"
_SPHERE_RADIUS = 4.0  # indenter_sphere asset: cap of sphere radius 4
_CONE_SEMI_ANGLE = np.deg2rad(70.0)  # indenter_cone asset: 70 degrees from the axis
_PUNCH_RADIUS = 1.0  # indenter_flat_punch asset: cylinder radius 1

#: Depths chosen so each tip's contact radius spans roughly [0.5, 1.1]: several elements
#: of the graded patch (~0.19 there) for a usable contact set, well inside the fine
#: region (radius 1.5), and small against the block so finite-size effects stay mild.
_INDENTATION_DEPTHS = {
    "flat_punch": (0.015, 0.03, 0.06),
    "sphere": (0.0625, 0.11, 0.2),
    # The cone's contact radius grows only linearly in depth, so its depth span is the
    # widest of the three: a shorter span would leave the fitted slope at the mercy of
    # the contact patch quantising to mesh vertices.
    "cone": (0.25, 0.42, 0.7),
}


def _indentation_reference(tip):
    if tip == "flat_punch":
        return flat_punch_reference(mu=_MU, lam=_LAM, radius=_PUNCH_RADIUS)
    if tip == "sphere":
        return hertz_sphere_reference(mu=_MU, lam=_LAM, sphere_radius=_SPHERE_RADIUS)
    return cone_reference(mu=_MU, lam=_LAM, semi_angle=_CONE_SEMI_ANGLE)


@functools.lru_cache(maxsize=None)
def _run_indentation(tip):
    """Press one rigid tip to three depths and read the load off the reactions.

    The tip is imposed as its *imprint*: within the contact radius the surface is
    prescribed ``u_z = -(delta - profile(r))`` -- the defining boundary condition of
    Sneddon's rigid-punch problems, and exactly what the spatially varying expressions
    exist to express. Driving the authored indenter meshes through the contact solver
    instead would couple this benchmark to barrier stiffness, which is matched to the
    inertia term m/dt^2 and therefore vanishes in the quasi-static limit these
    closed forms require; the imprint formulation measures elasticity alone.

    Two knowing approximations, both absorbed by validating the *exponent*: the
    all-component constraint is a bonded rather than frictionless punch (a nu-dependent
    constant), and the contact edge is quantised to mesh vertices (noise in the
    prefactor). Each depth warm-starts from the last: the fields differ only near the
    growing contact patch, which cuts the sweeps needed to re-converge by about half.

    Returns ``(depths, loads)`` with the loads measured as ``-sum`` of the driven
    vertices' reactions -- the force the substrate exerts back on the punch.
    """
    _require_x64()
    reference = _indentation_reference(tip)
    mesh = _asset_level(_HALFSPACE, 0)
    positions = np.asarray(mesh.positions)
    radius = np.hypot(positions[:, 0], positions[:, 1])
    surface = positions[:, 2] > -_FACE_TOL
    base = positions[:, 2] < -4.0 + _FACE_TOL

    depths = _INDENTATION_DEPTHS[tip]
    loads = []
    previous_position = None
    for index, depth in enumerate(depths):
        contact = surface & (radius <= reference.contact_radius(depth))
        if tip == "flat_punch":
            imprint = f"-{depth!r}"
        elif tip == "sphere":
            imprint = f"-({depth!r} - r*r / {2.0 * _SPHERE_RADIUS!r})"
        else:
            # float(): a NumPy 2 scalar reprs as ``np.float64(...)``, which the sandboxed
            # expression parser rightly rejects.
            imprint = f"-({depth!r} - r / {float(np.tan(_CONE_SEMI_ANGLE))!r})"
        boundary_conditions = assemble_dirichlet_boundary_conditions(
            mesh.positions,
            [_selector_membership("punch", contact), _selector_membership("base", base)],
            [
                DirichletSpec("punch", "position", ("0.0", "0.0", imprint)),
                DirichletSpec("base", "position", ("0.0", "0.0", "0.0")),
            ],
        )
        problem = assemble_problem(
            mesh.positions,
            mesh.tets,
            boundary_conditions,
            dt=1000.0,
            num_iterations=10,
            external_acceleration=(0.0, 0.0, 0.0),
            mu=_MU,
            lam=_LAM,
            density=_DENSITY,
            eps=1.0e-6,
            acceleration_enabled=True,
            chebyshev_rho=0.95,
        )
        state = initial_state(problem, position=previous_position)
        final, _history = simulate(
            problem,
            state,
            num_steps=30 if index == 0 else 15,
            show_progress=False,
        )
        reactions = np.asarray(reaction_forces(problem, final))
        loads.append(-reactions[contact][:, 2].sum())
        previous_position = final.position
    return depths, tuple(loads)


# --- Method of Manufactured Solutions --------------------------------------------------

# The MMS study runs on nested Kuhn-box families built at test time, not on an authored
# fTetWild family. That is a measured decision, twice over. Abscissa: fTetWild treats a
# requested edge length as a target for its quality optimisation, so the thick-cylinder
# family spans only 2.0x in h and its coarsest pair sits 6.6% apart -- a 15.6x noise
# amplifier on that pair's order estimate, which returned an L-infinity order of 7.2
# where theory says 2. Subdivision gives exactly h/2 per level and a 1.44x amplifier on
# every interval. Geometry: the refined domain must be polyhedral, because subdividing a
# curved one freezes the seed's geometry error into every level (the cylinder's volume
# error is 0.0995% at every level, midpoints landing on chords) while discretisation
# error falls as h^2, so past some level the frozen floor reads as a solver defect. MMS
# is geometry-agnostic, so it gets a box; the physical validation cases above keep their
# authored geometry, which is what THEY are testing.
_MMS_BOX = (10.0, 10.0, 10.0)
#: Two independent Kuhn seeds, cells per axis. (3, 3, 3) is primary: four levels reach
#: 82,944 tets, still steppable, and even its coarsest level has interior structure to
#: measure. (2, 2, 2) reruns the study from a different abscissa -- its levels
#: interleave the primary's instead of repeating them -- so an order that reproduces
#: across both is a property of the discretisation, not of one family.
_MMS_PRIMARY_SEED = (3, 3, 3)
_MMS_SECOND_SEED = (2, 2, 2)
_MMS_LEVELS = (0, 1, 2, 3)
#: Amplitudes: the displacement-gradient scale is alpha * pi / 20 (~0.16 alpha). 0.1
#: keeps strains at ~1.6%, where the model is linear to first order; 0.8 puts them at
#: ~13%, squarely in the finite-strain regime.
_MMS_ALPHA_SMALL = 0.1
_MMS_ALPHA_LARGE = 0.8


def _mms_displacement(alpha):
    """A smooth trig field over the box: every component varies in every coordinate, so
    F is nowhere constant and the case cannot degenerate into the patch test.

    The half-wavelength of 20 -- twice the box -- is what places the committed levels
    inside the asymptotic window. A convergence order is a statement about the h -> 0
    limit and is only visible where h is small against the field's curvature scale:
    with a half-wavelength of 10 the second seed's four meshes read per-interval L2
    orders of 1.48 / 1.77 / 1.85 (the coarse pairs still measuring the pre-asymptotic
    constant), while the same meshes under this field read 1.92 / 1.96 / 1.94. MMS
    chooses u freely, so smoothing the field costs nothing and buys the window in which
    the levels measure the rate."""

    def displacement(X):
        x, y, z = X[0], X[1], X[2]
        pi = np.pi
        return alpha * jnp.array(
            [
                jnp.sin(pi * x / 20.0) * jnp.cos(pi * y / 20.0) * jnp.sin(pi * z / 20.0 + 0.3),
                jnp.cos(pi * x / 20.0 + 0.5) * jnp.sin(pi * y / 20.0) * jnp.cos(pi * z / 20.0),
                jnp.sin(pi * x / 20.0 + 0.2) * jnp.sin(pi * y / 20.0 + 0.7) * jnp.sin(pi * z / 20.0),
            ]
        )

    return displacement


@functools.lru_cache(maxsize=None)
def _mms_solution(alpha):
    return manufactured_solution(_mms_displacement(alpha), mu=_MU, lam=_LAM)


@functools.lru_cache(maxsize=None)
def _mms_family(seed):
    """One seed's nested refinement family, generated once per process.

    Derived at test time rather than committed: subdivision is milliseconds and exact,
    and the fine level is tens of megabytes of mesh that would otherwise live in git.
    What is committed is the generator pair (``kuhn_box``, ``subdivision_family``) plus
    the properties ``RefinementFamilyTests`` pins.
    """
    _require_x64()
    positions, tets = kuhn_box(seed, extent=_MMS_BOX)
    return subdivision_family(positions, tets, levels=max(_MMS_LEVELS))


@functools.lru_cache(maxsize=None)
def _run_mms(alpha, loading, seed, level):
    """Solve one MMS case and polish it to the exact discrete equilibrium.

    u_exact on the whole boundary through the array-mode Dirichlet escape hatch, the
    derived body force through ``external_acceleration`` -- the pre-existing per-vertex
    load channel, confirmed to deliver the nodal force ``m_i a_i`` end to end. Quasi-
    static as everywhere in this suite. The full-boundary prescription keeps every
    interior vertex within a few elements of Dirichlet data, the best possible regime
    for a local Gauss-Seidel method, and VBD duly equilibrates (residual gate below).

    But "equilibrates" is a solver-floor statement, not an exact one, and at fine
    levels the leftover solver residual is NOT small against the discretisation error
    being measured: on the primary family's finest level the raw VBD state sits 13.6%
    high in L2 and reads 1.76 for that interval's order where the true equilibrium
    reads 1.94. So VBD supplies the warm start and the evidence that the production
    solver heads to this fixed point; the Newton-CG polish (``validation.equilibrium``)
    finishes the minimisation with a certificate ~1e-11 of the load scale; and every
    error norm is computed at the certified equilibrium, never at the raw state.
    """
    _require_x64()
    solution = _mms_solution(alpha)
    rest_positions, rest_tets = _mms_family(seed)[level]
    positions = np.asarray(rest_positions)
    tets = np.asarray(rest_tets)

    from diff_vbd.setup.topology import build_surface_topology

    _triangles, _edges, surface_vertices = build_surface_topology(rest_tets)
    boundary = np.zeros(positions.shape[0], dtype=bool)
    boundary[np.asarray(surface_vertices)] = True

    boundary_values = solution.displacement_at(positions[boundary])
    boundary_conditions = assemble_dirichlet_boundary_conditions(
        rest_positions,
        [_selector_membership("mms_boundary", boundary)],
        [DirichletSpec("mms_boundary", "array")],
        dirichlet_values={"mms_boundary": boundary_values},
    )
    problem = assemble_problem(
        rest_positions,
        rest_tets,
        boundary_conditions,
        dt=1000.0,
        num_iterations=10,
        external_acceleration=(0.0, 0.0, 0.0),
        mu=_MU,
        lam=_LAM,
        density=_DENSITY,
        eps=1.0e-6,
        acceleration_enabled=True,
        chebyshev_rho=0.95,
    )
    if loading == "lumped":
        acceleration = lumped_load_acceleration(solution, positions, density=_DENSITY)
    else:
        acceleration = consistent_load_acceleration(
            solution, positions, tets, np.asarray(problem.topology.mass), density=_DENSITY
        )
    # The load is data, not solver configuration, so it is swapped into the assembled
    # problem rather than round-tripped through assemble_problem's validation again.
    import dataclasses

    problem = dataclasses.replace(
        problem,
        solver=dataclasses.replace(
            problem.solver, external_acceleration=jnp.asarray(acceleration)
        ),
    )
    final, _history = simulate(
        problem, initial_state(problem), num_steps=20, show_progress=False
    )
    reactions = np.asarray(reaction_forces(problem, final))
    residual = np.abs(reactions[~boundary]).max()
    load_scale = np.abs(np.asarray(problem.topology.mass)[:, None] * acceleration).max()
    polished = polish_problem(problem, np.asarray(final.position))
    volumes = np.abs(np.linalg.det(positions[tets][:, 1:] - positions[tets][:, :1])) / 6.0
    return {
        "element_size": float(np.cbrt(volumes.mean())),
        "norms": mms_error_norms(solution, positions, tets, polished.position),
        "residual_ratio": float(residual / load_scale),
        "polish_ratio": polished.gradient_ratio,
        "equilibrium_gap": polished.moved,
    }


def _mms_study(alpha, loading, seed, levels=_MMS_LEVELS):
    runs = [_run_mms(alpha, loading, seed, level) for level in levels]
    sizes = [run["element_size"] for run in runs]
    orders = {
        norm: fit_convergence_order(sizes, [run["norms"][norm] for run in runs])
        for norm in ("l2", "linf", "energy")
    }
    # Reported alongside the fit, never instead of it: scatter across consecutive pairs is
    # the honest error bar, and this suite has already had one real effect averaged out of
    # a single fitted number. See ``per_interval_orders``.
    intervals = {
        norm: per_interval_orders(sizes, [run["norms"][norm] for run in runs])
        for norm in ("l2", "linf", "energy")
    }
    return runs, orders, intervals


def _describe_study(runs, orders, intervals=None):
    lines = [
        f"    h={run['element_size']:.4f}: L2 {run['norms']['l2']:.4e} "
        f"Linf {run['norms']['linf']:.4e} energy {run['norms']['energy']:.4e} "
        f"(vbd residual/load {run['residual_ratio']:.2e}, "
        f"polish grad/load {run['polish_ratio']:.2e}, "
        f"vbd-to-equilibrium shift {run['equilibrium_gap']:.2e})"
        for run in runs
    ]
    lines.append(
        f"    observed orders: L2 {orders['l2']:.2f}, Linf {orders['linf']:.2f}, "
        f"energy {orders['energy']:.2f}"
    )
    if intervals is not None:
        for norm in ("l2", "linf", "energy"):
            pairs = ", ".join(f"{v:.2f}" for v in intervals[norm])
            lines.append(f"    per-interval {norm:>6}: {pairs}")
    return "\n".join(lines)


class RefinementFamilyTests(unittest.TestCase):
    """The properties of the committed generators that the MMS study stands on.

    Pinned as tests because each one silently degrades the study if it drifts: the
    abscissa (exactly h/2 per level), the geometry (exact volume), and shape
    regularity -- a hypothesis of the convergence theorem, not a detail. Letting
    element quality decay under a globally fixed octahedron diagonal took a measured
    L2 order from 1.89 to 1.40 on this suite's own meshes before it was caught, and
    every obvious check (volume, conformity, orientation) stayed green throughout.
    """

    def test_kuhn_seed_is_exact_and_single_class(self):
        """Six congruent tets per cell: exact volume, one aspect ratio (8.36), every
        element positively oriented. Better quality than any mesher delivers on a box
        (fTetWild: max aspect ~27 on the same domain), and exactly reproducible from
        the generator instead of committed as a binary artifact."""
        positions, tets = kuhn_box(_MMS_PRIMARY_SEED, extent=_MMS_BOX)
        cells = int(np.prod(_MMS_PRIMARY_SEED))
        self.assertEqual(positions.shape[0], int(np.prod([n + 1 for n in _MMS_PRIMARY_SEED])))
        self.assertEqual(tets.shape[0], 6 * cells)
        self.assertAlmostEqual(
            total_volume(positions, tets) / float(np.prod(_MMS_BOX)), 1.0, places=12
        )
        self.assertTrue((tet_orientations(positions, tets) > 0).all())
        aspects = aspect_ratios(positions, tets)
        self.assertLess(float(aspects.max() - aspects.min()), 1.0e-9)
        self.assertAlmostEqual(float(aspects.max()), 8.363, places=3)

    def test_subdivision_halves_h_exactly_and_preserves_quality(self):
        """Exactly h/2 per level, volume exact, orientation positive, aspect bounded:
        the controlled abscissa. The aspect bound is the shortest-diagonal rule doing
        its job -- a globally fixed diagonal walks the worst aspect 27 -> 38 -> 67 on
        real seeds while volume and conformity stay perfect, so this is the one place
        that regression would show."""
        family = _mms_family(_MMS_PRIMARY_SEED)
        volumes = [total_volume(p, t) for p, t in family]
        for volume in volumes[1:]:
            self.assertAlmostEqual(volume / volumes[0], 1.0, places=12)
        sizes = [float(np.cbrt(v / t.shape[0])) for v, (_p, t) in zip(volumes, family)]
        for coarse, fine in zip(sizes, sizes[1:]):
            self.assertAlmostEqual(fine / coarse, 0.5, places=12)
        aspects = [float(aspect_ratios(p, t).max()) for p, t in family]
        self.assertLess(max(aspects), aspects[0] * 1.2)
        for p, t in family:
            self.assertTrue((tet_orientations(p, t) > 0).all())


class ManufacturedSolutionValidationTests(unittest.TestCase):
    """MMS: the one test whose failure would indict the discretisation itself.

    The manufactured body force comes from the CONTINUUM equations (b = -Div P of the
    plain textbook energy in ``validation.manufactured``), never from the solver's
    discrete residual -- the independence argument lives in that module's docstring.
    Errors are measured at the exact discrete equilibrium (``validation.equilibrium``)
    on nested box families with exact h/2 refinement, so the abscissa is controlled and
    the solve contributes nothing; what remains is the discretisation, and its order
    under refinement is the verdict.

    The assertion policy states the norm with each claim, deliberately -- a previous
    round here concluded "the study is not under-converged" from L2 alone while it was
    false in L-infinity, the norm actually under investigation:

    * **L2 and the energy seminorm carry the assertions.** Theory says 2 and 1;
      measured across both seeds (six intervals): L2 fits 1.95 / 1.94 with intervals
      1.92-1.97, energy fits 0.97 / 0.97 with intervals 0.94-0.99. The energy seminorm
      is the strongest single result: it is the norm the Galerkin method provably
      minimises (Cea). Gates are two-sided -- an order well above theory is as
      suspicious as one below it; this family once read L2 2.51 through a broken
      abscissa, and that number was *flattering*, not better.
    * **L-infinity is reported per-interval as a diagnostic and never asserted as one
      fitted number.** Measured 1.26-1.39 here; it does not reach 2 in this h-range
      and that is classical O(h^2 |log h|) pointwise behaviour (the fTetWild-family
      errors fit C h^2 ln(1.55/h) to ~1%), not a defect. A loose per-interval gate
      (> 1.2 on the asymptotic intervals) still catches a first-order defect -- a
      wrong shape-function gradient, a mis-assembled load -- unambiguously.
    """

    def test_solves_equilibrate_and_the_polish_certifies_it(self):
        """The gate every convergence number below stands on, in two parts.

        The VBD residual says the production solver equilibrates on this case. It is a
        per-mesh gate ONLY: the ratio is normalised by max |m_i a_i|, a per-node load
        shrinking like h^3, so it legitimately grows under refinement (measured 1.7e-4
        on the coarsest level to 2.7e-2 on the finest) and must never be read as a
        cross-level convergence measure. The polish certificate is the real
        equilibrium statement: the measured state minimises the static energy to
        ~1e-11 of the load scale (gate at 1e-8), which is what entitles the error
        norms to be called discretisation-only."""
        for level in _MMS_LEVELS:
            run = _run_mms(_MMS_ALPHA_SMALL, "lumped", _MMS_PRIMARY_SEED, level)
            self.assertLess(
                run["residual_ratio"], 5.0e-2, f"level {level} did not equilibrate"
            )
            self.assertLess(
                run["polish_ratio"],
                1.0e-8,
                f"level {level}: polish stalled at {run['polish_ratio']:.2e}",
            )

    def test_l2_and_energy_orders_match_theory(self):
        """Primary family, measured: L2 fit 1.95 (intervals 1.93 / 1.97 / 1.94),
        energy fit 0.97 (0.95 / 0.99 / 0.98) against theoretical 2 and 1 -- the same
        values the standalone study measured (findings doc section 5: 1.95 +- 0.05 and
        0.99 +- 0.03 over six intervals, two seeds)."""
        runs, orders, intervals = _mms_study(
            _MMS_ALPHA_SMALL, "lumped", _MMS_PRIMARY_SEED
        )
        report = _describe_study(runs, orders, intervals)
        self.assertGreater(orders["l2"], 1.85, report)
        self.assertLess(orders["l2"], 2.15, report)
        self.assertGreater(orders["energy"], 0.90, report)
        self.assertLess(orders["energy"], 1.10, report)

    def test_orders_reproduce_on_an_independent_seed(self):
        """Same gates, different abscissa: the second family's levels interleave the
        primary's rather than repeating them, so agreement (measured: L2 1.94 vs 1.95,
        energy 0.97 vs 0.97) is a property of the discretisation, not of one family."""
        runs, orders, intervals = _mms_study(
            _MMS_ALPHA_SMALL, "lumped", _MMS_SECOND_SEED
        )
        report = _describe_study(runs, orders, intervals)
        self.assertGreater(orders["l2"], 1.85, report)
        self.assertLess(orders["l2"], 2.15, report)
        self.assertGreater(orders["energy"], 0.90, report)
        self.assertLess(orders["energy"], 1.10, report)

    def test_linf_is_a_per_interval_diagnostic_not_a_fitted_number(self):
        """L-infinity policy: report every interval, gate only the asymptotic ones,
        never fit. Measured intervals: primary 1.00 / 1.37 / 1.39, second seed
        1.26 / 1.33 / 1.37. The coarsest primary interval reads ~1.0 because its
        coarse mesh has seven interior vertices -- a max over seven samples is not yet
        a field maximum -- so the gate covers the last two intervals of each family,
        where a genuine first-order defect would still sit at ~1.0 on every interval
        and fail loudly. The distance from 2 on the gated intervals is expected
        O(h^2 |log h|) behaviour at these h, not a defect; asserting a fitted ~2 here
        would pin an unreachable number, and asserting the fit at all would average
        the honest scatter away."""
        for seed in (_MMS_PRIMARY_SEED, _MMS_SECOND_SEED):
            runs, orders, intervals = _mms_study(_MMS_ALPHA_SMALL, "lumped", seed)
            report = f"seed {seed}:\n" + _describe_study(runs, orders, intervals)
            for pair_order in intervals["linf"][-2:]:
                self.assertGreater(pair_order, 1.2, report)

    def test_lumped_loading_does_not_degrade_the_order(self):
        """The empirical answer to the load-weighting question: it does not degrade
        the order. Lumped loading is an O(h^2) quadrature of the consistent load --
        the same order as the displacement error -- so it *could* have polluted the
        observed rate. Measured on this controlled family: L2 1.94 lumped against 1.91
        consistent, energy 0.97 against 0.96, gaps smaller than the interval scatter
        of either. An earlier revision, measured on the fTetWild cylinder family,
        asserted that consistent beats lumped in L-infinity; re-measured on a
        controlled abscissa the gap vanished -- it was an artifact of that family's
        spacing, and asserting it would have pinned noise in place."""
        lumped_runs, lumped_orders, lumped_intervals = _mms_study(
            _MMS_ALPHA_SMALL, "lumped", _MMS_SECOND_SEED
        )
        consistent_runs, consistent_orders, consistent_intervals = _mms_study(
            _MMS_ALPHA_SMALL, "consistent", _MMS_SECOND_SEED
        )
        report = (
            "lumped:\n" + _describe_study(lumped_runs, lumped_orders, lumped_intervals)
            + "\nconsistent:\n"
            + _describe_study(consistent_runs, consistent_orders, consistent_intervals)
        )
        self.assertGreater(lumped_orders["l2"], 1.85, report)
        self.assertGreater(consistent_orders["l2"], 1.85, report)

    def test_nonlinear_regime_convergence_order(self):
        """Same field at ~13% strain: J spans a genuinely finite-strain range, so this
        exercises the full stable Neo-Hookean response, not its linearisation.
        Measured: L2 fit 1.94 (intervals 1.92 / 1.95 / 1.93), energy 0.97 -- second
        order survives the nonlinear regime intact, at the same per-level relative
        errors as the small-strain study."""
        runs, orders, intervals = _mms_study(
            _MMS_ALPHA_LARGE, "lumped", _MMS_SECOND_SEED
        )
        report = _describe_study(runs, orders, intervals)
        for run in runs:
            self.assertLess(run["residual_ratio"], 5.0e-2, report)
            self.assertLess(run["polish_ratio"], 1.0e-8, report)
        self.assertGreater(orders["l2"], 1.85, report)
        self.assertLess(orders["l2"], 2.15, report)
        self.assertGreater(orders["energy"], 0.90, report)
        self.assertLess(orders["energy"], 1.10, report)

    def test_two_independent_pipelines_agree_to_every_printed_digit(self):
        """The polish, validated the way it was first validated: two pipelines sharing
        no assembly code must converge to the same minimiser. Pipeline one is the
        production path (assemble_problem -> VBD warm start -> polish_problem, mass
        from setup.topology, boundary through the Dirichlet machinery). Pipeline two
        never touches the solver stack: lumped mass re-derived here in numpy, boundary
        values baked directly into the start configuration, and the initial guess is
        the exact-solution interpolant rather than a VBD state. Measured agreement is
        11-12 significant digits in all three norms; asserted at 1e-8 relative -- every
        digit either pipeline would ever print -- with three orders of headroom."""
        _require_x64()
        level = 2
        run = _run_mms(_MMS_ALPHA_SMALL, "lumped", _MMS_PRIMARY_SEED, level)
        solution = _mms_solution(_MMS_ALPHA_SMALL)
        rest_positions, rest_tets = _mms_family(_MMS_PRIMARY_SEED)[level]
        positions = np.asarray(rest_positions)
        tets = np.asarray(rest_tets)

        from diff_vbd.setup.topology import build_surface_topology

        _t, _e, surface_vertices = build_surface_topology(rest_tets)
        boundary = np.zeros(positions.shape[0], dtype=bool)
        boundary[np.asarray(surface_vertices)] = True

        volumes = (
            np.abs(np.linalg.det(positions[tets][:, 1:] - positions[tets][:, :1])) / 6.0
        )
        mass = np.zeros(positions.shape[0])
        np.add.at(mass, tets.ravel(), np.repeat(volumes / 4.0, 4))
        mass *= _DENSITY
        start = positions + solution.displacement_at(positions)
        direct = polish_to_equilibrium(
            positions,
            tets,
            mu=_MU,
            lam=_LAM,
            mass=mass,
            external_acceleration=lumped_load_acceleration(
                solution, positions, density=_DENSITY
            ),
            initial_position=start,
            free=~boundary,
        )
        self.assertLess(direct.gradient_ratio, 1.0e-8)
        direct_norms = mms_error_norms(solution, positions, tets, direct.position)
        for norm in ("l2", "linf", "energy"):
            ours, theirs = run["norms"][norm], direct_norms[norm]
            self.assertLess(
                abs(ours - theirs) / abs(ours),
                1.0e-8,
                f"{norm}: {ours!r} vs {theirs!r}",
            )


class IndentationLoadValidationTests(unittest.TestCase):
    """P(delta) for three tip shapes: the exponent is the signature under test.

    Flat punch, sphere and cone give exponents 1, 3/2 and 2 -- three distinct laws for
    how load grows with depth, set entirely by how the contact area grows. The exponent
    is deliberately the assertion: the magnitude carries the finite block, the bonded
    contact and the quantised patch edge, while the exponent survives all three.
    """

    def _assert_exponent(self, tip, tolerance):
        depths, loads = _run_indentation(tip)
        reference = _indentation_reference(tip)
        fitted = np.polyfit(np.log(depths), np.log(loads), 1)[0]
        self.assertAlmostEqual(
            fitted,
            reference.exponent,
            delta=tolerance,
            msg=(
                f"{tip}: fitted exponent {fitted:.3f} vs {reference.exponent}; "
                f"loads {[f'{load:.4g}' for load in loads]} at depths {depths}"
            ),
        )
        # The magnitude is asserted only loosely, as a units-and-sanity guard: the
        # measured-to-exact ratio absorbs the finite block and the bonded contact.
        for depth, load in zip(depths, loads):
            ratio = load / reference.load(depth)
            self.assertGreater(ratio, 0.6, f"{tip} at depth {depth}: ratio {ratio:.3f}")
            self.assertLess(ratio, 1.7, f"{tip} at depth {depth}: ratio {ratio:.3f}")

    def test_flat_punch_load_is_linear_in_depth(self):
        """Measured 0.996. The driven set is fixed, so the exponent is nearly exact by
        construction -- which is also true of the physical punch, and is precisely why
        Sneddon's flat-punch load is linear."""
        self._assert_exponent("flat_punch", tolerance=0.1)

    def test_sphere_load_follows_delta_to_the_three_halves(self):
        """Measured 1.571: the +0.07 is the finite block stiffening as the patch grows
        (the measured P/P_exact ratio climbs 1.16 -> 1.26 across the depths), not
        noise. Still less than half way to the neighbouring exponent."""
        self._assert_exponent("sphere", tolerance=0.15)

    def test_cone_load_follows_delta_squared(self):
        """Measured 2.18, and the excess is again the finite block: the ratio climbs
        1.13 -> 1.28 across the depths, and d(log ratio)/d(log delta) ~ 0.18 accounts
        for all of it. The tolerance is set above that systematic tilt; it still
        identifies the delta^2 law unambiguously, since the next exponent down is a
        full 0.5 away."""
        self._assert_exponent("cone", tolerance=0.25)


if __name__ == "__main__":
    unittest.main()
