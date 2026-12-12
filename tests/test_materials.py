"""The constitutive laws beyond Neo-Hookean, each in its inversion-stable form.

Three kinds of evidence, in order of independence:

* properties any correct stable law must have (zero rest stress, Hooke's law at small
  strain, frame indifference, finite derivatives everywhere, no stable point collapse),
  which test the shared construction without reference to any formula for it;
* plain NumPy references that get the model constants from hand-written invariant
  partials, where the solver gets them by autodiff in F;
* identities between laws that take different code paths (Ogden through eigenvalues
  against the same energy written as a polynomial in the invariants).
"""

import dataclasses
import unittest
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from _meshes import cantilever_problem
from diff_vbd import initial_state, simulate
from diff_vbd.config.loader import _parse_material_config
from diff_vbd.model import MaterialParams
from diff_vbd.solver import constitutive
from diff_vbd.solver.materials import (
    energy_density,
    stable_neo_hookean_energy_density,
    tet_energy,
)
from diff_vbd.validation.analytical import (
    arruda_boyce_reference_terms,
    gent_reference_terms,
    linear_elastic_energy_density,
    ogden_reference_terms,
    polynomial_reference_terms,
    stable_law_reference,
    stable_st_venant_kirchhoff_reference,
)

_MU = 1.0e5
_LAM = 4.0e5

_POLYNOMIAL = [[0.0, 0.2, 0.03], [0.5, 0.04, 0.0], [0.06, 0.0, 0.0]]
_OGDEN = ([1.3, 0.012, -0.02], [1.3, 5.0, -2.0])


def setUpModule():
    jax.config.update("jax_enable_x64", True)


def _laws():
    return {
        "neo_hookean": constitutive.neo_hookean(),
        "mooney_rivlin": constitutive.mooney_rivlin(0.3, 0.1),
        "yeoh": constitutive.yeoh(1.0, -0.05, 0.01),
        "polynomial": constitutive.Polynomial(coefficients=jnp.asarray(_POLYNOMIAL)),
        "arruda_boyce": constitutive.arruda_boyce(8.0),
        "gent": constitutive.gent(30.0),
        "ogden": constitutive.ogden(*_OGDEN),
        "st_venant_kirchhoff": constitutive.st_venant_kirchhoff(),
    }


def _material(law, dtype=jnp.float64):
    cast = lambda leaf: jnp.asarray(leaf, dtype=dtype)  # noqa: E731
    return MaterialParams(
        mu=cast(_MU),
        lam=cast(_LAM),
        density=cast(1.0),
        law=jax.tree_util.tree_map(cast, law),
    )


_rng = np.random.default_rng(7)
_ROTATION = np.linalg.qr(_rng.normal(size=(3, 3)))[0]
_ROTATION *= np.sign(np.linalg.det(_ROTATION))

_CASES = {
    "rest": np.eye(3),
    "uniaxial stretch": np.diag([1.1, 1.0, 1.0]),
    "two equal stretches": np.diag([1.2, 1.2, 0.9]),
    "triaxial": np.diag([1.5, 0.8, 0.9]),
    "compressed below the stretch floor": np.diag([0.3, 1.0, 1.1]),
    "past the Gent limit": np.diag([7.0, 1.0, 1.0]),
    "shear": np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    "rotated": _ROTATION @ np.diag([1.3, 0.7, 1.1]),
    "general": np.eye(3) + 0.3 * _rng.normal(size=(3, 3)),
    "inverted": np.diag([-1.1, 1.0, 1.0]),
    "mirrored": np.diag([-1.0, 1.0, 1.0]),
    "plane": np.diag([1.0, 1.0, 0.0]),
    "line": np.diag([1.0, 0.0, 0.0]),
    "point": np.zeros((3, 3)),
}


def _energy(material):
    return lambda f: energy_density(material, f)


class StableConstructionTests(unittest.TestCase):
    """What every law must satisfy, whatever its formula."""

    def test_neo_hookean_preset_is_the_existing_stable_neo_hookean(self):
        """The shared construction, given ``f = I1 - 3``, must land on the hand-written law:
        same origin term, same 4/3 and 5/6 remapping, same alpha."""
        material = _material(constitutive.neo_hookean())
        existing = _material(None)
        for name, gradient in _CASES.items():
            with self.subTest(case=name):
                f = jnp.asarray(gradient)
                np.testing.assert_allclose(
                    float(energy_density(material, f)),
                    float(stable_neo_hookean_energy_density(existing, f)),
                    rtol=1e-11,
                    atol=1e-10 * _MU,
                )

    def test_default_material_still_dispatches_to_the_hand_written_law(self):
        f = jnp.asarray(_CASES["general"])
        self.assertEqual(
            float(energy_density(_material(None), f)),
            float(stable_neo_hookean_energy_density(_material(None), f)),
        )

    def test_rest_state_has_zero_energy_and_zero_stress(self):
        for name, law in _laws().items():
            with self.subTest(law=name):
                energy = _energy(_material(law))
                self.assertEqual(float(energy(jnp.eye(3))), 0.0)
                stress = np.asarray(jax.grad(energy)(jnp.eye(3)))
                self.assertLess(np.abs(stress).max(), 1e-9 * _MU)

    def test_rest_hessian_is_hookes_law_in_the_physical_lame_parameters(self):
        """The rest Hessian contracted with a strain must be twice the linear-elastic
        energy in ``mu`` and ``lam`` as given, and blind to an infinitesimal rotation."""
        rng = np.random.default_rng(3)
        for name, law in _laws().items():
            hessian = np.asarray(jax.hessian(_energy(_material(law)))(jnp.eye(3)))
            for trial in range(3):
                with self.subTest(law=name, trial=trial):
                    raw = rng.normal(size=(3, 3))
                    strain, spin = 0.5 * (raw + raw.T), 0.5 * (raw - raw.T)
                    quadratic = np.einsum("ij,ijkl,kl->", strain, hessian, strain)
                    hooke = 2.0 * _MU * np.sum(strain**2) + _LAM * np.trace(strain) ** 2
                    np.testing.assert_allclose(quadratic, hooke, rtol=1e-9)
                    rotation = np.einsum("ij,ijkl,kl->", spin, hessian, spin)
                    self.assertLess(abs(rotation), 1e-9 * hooke)

    def test_small_strain_energy_converges_to_linear_elasticity_at_first_order(self):
        direction = np.array([[1.0, 0.5, 0.0], [0.5, -0.3, 0.0], [0.0, 0.0, 0.2]])
        for name, law in _laws().items():
            with self.subTest(law=name):
                energy = _energy(_material(law))
                errors = []
                for eps in (1e-3, 1e-4, 1e-5):
                    gradient = np.eye(3) + eps * direction
                    linear = linear_elastic_energy_density(_MU, _LAM, gradient)
                    errors.append(abs(float(energy(jnp.asarray(gradient))) - linear) / linear)
                for coarse, fine in zip(errors, errors[1:]):
                    self.assertAlmostEqual(coarse / fine, 10.0, delta=1.0)

    def test_energy_and_two_derivatives_are_finite_for_every_deformation(self):
        """Inversion stability: no singularity, no filter. Includes the rest state, where
        the three stretches coincide and autodiff through an eigensolver returns NaN."""
        for name, law in _laws().items():
            energy = _energy(_material(law))
            for case, gradient in _CASES.items():
                with self.subTest(law=name, case=case):
                    f = jnp.asarray(gradient)
                    self.assertTrue(np.isfinite(float(energy(f))))
                    self.assertTrue(np.all(np.isfinite(np.asarray(jax.grad(energy)(f)))))
                    self.assertTrue(np.all(np.isfinite(np.asarray(jax.hessian(energy)(f)))))

    def test_energy_is_frame_indifferent_and_isotropic(self):
        for name, law in _laws().items():
            energy = _energy(_material(law))
            for case in ("triaxial", "general", "inverted", "compressed below the stretch floor"):
                with self.subTest(law=name, case=case):
                    f = _CASES[case]
                    base = float(energy(jnp.asarray(f)))
                    for moved in (_ROTATION @ f, f @ _ROTATION):
                        np.testing.assert_allclose(
                            float(energy(jnp.asarray(moved))), base, rtol=1e-10
                        )

    def test_a_mirrored_element_is_not_a_rest_state(self):
        """Reflection has C = I, so the distortion energy alone cannot see it. The J term
        must: positive energy and a nonzero restoring stress."""
        for name, law in _laws().items():
            with self.subTest(law=name):
                energy = _energy(_material(law))
                mirrored = jnp.asarray(_CASES["mirrored"])
                self.assertGreater(float(energy(mirrored)), 0.1 * _LAM)
                self.assertGreater(
                    np.abs(np.asarray(jax.grad(energy)(mirrored))).max(), 0.1 * _LAM
                )

    def test_a_point_crushed_element_is_not_a_stable_equilibrium(self):
        """The origin term: the Hessian at F = 0 has no positive eigenvalue, and where the
        term is active it is exactly zero."""
        for name, law in _laws().items():
            with self.subTest(law=name):
                material = _material(law)
                hessian = np.asarray(jax.hessian(_energy(material))(jnp.zeros((3, 3))))
                eigenvalues = np.linalg.eigvalsh(hessian.reshape(9, 9))
                self.assertLess(eigenvalues.max(), 1e-8 * _MU)
                origin = float(constitutive.model_constants(material, jnp.float64).origin)
                if origin > 0.0:
                    self.assertLess(np.abs(eigenvalues).max(), 1e-8 * _MU)

    def test_float32_resolves_the_energy_near_rest(self):
        """The reason every strain measure is built from F - I."""
        gradient = np.eye(3) + 1e-3 * np.array(
            [[1.0, 0.5, 0.0], [0.5, -0.3, 0.0], [0.0, 0.0, 0.2]]
        )
        for name, law in _laws().items():
            with self.subTest(law=name):
                exact = float(energy_density(_material(law), jnp.asarray(gradient)))
                single = float(
                    energy_density(
                        _material(law, jnp.float32),
                        jnp.asarray(gradient, dtype=jnp.float32),
                    )
                )
                np.testing.assert_allclose(single, exact, rtol=1e-2)

    def test_an_inverted_tetrahedron_returns_to_rest(self):
        """One vertex pushed through the opposite face, the other three held: projected
        Newton on the tet energy must bring it back for every law."""
        rest = jnp.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        steps = 0.5 ** jnp.arange(24)
        for name, law in _laws().items():
            with self.subTest(law=name):
                material = _material(law)

                def energy(vertex):
                    return tet_energy(material, rest, rest.at[3].set(vertex))

                @jax.jit
                def newton(vertex):
                    values, vectors = jnp.linalg.eigh(jax.hessian(energy)(vertex))
                    values = jnp.maximum(jnp.abs(values), 1e-6 * _MU)
                    direction = -vectors @ ((vectors.T @ jax.grad(energy)(vertex)) / values)
                    candidates = vertex + steps[:, None] * direction
                    energies = jax.vmap(energy)(candidates)
                    best = jnp.argmin(energies)
                    return jnp.where(energies[best] < energy(vertex), candidates[best], vertex)

                vertex = jnp.asarray([0.3, 0.2, -0.8])
                for _ in range(200):
                    vertex = newton(vertex)
                np.testing.assert_allclose(np.asarray(vertex), [0.0, 0.0, 1.0], atol=1e-6)


class ReferenceTests(unittest.TestCase):
    """Against the plain forms in ``validation.analytical``."""

    def _compare(self, law, terms):
        distortion, expansion, origin = terms
        energy = _energy(_material(law))
        for name, gradient in _CASES.items():
            with self.subTest(case=name):
                reference = stable_law_reference(
                    _MU,
                    _LAM,
                    gradient,
                    distortion=distortion,
                    rest_expansion=expansion,
                    origin=origin,
                )
                np.testing.assert_allclose(
                    float(energy(jnp.asarray(gradient))),
                    reference,
                    rtol=1e-9,
                    atol=1e-9 * _MU,
                )

    def test_polynomial_family(self):
        laws = _laws()
        cases = {
            "mooney_rivlin": [[0.0, 0.1], [0.3, 0.0]],
            "yeoh": [[0.0], [1.0], [-0.05], [0.01]],
            "polynomial": _POLYNOMIAL,
        }
        for name, coefficients in cases.items():
            with self.subTest(law=name):
                self._compare(laws[name], polynomial_reference_terms(coefficients))

    def test_arruda_boyce_series(self):
        self._compare(constitutive.arruda_boyce(8.0), arruda_boyce_reference_terms(8.0))

    def test_gent(self):
        self._compare(constitutive.gent(30.0), gent_reference_terms(30.0))

    def test_ogden(self):
        self._compare(constitutive.ogden(*_OGDEN), ogden_reference_terms(*_OGDEN))

    def test_st_venant_kirchhoff(self):
        energy = _energy(_material(constitutive.st_venant_kirchhoff()))
        for name, gradient in _CASES.items():
            with self.subTest(case=name):
                np.testing.assert_allclose(
                    float(energy(jnp.asarray(gradient))),
                    stable_st_venant_kirchhoff_reference(_MU, _LAM, gradient),
                    rtol=1e-10,
                    atol=1e-10 * _MU,
                )


class CrossLawTests(unittest.TestCase):
    def _assert_same(self, first, second, cases=_CASES, rtol=1e-8):
        one, two = _energy(_material(first)), _energy(_material(second))
        for name in cases:
            with self.subTest(case=name):
                f = jnp.asarray(_CASES[name])
                scale = _LAM
                for derivative in (lambda e: e, jax.grad, jax.hessian):
                    np.testing.assert_allclose(
                        np.asarray(derivative(one)(f)),
                        np.asarray(derivative(two)(f)),
                        rtol=rtol,
                        atol=rtol * scale,
                    )

    def test_ogden_with_even_exponents_is_a_polynomial_in_the_invariants(self):
        """``s^2`` sums to ``I1`` and ``s^4`` to ``I1^2 - 2 I2``, so these two laws are the
        same energy through unrelated code: eigenvalues with a custom derivative rule on one
        side, plain invariants on the other. Energy, stress and Hessian must all agree,
        including at rest and wherever stretches repeat."""
        self._assert_same(
            constitutive.ogden([1.0], [2.0]), constitutive.neo_hookean()
        )
        # 1/2 (I1 - 3) + 0.5/4 (I1^2 - 2 I2 - 3), re-expanded about I1 = I2 = 3.
        self._assert_same(
            constitutive.ogden([1.0, 0.5], [2.0, 4.0]),
            constitutive.Polynomial(
                coefficients=jnp.asarray([[0.0, -0.25], [1.25, 0.0], [0.125, 0.0]])
            ),
        )

    def test_gent_with_a_distant_limit_is_neo_hookean(self):
        self._assert_same(
            constitutive.gent(1.0e9),
            constitutive.neo_hookean(),
            cases=("rest", "uniaxial stretch", "triaxial", "shear", "inverted"),
            rtol=1e-6,
        )

    def test_ogden_hessian_matches_differences_of_the_stress(self):
        """The spectral derivative rule, checked against finite differences of the stress
        at a generic state and at states with two and three equal stretches."""
        energy = _energy(_material(constitutive.ogden(*_OGDEN)))
        stress = jax.jit(jax.grad(energy))
        step = 1e-6
        for name in ("rest", "two equal stretches", "general", "inverted"):
            with self.subTest(case=name):
                f = np.asarray(_CASES[name], dtype=np.float64)
                hessian = np.asarray(jax.hessian(energy)(jnp.asarray(f)))
                differences = np.zeros_like(hessian)
                for i in range(3):
                    for j in range(3):
                        bump = np.zeros((3, 3))
                        bump[i, j] = step
                        differences[:, :, i, j] = (
                            np.asarray(stress(jnp.asarray(f + bump)))
                            - np.asarray(stress(jnp.asarray(f - bump)))
                        ) / (2.0 * step)
                np.testing.assert_allclose(
                    hessian, differences, rtol=1e-5, atol=1e-5 * np.abs(hessian).max()
                )

    def test_gent_continuation_is_twice_continuous_at_the_threshold(self):
        energy = _energy(_material(constitutive.gent(30.0)))
        stretch = np.sqrt(28.0)  # I1 - 3 = 27 = 0.9 Jm under uniaxial stretch
        below, above = (
            np.asarray(jax.hessian(energy)(jnp.diag(jnp.asarray([stretch + d, 1.0, 1.0]))))
            for d in (-1e-7, 1e-7)
        )
        np.testing.assert_allclose(below, above, rtol=1e-5, atol=1e-5 * np.abs(below).max())

    def test_energy_is_differentiable_in_the_law_parameters(self):
        """Material gradients go through the model constants and, for Ogden, through the
        parameter half of the spectral rule."""
        f = jnp.asarray(_CASES["general"])

        def ogden_energy(exponents):
            law = constitutive.ogden(jnp.asarray(_OGDEN[0]), exponents)
            return energy_density(_material(law), f)

        exponents = jnp.asarray(_OGDEN[1])
        gradient = np.asarray(jax.grad(ogden_energy)(exponents))
        step = 1e-6
        for index in range(3):
            bump = np.zeros(3)
            bump[index] = step
            difference = (
                float(ogden_energy(exponents + bump)) - float(ogden_energy(exponents - bump))
            ) / (2.0 * step)
            np.testing.assert_allclose(gradient[index], difference, rtol=1e-5)


class MaterialSetupTests(unittest.TestCase):
    def test_the_test_laws_pass_the_assembly_checks(self):
        for name, law in _laws().items():
            with self.subTest(law=name):
                errors, issues = constitutive.material_issues(_material(law))
                self.assertEqual(errors, [])
                self.assertEqual(issues, [])

    def test_a_law_with_no_shear_stiffness_is_rejected(self):
        errors, _ = constitutive.material_issues(
            _material(constitutive.mooney_rivlin(-0.3, 0.1))
        )
        self.assertTrue(any("shear" in error for error in errors))

    def test_a_law_the_origin_term_uses_up_is_rejected_for_that_reason(self):
        """The law has shear stiffness of its own; the stable form's origin term takes more."""
        for law, hint in (
            (constitutive.ogden([1.0], [1.0]), "stretch_floor"),
            (constitutive.yeoh(1.0, 0.0, 0.12), "origin term"),
        ):
            errors, _ = constitutive.material_issues(_material(law))
            self.assertEqual(len(errors), 1)
            self.assertIn("the stable form cannot represent this law", errors[0])
            self.assertIn(hint, errors[0])
            self.assertNotIn("is not positive", errors[0])
        # The same Ogden term with a higher floor has a smaller origin term and passes.
        self.assertEqual(
            constitutive.material_issues(_material(constitutive.ogden([1.0], [1.0], 0.9))),
            ([], []),
        )

    def test_a_shear_modulus_that_is_not_positive_is_rejected(self):
        for mu in (0.0, -1.0):
            material = dataclasses.replace(
                _material(constitutive.mooney_rivlin(0.3, 0.1)), mu=jnp.asarray(mu)
            )
            errors, _ = constitutive.material_issues(material)
            self.assertTrue(any("material.mu must be positive" in error for error in errors))
        # A negative modulus on a law with negative stiffness would otherwise cancel out.
        material = dataclasses.replace(
            _material(constitutive.mooney_rivlin(-0.3, 0.1)), mu=jnp.asarray(-1.0)
        )
        self.assertTrue(constitutive.material_issues(material)[0])

    def test_an_energy_that_falls_below_rest_is_reported(self):
        """Yeoh with a negative leading coefficient: no second minimum up to stretch 3, and
        unbounded below beyond it."""
        errors, issues = constitutive.material_issues(_material(constitutive.yeoh(1.0, -0.1, 0.0)))
        self.assertEqual(errors, [])
        self.assertTrue(any("falls below its rest value" in issue for issue in issues), issues)

    def test_constructors_reject_parameters_that_cannot_work(self):
        with self.assertRaisesRegex(ValueError, "match in length"):
            constitutive.ogden([1.0, 0.5], [2.0])
        with self.assertRaisesRegex(ValueError, "nonzero"):
            constitutive.ogden([1.0], [0.0])
        with self.assertRaisesRegex(ValueError, "stretch_floor"):
            constitutive.ogden([1.0], [2.0], 1.5)
        with self.assertRaisesRegex(ValueError, "fraction"):
            constitutive.gent(30.0, 1.0)
        with self.assertRaisesRegex(ValueError, "limit"):
            constitutive.gent(0.0)
        # Traced values are not inspected: the constructors stay usable under jax.grad.
        jax.grad(lambda limit: constitutive.gent(limit).limit)(30.0)

    def test_config_parses_each_model(self):
        cases = {
            "mooney_rivlin": {"c10": 3.0e4, "c01": 1.0e4},
            "yeoh": {"c10": 5.0e4, "c20": -1.0e3, "c30": 50.0},
            "polynomial": {"coefficients": [[0.0, 1.0e4], [3.0e4, 0.0]]},
            "arruda_boyce": {"chain_segments": 8.0, "mu": 1.0e5},
            "gent": {"limit": 30.0, "mu": 1.0e5},
            "ogden": {"moduli": [6.3e5, 1.2e3, -1.0e4], "exponents": [1.3, 5.0, -2.0]},
            "st_venant_kirchhoff": {"mu": 1.0e5},
        }
        for model, parameters in cases.items():
            with self.subTest(model=model):
                config = _parse_material_config(
                    {"model": model, "lam": 4.0e5, "density": 1.0, **parameters}
                )
                self.assertEqual(config.model, model)
                self.assertEqual(config.law().name, constitutive.model_name(_material(config.law())))
                self.assertGreater(config.mu, 0.0)

    def test_config_derives_the_shear_modulus_from_textbook_coefficients(self):
        config = _parse_material_config(
            {"model": "mooney_rivlin", "c10": 3.0e4, "c01": 1.0e4, "lam": 4.0e5, "density": 1.0}
        )
        self.assertAlmostEqual(config.mu, 8.0e4)
        ogden = _parse_material_config(
            {"model": "ogden", "moduli": [2.0, 4.0], "exponents": [2.0, -1.0], "lam": 9.0, "density": 1.0}
        )
        self.assertAlmostEqual(ogden.mu, 0.0)  # 1/2 (4 - 4): rejected later, at assembly

    def test_config_keeps_the_default_model_and_rejects_bad_input(self):
        default = _parse_material_config({"mu": 1.0, "lam": 2.0, "density": 1.0})
        self.assertEqual(default.model, "stable_neo_hookean")
        self.assertIsNone(default.law())
        with self.assertRaisesRegex(ValueError, "material.model"):
            _parse_material_config({"model": "rubber", "mu": 1.0, "lam": 2.0, "density": 1.0})
        with self.assertRaisesRegex(ValueError, "does not take"):
            _parse_material_config({"mu": 1.0, "lam": 2.0, "density": 1.0, "c10": 1.0})
        with self.assertRaisesRegex(ValueError, "requires material.limit"):
            _parse_material_config({"model": "gent", "mu": 1.0, "lam": 2.0, "density": 1.0})
        with self.assertRaisesRegex(ValueError, "material.mu"):
            _parse_material_config({"model": "gent", "limit": 30.0, "lam": 2.0, "density": 1.0})

    def test_solver_runs_with_a_law_and_gives_a_different_answer(self):
        """End to end through assembly, the VBD local Hessians and the line search."""
        tips = {}
        for name, law in (("default", None), ("ogden", constitutive.ogden(*_OGDEN))):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                problem = cantilever_problem(material_law=law)
            _, history = simulate(problem, initial_state(problem), 5, show_progress=False)
            positions = np.asarray(history.position)
            self.assertTrue(np.all(np.isfinite(positions)))
            tips[name] = positions[-1, -1]
        self.assertLess(tips["ogden"][2], np.asarray(problem.mesh.rest_positions)[-1, 2])
        self.assertGreater(np.abs(tips["ogden"] - tips["default"]).max(), 0.0)


if __name__ == "__main__":
    unittest.main()
