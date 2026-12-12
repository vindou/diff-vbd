"""The cubic contact energy of the NeDO paper, and its wiring through the contact stack."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from _meshes import block_on_plane_problem
from diff_vbd import potential_energy
from diff_vbd.solver.contact.barrier import cubic_energy, cubic_stiffness, gap_energy
from diff_vbd.solver.contact.friction import contact_normal_force

TRUE = jnp.asarray(True)
FALSE = jnp.asarray(False)
D_HAT = jnp.asarray(1.0e-2)


def setUpModule():
    jax.config.update("jax_enable_x64", True)


class CubicEnergyTests(unittest.TestCase):
    def test_matches_the_paper_formula_inside_the_contact_radius(self):
        for gap in (0.009, 0.004, 0.0, -0.003):
            self.assertAlmostEqual(
                float(cubic_energy(jnp.asarray(gap), D_HAT, TRUE)),
                (1.0e-2 - gap) ** 3,
                places=18,
            )

    def test_is_zero_at_and_beyond_the_contact_radius(self):
        for gap in (1.0e-2, 0.02, 5.0):
            self.assertEqual(float(cubic_energy(jnp.asarray(gap), D_HAT, TRUE)), 0.0)

    def test_value_slope_and_curvature_vanish_at_activation(self):
        first = jax.grad(cubic_energy)
        second = jax.grad(first)
        just_inside = D_HAT * (1.0 - 1.0e-9)
        self.assertLess(abs(float(first(just_inside, D_HAT, TRUE))), 1.0e-18)
        self.assertLess(abs(float(second(just_inside, D_HAT, TRUE))), 1.0e-9)

    def test_is_finite_with_a_restoring_gradient_under_penetration(self):
        """The property the paper trains on: a penetrated state is an ordinary point."""
        gap = jnp.asarray(-0.5)
        value, slope = jax.value_and_grad(cubic_energy)(gap, D_HAT, TRUE)
        self.assertTrue(np.isfinite(float(value)))
        self.assertAlmostEqual(float(slope), -3.0 * (1.0e-2 + 0.5) ** 2, places=12)

    def test_inactive_slot_is_exactly_zero_in_value_and_gradient(self):
        value, slope = jax.value_and_grad(cubic_energy)(jnp.asarray(0.0), D_HAT, FALSE)
        self.assertEqual(float(value), 0.0)
        self.assertEqual(float(slope), 0.0)

    def test_gradient_matches_central_differences(self):
        gap, h = 3.0e-3, 1.0e-7
        numeric = (
            float(cubic_energy(jnp.asarray(gap + h), D_HAT, TRUE))
            - float(cubic_energy(jnp.asarray(gap - h), D_HAT, TRUE))
        ) / (2.0 * h)
        analytic = float(jax.grad(cubic_energy)(jnp.asarray(gap), D_HAT, TRUE))
        self.assertAlmostEqual(analytic, numeric, places=9)

    def test_default_stiffness_is_a_multiple_of_inertia_at_touching(self):
        kappa = cubic_stiffness(average_mass=2.0, dt=0.01, d_hat=1.0e-2, ratio=1.0)
        self.assertAlmostEqual(6.0 * kappa * 1.0e-2, 2.0 / 0.01**2, places=6)
        default = cubic_stiffness(average_mass=2.0, dt=0.01, d_hat=1.0e-2)
        self.assertAlmostEqual(default / kappa, 100.0, places=9)

    def test_default_stiffness_carries_a_resting_column(self):
        # The most the band can push with is 3 * kappa * d_hat**2 per vertex. With
        # d_hat of the order of g * dt**2 that must be many vertices' weight, or a
        # resting body is pressed flat against its support.
        mass, dt, d_hat, g = 2.0, 0.02, 1.0e-2, 9.81
        kappa = cubic_stiffness(average_mass=mass, dt=dt, d_hat=d_hat)
        self.assertGreater(3.0 * kappa * d_hat**2, 50.0 * mass * g)


class DispatchTests(unittest.TestCase):
    def test_cubic_overrides_the_barrier_flag(self):
        gap = jnp.asarray(4.0e-3)
        for use_barrier in (TRUE, FALSE):
            self.assertEqual(
                float(gap_energy(use_barrier, TRUE, gap, D_HAT, TRUE)),
                float(cubic_energy(gap, D_HAT, TRUE)),
            )

    def test_problem_assembly_selects_the_cubic_model(self):
        problem = block_on_plane_problem(contact_model="cubic")
        self.assertTrue(bool(problem.contact.params.use_cubic))
        self.assertFalse(bool(problem.contact.params.use_barrier))
        legacy = block_on_plane_problem()
        self.assertFalse(bool(legacy.contact.params.use_cubic))
        self.assertTrue(bool(legacy.contact.params.use_barrier))

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            block_on_plane_problem(contact_model="quartic")

    def test_friction_normal_force_follows_the_cubic_energy(self):
        """Friction is bounded by the normal force the solve *applies*; with the cubic
        energy in force that is ``3 kappa (d_hat - g)**2``, not the barrier's."""
        problem = block_on_plane_problem(contact_model="cubic", contact_friction_mu=0.5)
        params = problem.contact.params
        gap = jnp.asarray(2.0e-3)
        expected = 3.0 * float(params.kappa) * (float(params.d_hat) - 2.0e-3) ** 2
        self.assertAlmostEqual(
            float(contact_normal_force(params, gap, TRUE)) / expected, 1.0, places=12
        )

    def test_whole_mesh_energy_is_the_sum_of_per_vertex_cubics(self):
        # At the rest shape the elastic energy is exactly zero, so E is contact alone.
        problem = block_on_plane_problem(contact_model="cubic")
        positions = problem.mesh.rest_positions
        params = problem.contact.params
        depth = np.maximum(float(params.d_hat) - np.asarray(positions)[:, 2], 0.0)
        expected = float(params.kappa) * np.sum(depth**3)
        actual = float(potential_energy(problem, positions, positions + 0.0))
        self.assertAlmostEqual(actual / expected, 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
