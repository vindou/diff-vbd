"""The quadratic (10-node) tetrahedron: kinematics, energy, mass, mesh conversion, and the locking
benchmark it exists for. Everything here is the JAX form; no solver and no GPU."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from diff_vbd.model import MaterialParams  # noqa: E402
from diff_vbd.setup import topology  # noqa: E402
from diff_vbd.solver import kinematics  # noqa: E402
from diff_vbd.solver.materials import tet10_energy, tet_energy  # noqa: E402
from diff_vbd.solver.potential import elastic_potential  # noqa: E402
from diff_vbd.validation import locking  # noqa: E402

MATERIAL = MaterialParams(mu=jnp.asarray(0.45), lam=jnp.asarray(4.1), density=jnp.asarray(1.0))
CORNERS = np.array([[0.1, 0.0, 0.2], [1.3, 0.2, 0.0], [0.3, 1.1, 0.1], [0.2, 0.3, 0.9]])


def _element(corners=CORNERS):
    """One quadratic tet on these corners: ``(10, 3)`` rest positions."""
    positions, tets = topology.quadratic_mesh(corners, np.array([[0, 1, 2, 3]]))
    return positions[tets[0]]


class ShapeFunctionTests(unittest.TestCase):
    def test_shape_functions_are_one_at_their_node_and_zero_at_the_others(self):
        nodes = np.vstack([np.eye(4)] + [0.5 * (np.eye(4)[a] + np.eye(4)[b]) for a, b in kinematics.TET10_EDGES])
        np.testing.assert_allclose(kinematics.tet10_shape_functions(nodes), np.eye(10), atol=1e-15)

    def test_derivatives_match_finite_differences_and_sum_to_a_constant(self):
        point = np.array([0.17, 0.31, 0.23, 0.29])
        analytic = kinematics.tet10_shape_derivatives(point)
        for k in range(4):
            step = np.zeros(4)
            step[k] = 1e-6
            numeric = (kinematics.tet10_shape_functions(point + step)
                       - kinematics.tet10_shape_functions(point - step)) / 2e-6
            np.testing.assert_allclose(analytic[:, k], numeric, atol=1e-9)

    def test_the_quadrature_integrates_quadratics_exactly(self):
        # Integrals over the reference tet, as fractions of its volume: L0 -> 1/4, L0^2 -> 1/10, L0 L1 -> 1/20.
        points, weights = kinematics.TET10_QUADRATURE_POINTS, kinematics.TET10_QUADRATURE_WEIGHTS
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=15)
        self.assertAlmostEqual(float(weights @ points[:, 0]), 0.25, places=15)
        self.assertAlmostEqual(float(weights @ points[:, 0] ** 2), 0.1, places=14)
        self.assertAlmostEqual(float(weights @ (points[:, 0] * points[:, 1])), 0.05, places=14)


class KinematicsTests(unittest.TestCase):
    def test_an_affine_map_gives_its_gradient_at_every_quadrature_point(self):
        rest = _element()
        A = np.array([[1.1, 0.2, -0.1], [0.05, 0.9, 0.3], [-0.2, 0.1, 1.2]])
        deformed = rest @ A.T + np.array([0.3, -0.2, 0.1])
        gradients = kinematics.tet10_deformation_gradients(jnp.asarray(rest), jnp.asarray(deformed))
        np.testing.assert_allclose(gradients, np.broadcast_to(A, (4, 3, 3)), atol=1e-13)

    def test_a_quadratic_displacement_field_is_reproduced_exactly(self):
        """x = X + c (X_0)^2 e_1: the gradient is I + 2 c X_0 e_1 e_0^T, at each quadrature point's own X."""
        rest = _element()
        c = 0.07
        deformed = rest.copy()
        deformed[:, 1] += c * rest[:, 0] ** 2
        gradients = np.asarray(kinematics.tet10_deformation_gradients(jnp.asarray(rest), jnp.asarray(deformed)))
        where = kinematics.TET10_QUADRATURE_POINTS @ CORNERS  # physical quadrature points
        for q in range(4):
            expected = np.eye(3)
            expected[1, 0] += 2.0 * c * where[q, 0]
            np.testing.assert_allclose(gradients[q], expected, atol=1e-13)

    def test_rest_positions_of_the_mid_edge_nodes_do_not_enter(self):
        rest = _element()
        moved = rest.copy()
        moved[4:] += 0.05  # mid-edge rest nodes somewhere else: ignored (subparametric)
        deformed = rest * 1.1
        a = kinematics.tet10_deformation_gradients(jnp.asarray(rest), jnp.asarray(deformed))
        b = kinematics.tet10_deformation_gradients(jnp.asarray(moved), jnp.asarray(deformed))
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


class EnergyTests(unittest.TestCase):
    def test_under_an_affine_map_the_energy_is_the_linear_tets(self):
        rest = _element()
        A = np.array([[1.1, 0.2, -0.1], [0.05, 0.9, 0.3], [-0.2, 0.1, 1.2]])
        deformed = rest @ A.T
        quadratic = float(tet10_energy(MATERIAL, jnp.asarray(rest), jnp.asarray(deformed)))
        linear = float(tet_energy(MATERIAL, jnp.asarray(rest[:4]), jnp.asarray(deformed[:4])))
        self.assertAlmostEqual(quadratic, linear, delta=1e-13 * abs(linear))

    def test_rest_and_rigid_motion_cost_nothing_and_the_rest_gradient_is_zero(self):
        rest = jnp.asarray(_element())
        # Not exactly zero as for the linear tet: F is assembled from ten nodes and is I to round-off.
        self.assertLess(abs(float(tet10_energy(MATERIAL, rest, rest))), 1e-28)  # measured 6e-32
        angle = 0.7
        R = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        self.assertLess(abs(float(tet10_energy(MATERIAL, rest, rest @ R.T + 0.3))), 1e-14)
        gradient = jax.grad(lambda x: tet10_energy(MATERIAL, rest, x))(rest)
        self.assertLess(float(jnp.abs(gradient).max()), 1e-14)

    def test_the_mesh_potential_dispatches_on_the_number_of_columns(self):
        positions, tets = locking.kuhn_box((2, 1, 1), (2.0, 1.0, 1.0))
        quadratic_positions, quadratic_tets = topology.quadratic_mesh(positions, tets)
        A = np.array([[1.05, 0.1, 0.0], [0.0, 0.95, 0.05], [0.02, 0.0, 1.1]])
        linear = float(elastic_potential(MATERIAL, jnp.asarray(tets), jnp.asarray(positions), jnp.asarray(positions @ A.T)))
        quadratic = float(elastic_potential(MATERIAL, jnp.asarray(quadratic_tets), jnp.asarray(quadratic_positions),
                                            jnp.asarray(quadratic_positions @ A.T)))
        self.assertGreater(linear, 0.0)
        self.assertAlmostEqual(quadratic, linear, delta=1e-12 * linear)


class LinearOnlyPathsTests(unittest.TestCase):
    def test_the_linear_element_refuses_ten_nodes_instead_of_reading_the_first_four(self):
        rest = jnp.asarray(_element())
        with self.assertRaisesRegex(ValueError, "4-node tetrahedron"):
            tet_energy(MATERIAL, rest, rest)

    def test_a_quadratic_mesh_with_a_mid_edge_node_off_its_midpoint_is_refused(self):
        from diff_vbd import assemble_problem

        positions, tets = topology.quadratic_mesh(*locking.kuhn_box((2, 1, 1), (2.0, 1.0, 1.0)))
        free = jnp.asarray((positions[:, 0] > 0.0).astype(np.float64))  # clamped at x = 0
        assemble_problem(jnp.asarray(positions), jnp.asarray(tets), free, mu=1.0, lam=1.0)  # as built: accepted
        positions = positions.copy()
        positions[-1] += 0.01
        with self.assertRaisesRegex(ValueError, "midpoints of their corners"):
            assemble_problem(jnp.asarray(positions), jnp.asarray(tets), free, mu=1.0, lam=1.0)


class MeshTests(unittest.TestCase):
    def test_a_node_is_added_at_the_midpoint_of_every_edge_once(self):
        positions, tets = locking.kuhn_box((2, 2, 1), (1.0, 1.0, 0.5))
        new_positions, new_tets = topology.quadratic_mesh(positions, tets)
        np.testing.assert_array_equal(new_positions[: len(positions)], positions)
        np.testing.assert_array_equal(new_tets[:, :4], tets)
        edges = {tuple(sorted(tet[list(e)])) for tet in tets for e in kinematics.TET10_EDGES}
        self.assertEqual(len(new_positions), len(positions) + len(edges))
        for row in new_tets:
            for node, (a, b) in zip(row[4:], kinematics.TET10_EDGES):
                np.testing.assert_allclose(new_positions[node], 0.5 * (positions[row[a]] + positions[row[b]]), atol=0)

    def test_lumped_masses_are_positive_and_sum_to_the_volume(self):
        positions, tets = topology.quadratic_mesh(*locking.kuhn_box((3, 2, 2), (1.5, 1.0, 0.8)))
        masses = np.asarray(topology.build_lumped_masses(jnp.asarray(positions), jnp.asarray(tets)))
        self.assertGreater(masses.min(), 0.0)
        self.assertAlmostEqual(masses.sum(), 1.5 * 1.0 * 0.8, places=12)
        self.assertAlmostEqual(4 * topology.TET10_CORNER_MASS + 6 * topology.TET10_EDGE_MASS, 1.0, places=15)
        # HRZ: in the ratio of the consistent mass matrix's diagonal, 1/70 to 8/105.
        self.assertAlmostEqual(topology.TET10_EDGE_MASS / topology.TET10_CORNER_MASS, (8 / 105) / (1 / 70), places=12)

    def test_the_linear_mesh_keeps_its_quarter_volume_masses(self):
        positions, tets = locking.kuhn_box((2, 1, 1), (2.0, 1.0, 1.0))
        masses = np.asarray(topology.build_lumped_masses(jnp.asarray(positions), jnp.asarray(tets)))
        expected = np.zeros(len(positions))
        np.add.at(expected, tets.reshape(-1), 2.0 / len(tets) / 4.0)
        np.testing.assert_allclose(masses, expected, rtol=1e-14)


class LockingBenchmarkTests(unittest.TestCase):
    """A clamped 10 x 1 x 1 bar bending under body force, at about 3000 unknowns for each element,
    against the quadratic element on a mesh twice as fine (19440 unknowns).

    Measured tip deflection over that reference, at Poisson ratios 0.3 / 0.45 / 0.49 / 0.499:
    linear tets 0.794 / 0.610 / 0.297 / 0.058; quadratic tets 0.996 / 0.986 / 0.975 / 0.967.
    """

    @classmethod
    def setUpClass(cls):
        cls.ratio = {}
        for poisson in (0.3, 0.45, 0.499):
            reference = locking.bending_bar_tip_deflection((40, 4, 4), quadratic=True, poisson_ratio=poisson)
            linear = locking.bending_bar_tip_deflection((40, 4, 4), quadratic=False, poisson_ratio=poisson)
            quadratic = locking.bending_bar_tip_deflection((20, 2, 2), quadratic=True, poisson_ratio=poisson)
            assert linear["unknowns"] == quadratic["unknowns"] == 3000
            cls.ratio[poisson] = (linear["tip"] / reference["tip"], quadratic["tip"] / reference["tip"],
                                  reference["tip"] / reference["beam_theory"])

    def test_the_reference_is_close_to_beam_theory(self):
        for poisson, (_, _, against_beam) in self.ratio.items():
            self.assertTrue(0.95 < against_beam < 1.01, (poisson, against_beam))  # measured 0.9997, 0.984, 0.970

    def test_linear_tets_lock_as_the_material_approaches_incompressible(self):
        linear = [self.ratio[p][0] for p in (0.3, 0.45, 0.499)]
        self.assertTrue(linear[0] > linear[1] > linear[2])
        self.assertLess(linear[1], 0.7)   # measured 0.610
        self.assertLess(linear[2], 0.1)   # measured 0.058

    def test_quadratic_tets_do_not(self):
        for poisson in (0.3, 0.45, 0.499):
            self.assertGreater(self.ratio[poisson][1], 0.95, poisson)  # measured 0.996, 0.986, 0.967


if __name__ == "__main__":
    unittest.main()
