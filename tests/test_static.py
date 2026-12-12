"""``solve_static``: VBD warm start, then the polish, for any constitutive law."""

import dataclasses
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from _meshes import cantilever_problem
from diff_vbd import solve_static
from diff_vbd.solver import constitutive, polish_to_equilibrium, reaction_forces
from diff_vbd.solver import static as static_module
from diff_vbd.model import SimulationState
from diff_vbd.validation import equilibrium


def setUpModule():
    jax.config.update("jax_enable_x64", True)


def _problem(law=None):
    return cantilever_problem(mu=5.0e3, lam=5.0e3, material_law=law)


def _polish_arguments(problem, position):
    return dict(
        mass=problem.topology.mass,
        external_acceleration=problem.solver.external_acceleration,
        initial_position=position,
        free=~np.asarray(problem.boundary_conditions.dirichlet_component_mask),
    )


class SolveStaticTests(unittest.TestCase):
    def test_reaches_equilibrium_and_reports_the_certificate(self):
        problem = _problem()
        result = solve_static(problem, warm_start_steps=5)
        self.assertLess(result.gradient_ratio, 1.0e-9)
        rest = np.asarray(problem.mesh.rest_positions)
        self.assertLess(result.position[-1, 2], rest[-1, 2])  # the tip sags
        pinned = np.asarray(problem.boundary_conditions.dirichlet_component_mask)
        np.testing.assert_array_equal(result.position[pinned], rest[pinned])

    def test_certificate_is_the_solvers_own_static_reaction(self):
        """The polished state must be an equilibrium by the solver's measure, not only by
        the polish's: free-vertex reactions at rest vanish."""
        problem = _problem()
        result = solve_static(problem, warm_start_steps=5)
        state = SimulationState(
            position=jnp.asarray(result.position),
            velocity=jnp.zeros_like(problem.mesh.rest_positions),
            time=jnp.zeros(()),
        )
        static_problem = dataclasses.replace(
            problem,
            solver=dataclasses.replace(problem.solver, dt=jnp.asarray(1.0e6)),
        )
        reactions = np.asarray(reaction_forces(static_problem, state))
        free = ~np.asarray(problem.boundary_conditions.dirichlet_component_mask)
        self.assertLess(np.abs(reactions[free]).max(), 1.0e-6 * result.load_scale)

    def test_minimises_the_materials_own_law(self):
        """A law changes the equilibrium, and the polish follows the law: before this, a
        problem with a law would have been polished as stable Neo-Hookean."""
        default = solve_static(_problem(), warm_start_steps=5)
        law = constitutive.ogden([1.3, 0.012, -0.02], [1.3, 5.0, -2.0])
        problem = _problem(law)
        other = solve_static(problem, warm_start_steps=5)
        self.assertLess(other.gradient_ratio, 1.0e-9)
        self.assertGreater(np.abs(other.position - default.position).max(), 1.0e-6)

        as_neo_hookean = polish_to_equilibrium(
            problem.mesh.rest_positions,
            problem.mesh.tets,
            mu=5.0e3,
            lam=5.0e3,
            **_polish_arguments(problem, other.position),
        )
        self.assertGreater(as_neo_hookean.moved, 1.0e-6)

    def test_material_object_and_lame_floats_are_the_same_default_material(self):
        problem = _problem()
        start = solve_static(problem, warm_start_steps=2, max_newton_iterations=0).position
        arguments = _polish_arguments(problem, start)
        geometry = (problem.mesh.rest_positions, problem.mesh.tets)
        by_object = polish_to_equilibrium(*geometry, material=problem.material, **arguments)
        by_floats = polish_to_equilibrium(*geometry, mu=5.0e3, lam=5.0e3, **arguments)
        np.testing.assert_array_equal(by_object.position, by_floats.position)
        with self.assertRaisesRegex(ValueError, "either material or both"):
            polish_to_equilibrium(*geometry, material=problem.material, mu=1.0, lam=1.0, **arguments)
        with self.assertRaisesRegex(ValueError, "either material or both"):
            polish_to_equilibrium(*geometry, **arguments)

    def test_skipping_the_warm_start_needs_a_start_that_holds_the_dirichlet_data(self):
        problem = _problem()
        with self.assertRaisesRegex(ValueError, "initial_position"):
            solve_static(problem, warm_start_steps=0)
        direct = solve_static(
            problem, warm_start_steps=0, initial_position=problem.mesh.rest_positions
        )
        warmed = solve_static(problem, warm_start_steps=5)
        self.assertLess(direct.gradient_ratio, 1.0e-9)
        np.testing.assert_allclose(direct.position, warmed.position, atol=1.0e-8)

    def test_validation_still_exports_the_same_functions(self):
        self.assertIs(equilibrium.polish_to_equilibrium, static_module.polish_to_equilibrium)
        self.assertIs(equilibrium.polish_problem, static_module.polish_problem)


if __name__ == "__main__":
    unittest.main()
