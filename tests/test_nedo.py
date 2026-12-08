"""NeDO solver tests that need no trained weights.

Everything the solver does around the network -- the gradient it reads, the features it
builds, the scale and history bookkeeping, constraints, truncation, re-detection -- is
ordinary numerical code, and is tested here with ``DescentDirection`` (steepest descent)
or small purpose-built stand-ins in the network's place. What the *trained* network
achieves is a separate question with separate tests.
"""

import unittest

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from _meshes import block_on_plane_problem, cantilever_problem, kuhn_grid
from diff_vbd import (
    DirichletSpec,
    assemble_problem,
    initial_state,
    simulate,
    variational_energy,
)
from diff_vbd.setup.boundary_conditions import (
    assemble_boundary_conditions,
    evaluate_dirichlet_targets,
)
from diff_vbd.setup.selector_io import SelectorVertexMembership
from diff_vbd.solver import vbd
from diff_vbd.solver.nedo import (
    DescentDirection,
    NedoNetwork,
    NedoOptions,
    NedoSolver,
    adaptive_initial_guess,
    build_features,
    build_mesh_graph,
    feature_size,
    initial_carry,
    parameter_count,
    propose_update,
)
from diff_vbd.solver.nedo.solver import _objective_gradient


def setUpModule():
    jax.config.update("jax_enable_x64", True)


def _memberships(masks):
    return [
        SelectorVertexMembership(
            selector_name=name,
            vertex_mask=jnp.asarray(mask),
            vertex_indices=jnp.asarray(np.flatnonzero(mask), dtype=jnp.int32),
        )
        for name, mask in masks.items()
    ]


def _two_free_blocks(**kwargs):
    """Two disconnected blocks, one above the other, over a ground plane."""
    lower, lower_tets = kuhn_grid(3, 3, 2, spacing=0.25, origin=(0.0, 0.0, 0.05))
    upper, upper_tets = kuhn_grid(3, 3, 2, spacing=0.25, origin=(0.03, 0.02, 0.36))
    positions = jnp.concatenate([lower, upper])
    tets = jnp.concatenate([lower_tets, upper_tets + lower.shape[0]])
    options = dict(
        dt=0.01,
        num_iterations=15,
        mu=200.0,
        lam=200.0,
        colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}],
        contact_d_hat=1.0e-2,
        contact_model="cubic",
        self_collision=True,
        contact_capacity=2048,
        contact_max_per_vertex=64,
    )
    options.update(kwargs)
    return assemble_problem(
        positions, tets, jnp.ones((positions.shape[0],)), **options
    )


class GradientTests(unittest.TestCase):
    def test_global_gradient_rows_are_the_vertex_local_gradients(self):
        """NeDO descends the gradient of G; VBD descends per-vertex objectives. If the
        two were not the same force the solvers would be minimising different things."""
        problem = block_on_plane_problem(contact_model="cubic", contact_friction_mu=0.4)
        state = initial_state(problem)
        rng = np.random.default_rng(0)
        position = state.position + jnp.asarray(
            rng.normal(scale=0.01, size=state.position.shape)
        )
        position = position.at[:, 2].set(jnp.abs(position[:, 2]) + 1.0e-3)
        target = vbd.predict_inertial_target(problem, state)
        whole = np.asarray(_objective_gradient(problem, position, target, state.position))
        for vertex in range(position.shape[0]):
            local = vbd.vertex_local_gradient(
                problem, position, target, state.position, jnp.asarray(vertex), position[vertex]
            )
            np.testing.assert_allclose(whole[vertex], np.asarray(local), rtol=1e-9, atol=1e-12)


class GraphTests(unittest.TestCase):
    def test_neighbour_mean_matches_a_dense_adjacency_matrix(self):
        positions, tets = kuhn_grid(3, 2, 2)
        count = positions.shape[0]
        graph = build_mesh_graph(tets, count, dtype=jnp.float64)
        adjacency = np.zeros((count, count))
        for tet in np.asarray(tets):
            for a in tet:
                for b in tet:
                    if a != b:
                        adjacency[a, b] = 1.0
        values = np.random.default_rng(0).normal(size=(count, 5))
        expected = adjacency @ values / adjacency.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(
            np.asarray(graph.neighbour_mean(jnp.asarray(values))), expected, atol=1e-13
        )

    def test_disconnected_bodies_are_separate_components(self):
        graph = initial_carry(_two_free_blocks(), initial_state(_two_free_blocks()), 1).graph
        self.assertEqual(graph.num_components, 2)
        component = np.asarray(graph.component)
        np.testing.assert_array_equal(component[:18], component[0])
        np.testing.assert_array_equal(component[18:], component[18])
        self.assertNotEqual(component[0], component[18])

    def test_isolated_vertex_has_a_zero_mean_not_a_nan(self):
        graph = build_mesh_graph(np.array([[0, 1, 2, 3]]), 5, dtype=jnp.float64)
        mean = np.asarray(graph.neighbour_mean(jnp.ones((5, 2))))
        self.assertTrue(np.all(np.isfinite(mean)))
        np.testing.assert_array_equal(mean[4], 0.0)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.problem = cantilever_problem()
        state = initial_state(self.problem)
        rng = np.random.default_rng(1)
        carry = initial_carry(self.problem, state, 3, initial_scale=0.5)
        self.shape = state.position.shape
        self.gradient = jnp.asarray(rng.normal(size=self.shape))
        self.gradients = jnp.asarray(rng.normal(size=(3,) + self.shape))
        self.updates = jnp.asarray(rng.normal(size=(3,) + self.shape))
        self.carry = eqx.tree_at(
            lambda c: (c.gradient_history, c.update_history),
            carry,
            (self.gradients, self.updates),
        )

    def test_layout_and_normalisation(self):
        features, live = build_features(self.carry.graph, self.gradient, self.carry)
        features = np.asarray(features)
        self.assertEqual(features.shape, (self.shape[0], feature_size(3)))
        self.assertTrue(bool(live[0]))
        rms = float(np.sqrt(np.mean(np.asarray(self.gradient) ** 2)))
        # The current gradient has unit RMS; earlier ones share its normaliser, so their
        # magnitude relative to it is preserved.
        self.assertAlmostEqual(float(np.sqrt(np.mean(features[:, :3] ** 2))), 1.0, places=12)
        for j in range(3):
            np.testing.assert_allclose(
                features[:, 3 + 3 * j : 6 + 3 * j], np.asarray(self.gradients[j]) / rms
            )
            np.testing.assert_allclose(
                features[:, 12 + 3 * j : 15 + 3 * j], np.asarray(self.updates[j]) / 0.5
            )

    def test_zero_gradient_gives_zero_features_and_no_update(self):
        features, live = build_features(
            self.carry.graph, jnp.zeros(self.shape), self.carry
        )
        self.assertFalse(bool(live[0]))
        self.assertTrue(np.all(np.isfinite(np.asarray(features))))
        update, scale = propose_update(
            DescentDirection(), self.carry.graph, jnp.zeros(self.shape), self.carry
        )
        np.testing.assert_array_equal(np.asarray(update), 0.0)
        np.testing.assert_array_equal(np.asarray(scale), 0.5)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.positions, self.tets = kuhn_grid(3, 3, 2)
        self.count = self.positions.shape[0]
        self.network = NedoNetwork(jax.random.PRNGKey(0))
        self.features = jnp.asarray(
            np.random.default_rng(2).normal(size=(self.count, feature_size(3)))
        )

    def test_parameter_count_is_pinned(self):
        """113,574 in the paper; 105,028 under this file's reading of its description."""
        self.assertEqual(parameter_count(self.network), 105_028)
        self.assertEqual(
            parameter_count(NedoNetwork(jax.random.PRNGKey(0), history_length=1)),
            105_028 - 12 * 96,
        )

    def test_output_shapes(self):
        graph = build_mesh_graph(self.tets, self.count, dtype=jnp.float64)
        direction, log_scale = self.network(self.features, graph)
        self.assertEqual(direction.shape, (self.count, 3))
        self.assertEqual(log_scale.shape, (1,))

    def test_untrained_scale_head_leaves_the_scale_alone(self):
        graph = build_mesh_graph(self.tets, self.count, dtype=jnp.float64)
        _, log_scale = self.network(self.features, graph)
        np.testing.assert_array_equal(np.asarray(log_scale), 0.0)

    def test_relabelling_vertices_permutes_the_output(self):
        """The network sees a graph, not an ordering."""
        permutation = np.random.default_rng(3).permutation(self.count)
        inverse = np.argsort(permutation)
        graph = build_mesh_graph(self.tets, self.count, dtype=jnp.float64)
        relabelled = build_mesh_graph(
            inverse[np.asarray(self.tets)], self.count, dtype=jnp.float64
        )
        direction, log_scale = self.network(self.features, graph)
        direction_p, log_scale_p = self.network(self.features[permutation], relabelled)
        np.testing.assert_allclose(
            np.asarray(direction_p), np.asarray(direction)[permutation], atol=1e-12
        )
        np.testing.assert_allclose(np.asarray(log_scale_p), np.asarray(log_scale), atol=1e-12)

    def test_no_history_is_rejected(self):
        with self.assertRaises(ValueError):
            NedoNetwork(jax.random.PRNGKey(0), history_length=0)


class _GrowingScale(eqx.Module):
    """Descent direction, with a constant log-scale: the scale must compound."""

    log_scale: float = eqx.field(static=True, default=0.1)
    history_length: int = eqx.field(static=True, default=2)

    def __call__(self, features, graph):
        return -features[:, :3], jnp.full((graph.num_components,), self.log_scale)


class GuardRailTests(unittest.TestCase):
    """The bounds that keep a runaway learned scale from turning into inf or NaN."""

    def setUp(self):
        self.problem = cantilever_problem()
        self.state = initial_state(self.problem)
        self.carry = initial_carry(self.problem, self.state, 2, initial_scale=1.0e-3)
        rng = np.random.default_rng(4)
        self.gradient = jnp.asarray(rng.normal(size=self.state.position.shape))

    def test_one_iteration_changes_the_scale_by_a_bounded_factor(self):
        from diff_vbd.solver.nedo.solver import MAX_LOG_SCALE_STEP

        for log_scale, expected in ((1.0e3, MAX_LOG_SCALE_STEP), (-1.0e3, -MAX_LOG_SCALE_STEP)):
            _, scale = propose_update(
                _GrowingScale(log_scale=log_scale), self.carry.graph, self.gradient, self.carry
            )
            self.assertAlmostEqual(float(scale[0]) / 1.0e-3, float(np.exp(expected)), places=9)

    def test_the_scale_stays_inside_its_range(self):
        from diff_vbd.solver.nedo.solver import SCALE_RANGE

        carry = self.carry
        for log_scale, bound in ((3.0, SCALE_RANGE[1]), (-3.0, SCALE_RANGE[0])):
            carry = self.carry
            for _ in range(40):
                _, scale = propose_update(
                    _GrowingScale(log_scale=log_scale), carry.graph, self.gradient, carry
                )
                carry = eqx.tree_at(lambda c: c.scale, carry, scale)
            self.assertAlmostEqual(float(carry.scale[0]) / (bound * 1.0e-3), 1.0, places=9)

    def test_a_collapsed_scale_does_not_blow_up_the_features(self):
        from diff_vbd.solver.nedo.solver import MAX_UPDATE_FEATURE

        # A scale at rounding level beside a millimetre-sized update in the history: the
        # raw feature would be 1e14.
        carry = eqx.tree_at(
            lambda c: (c.scale, c.update_history),
            self.carry,
            (jnp.full_like(self.carry.scale, 1.0e-17), 1.0e-3 * jnp.ones_like(self.carry.update_history)),
        )
        features, _ = build_features(carry.graph, self.gradient, carry)
        self.assertLessEqual(float(jnp.abs(features[:, 9:]).max()), MAX_UPDATE_FEATURE)
        network = NedoNetwork(jax.random.PRNGKey(0), history_length=2, width=16)
        update, scale = propose_update(network, carry.graph, self.gradient, carry)
        self.assertTrue(bool(jnp.all(jnp.isfinite(update))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(scale))))


class SolverLoopTests(unittest.TestCase):
    def _run(self, problem, solver, steps=1):
        state = initial_state(problem)
        carry = solver.init_carry(problem, state)
        for _ in range(steps):
            _, state, carry, _ = solver.step(problem, state, carry)
        return state, carry

    def test_descent_direction_decreases_the_objective(self):
        problem = cantilever_problem(num_iterations=30)
        state = initial_state(problem)
        solver = NedoSolver(DescentDirection(), NedoOptions(initial_scale=2.0e-4))
        target = vbd.predict_inertial_target(problem, state)
        after, _ = self._run(problem, solver)
        before_g = float(variational_energy(problem, state.position, target, state.position))
        after_g = float(variational_energy(problem, after.position, target, state.position))
        self.assertLess(after_g, before_g)
        residuals = [float(info.gradient_rms) for info in solver.last_step]
        self.assertLess(residuals[-1], 0.5 * residuals[0])

    def test_scale_compounds_by_exp_of_the_log_scale(self):
        problem = cantilever_problem(num_iterations=4)
        solver = NedoSolver(_GrowingScale(), NedoOptions(initial_scale=1.0e-6))
        _, carry = self._run(problem, solver)
        self.assertAlmostEqual(float(carry.scale[0]) / (1.0e-6 * np.exp(0.4)), 1.0, places=10)

    def test_history_holds_the_most_recent_gradients_and_updates_first(self):
        problem = cantilever_problem(num_iterations=3)
        solver = NedoSolver(_GrowingScale(log_scale=0.0), NedoOptions(initial_scale=1e-5))
        state = initial_state(problem)
        positions = []

        class Recording(type(solver)):
            pass

        _, after, carry, _ = solver.step(problem, state, solver.init_carry(problem, state))
        # Two slots: the last update is the final one applied, the one before it second.
        last, earlier = np.asarray(carry.update_history)
        self.assertGreater(np.abs(last).max(), 0.0)
        self.assertGreater(np.abs(earlier).max(), 0.0)
        self.assertFalse(np.allclose(last, earlier))
        # The newest gradient slot is the gradient the final iteration read, i.e. at the
        # position *before* its update.
        target = vbd.predict_inertial_target(problem, state)
        before_last = after.position - jnp.asarray(last)
        expected = _objective_gradient(problem, before_last, target, state.position)
        expected = jnp.where(
            problem.boundary_conditions.dirichlet_component_mask, 0.0, expected
        )
        np.testing.assert_allclose(
            np.asarray(carry.gradient_history[0]), np.asarray(expected), atol=1e-9
        )
        del positions, Recording

    def test_carry_persists_across_timesteps(self):
        problem = cantilever_problem(num_iterations=3)
        solver = NedoSolver(_GrowingScale(), NedoOptions(initial_scale=1.0e-6))
        state = initial_state(problem)
        carry = solver.init_carry(problem, state)
        _, state, carry, _ = solver.step(problem, state, carry)
        first_scale = float(carry.scale[0])
        first_velocity = np.asarray(state.velocity)
        _, _, carry, _ = solver.step(problem, state, carry)
        self.assertAlmostEqual(float(carry.scale[0]) / (first_scale * np.exp(0.3)), 1.0, places=10)
        np.testing.assert_array_equal(np.asarray(carry.previous_velocity), first_velocity)

    def test_equilibrium_is_an_exact_fixed_point(self):
        """Rest shape, no load: the gradient is exactly zero and nothing may move."""
        problem = cantilever_problem(external_acceleration=(0.0, 0.0, 0.0))
        solver = NedoSolver(NedoNetwork(jax.random.PRNGKey(0)))
        after, carry = self._run(problem, solver, steps=2)
        np.testing.assert_array_equal(
            np.asarray(after.position), np.asarray(problem.mesh.rest_positions)
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(carry.scale))))

    def test_untrained_network_runs_and_stays_finite(self):
        problem = cantilever_problem()
        after, _ = self._run(problem, NedoSolver(NedoNetwork(jax.random.PRNGKey(1))))
        self.assertTrue(np.all(np.isfinite(np.asarray(after.position))))

    def test_second_step_does_not_retrace_the_iteration(self):
        from diff_vbd.solver.nedo import solver as nedo_solver

        problem = _two_free_blocks(num_iterations=3)
        solver = NedoSolver(DescentDirection(), NedoOptions(initial_scale=1.0e-4))
        state = initial_state(problem)
        carry = solver.init_carry(problem, state)
        _, state, carry, _ = solver.step(problem, state, carry)
        traced = nedo_solver.nedo_iteration._cache_size()
        _, state, carry, _ = solver.step(problem, state, carry)
        self.assertEqual(nedo_solver.nedo_iteration._cache_size(), traced)

    def test_simulate_accepts_the_solver(self):
        problem = cantilever_problem(num_iterations=5)
        solver = NedoSolver(DescentDirection(), NedoOptions(initial_scale=1.0e-4))
        final, history = simulate(
            problem, initial_state(problem), 3, show_progress=False, solver=solver
        )
        self.assertEqual(history.position.shape[0], 3)
        self.assertAlmostEqual(float(final.time), 3 * float(problem.solver.dt), places=12)

    def test_non_finite_update_raises(self):
        class Poison(eqx.Module):
            history_length: int = eqx.field(static=True, default=1)

            def __call__(self, features, graph):
                return jnp.full((features.shape[0], 3), jnp.nan), jnp.zeros((1,))

        problem = cantilever_problem(num_iterations=2)
        with self.assertRaises(FloatingPointError):
            self._run(problem, NedoSolver(Poison()))


class ConstraintTests(unittest.TestCase):
    def test_clamped_vertices_never_move(self):
        problem = cantilever_problem(num_iterations=10)
        solver = NedoSolver(DescentDirection(), NedoOptions(initial_scale=2.0e-4))
        state = initial_state(problem)
        _, after, _, _ = solver.step(problem, state, solver.init_carry(problem, state))
        clamped = np.asarray(problem.boundary_conditions.dirichlet_mask)
        np.testing.assert_array_equal(
            np.asarray(after.position)[clamped],
            np.asarray(problem.mesh.rest_positions)[clamped],
        )
        self.assertGreater(
            np.abs(np.asarray(after.position - state.position)[~clamped]).max(), 0.0
        )

    def _driven_problem(self, axes):
        positions, tets = kuhn_grid(4, 2, 2, spacing=0.5)
        coordinates = np.asarray(positions)
        masks = {
            "clamp": coordinates[:, 0] == 0.0,
            "driven": coordinates[:, 0] == coordinates[:, 0].max(),
        }
        conditions = assemble_boundary_conditions(
            positions,
            _memberships(masks),
            dirichlet_specs=[
                DirichletSpec("clamp", "position"),
                DirichletSpec(
                    "driven",
                    "position",
                    components=("0.3 * t", "0.0", "0.0"),
                    constrained_axes=tuple(axes),
                ),
            ],
        )
        problem = assemble_problem(
            positions,
            tets,
            conditions,
            dt=0.1,
            num_iterations=10,
            mu=50.0,
            lam=50.0,
            external_acceleration=(0.0, 0.0, -9.81),
        )
        return problem, masks

    def test_moving_dirichlet_target_is_met_exactly(self):
        problem, selections = self._driven_problem([True, True, True])
        solver = NedoSolver(DescentDirection(), NedoOptions(initial_scale=1.0e-4))
        state = initial_state(problem)
        _, after, _, _ = solver.step(problem, state, solver.init_carry(problem, state))
        prescribed, _ = evaluate_dirichlet_targets(
            problem.boundary_conditions, 0.0, float(problem.solver.dt)
        )
        driven = np.asarray(selections["driven"])
        np.testing.assert_allclose(
            np.asarray(after.position)[driven], np.asarray(prescribed)[driven], atol=1e-14
        )

    def test_roller_holds_its_axis_and_frees_the_others(self):
        problem, selections = self._driven_problem([True, False, False])
        solver = NedoSolver(DescentDirection(), NedoOptions(initial_scale=2.0e-4))
        state = initial_state(problem)
        _, after, _, _ = solver.step(problem, state, solver.init_carry(problem, state))
        prescribed, _ = evaluate_dirichlet_targets(
            problem.boundary_conditions, 0.0, float(problem.solver.dt)
        )
        driven = np.asarray(selections["driven"])
        moved = np.asarray(after.position - state.position)[driven]
        np.testing.assert_allclose(
            np.asarray(after.position)[driven, 0], np.asarray(prescribed)[driven, 0], atol=1e-14
        )
        self.assertGreater(np.abs(moved[:, 2]).max(), 0.0)  # gravity acts on the free axis

    def test_rigid_regions_are_refused(self):
        positions, tets = kuhn_grid(4, 2, 2, spacing=0.5)
        coordinates = np.asarray(positions)
        conditions = assemble_boundary_conditions(
            positions,
            _memberships(
                {
                    "clamp": coordinates[:, 0] == 0.0,
                    "tip": coordinates[:, 0] == coordinates[:, 0].max(),
                }
            ),
            dirichlet_specs=[DirichletSpec("clamp", "position")],
            rigid_selector_names=["tip"],
        )
        problem = assemble_problem(positions, tets, conditions)
        with self.assertRaises(NotImplementedError):
            NedoSolver(DescentDirection()).init_carry(problem, initial_state(problem))


class _Plunge(eqx.Module):
    """Ignore the gradient: drive every vertex straight down, hard."""

    history_length: int = eqx.field(static=True, default=1)

    def __call__(self, features, graph):
        down = jnp.zeros((features.shape[0], 3)).at[:, 2].set(-1.0)
        return down, jnp.zeros((graph.num_components,))


class ContactTests(unittest.TestCase):
    def test_barrier_problems_are_refused(self):
        problem = block_on_plane_problem()
        with self.assertRaises(ValueError):
            NedoSolver(DescentDirection()).init_carry(problem, initial_state(problem))

    def test_a_start_inside_a_collider_is_refused(self):
        problem = block_on_plane_problem(contact_model="cubic", z0=-0.1)
        with self.assertRaisesRegex(ValueError, "inside a collider"):
            NedoSolver(DescentDirection()).init_carry(problem, initial_state(problem))

    def test_adversarial_updates_never_cross_the_plane(self):
        problem = block_on_plane_problem(contact_model="cubic", num_iterations=12)
        solver = NedoSolver(_Plunge(), NedoOptions(initial_scale=0.5))
        state = initial_state(problem)
        carry = solver.init_carry(problem, state)
        for _ in range(4):
            result = solver.step(problem, state, carry)
            _, state, carry, min_ratio = result
            self.assertGreater(float(state.position[:, 2].min()), 0.0)
        self.assertLess(float(min_ratio), 1.0)

    def test_truncation_shrinks_the_scale_and_history_keeps_the_applied_update(self):
        problem = block_on_plane_problem(contact_model="cubic", num_iterations=1)
        solver = NedoSolver(_Plunge(), NedoOptions(initial_scale=0.5))
        state = initial_state(problem)
        _, after, carry, _ = solver.step(problem, state, solver.init_carry(problem, state))
        self.assertLess(float(carry.scale[0]), 0.5)
        # One iteration, so slot 0 is exactly what that iteration applied -- which is far
        # less than the 0.5 it proposed for the vertices facing the plane.
        applied = np.asarray(carry.update_history[0])
        bottom = np.asarray(problem.mesh.rest_positions)[:, 2] < 0.1
        self.assertLess(np.abs(applied[bottom, 2]).max(), 0.01)

    def test_adversarial_updates_never_cross_another_body(self):
        problem = _two_free_blocks(num_iterations=10)
        solver = NedoSolver(_Plunge(), NedoOptions(initial_scale=0.3))
        state = initial_state(problem)
        carry = solver.init_carry(problem, state)
        rest = np.asarray(problem.mesh.rest_positions)
        lower, upper = rest[:, 2] < 0.33, rest[:, 2] > 0.33
        for _ in range(3):
            _, state, carry, _ = solver.step(problem, state, carry)
            z = np.asarray(state.position)[:, 2]
            self.assertGreater(z.min(), 0.0)
            # Flat faces over flat faces: every upper vertex stays above every lower one.
            self.assertGreater(z[upper].min(), z[lower].max())
        self.assertGreater(solver.last_redetections, 0)

    def test_bodies_keep_independent_scales(self):
        problem = _two_free_blocks(num_iterations=6)
        solver = NedoSolver(_Plunge(), NedoOptions(initial_scale=0.3))
        state = initial_state(problem)
        _, _, carry, _ = solver.step(problem, state, solver.init_carry(problem, state))
        self.assertEqual(carry.scale.shape, (2,))
        self.assertNotAlmostEqual(float(carry.scale[0]), float(carry.scale[1]))


class AdaptiveInitialisationTests(unittest.TestCase):
    def setUp(self):
        self.problem = block_on_plane_problem(contact_model="cubic", z0=1.0)
        self.dt = float(self.problem.solver.dt)

    def test_free_fall_starts_at_the_inertial_target(self):
        state = initial_state(self.problem)
        falling = np.zeros(state.position.shape)
        falling[:, 2] = -9.81 * self.dt
        state = eqx.tree_at(lambda s: s.velocity, state, jnp.asarray(falling))
        guess = adaptive_initial_guess(self.problem, state, jnp.zeros_like(state.velocity))
        np.testing.assert_allclose(
            np.asarray(guess),
            np.asarray(vbd.predict_inertial_target(self.problem, state)),
            atol=1e-14,
        )

    def test_a_body_at_rest_is_not_stepped_into_its_support(self):
        state = initial_state(self.problem)
        guess = adaptive_initial_guess(self.problem, state, state.velocity)
        np.testing.assert_array_equal(np.asarray(guess), np.asarray(state.position))

    def test_upward_acceleration_adds_no_gravity(self):
        state = initial_state(self.problem)
        rising = np.zeros(state.position.shape)
        rising[:, 2] = 1.0
        state = eqx.tree_at(lambda s: s.velocity, state, jnp.asarray(rising))
        guess = adaptive_initial_guess(self.problem, state, jnp.zeros_like(state.velocity))
        np.testing.assert_allclose(
            np.asarray(guess), np.asarray(state.position + self.dt * state.velocity), atol=1e-14
        )


if __name__ == "__main__":
    unittest.main()
