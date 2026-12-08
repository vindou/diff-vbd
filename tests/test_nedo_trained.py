"""What a *trained* NeDO network achieves, measured against VBD and a converged solve.

These need a checkpoint: ``assets/nedo/nedo.eqx``, or the path in
``DIFF_VBD_NEDO_CHECKPOINT``. Without one the whole module is skipped -- the solver's own
machinery is covered by ``test_nedo.py``, which needs no weights.

The thresholds are regression bounds calibrated to the shipped checkpoint (Adam, 500k
steps; measured values are quoted beside each). They are deliberately loose -- a learned
component's exact numbers shift with platform and precision -- and they are not
properties anyone has proved.
"""

import dataclasses
import os
import pathlib
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from _meshes import block_on_plane_problem, cantilever_problem, kuhn_grid
from diff_vbd import assemble_problem, initial_state, simulate
from diff_vbd.solver.stepping import predict_inertial_target
from diff_vbd.solver.vbd import VbdSolver

CHECKPOINT = pathlib.Path(
    os.environ.get(
        "DIFF_VBD_NEDO_CHECKPOINT",
        pathlib.Path(__file__).resolve().parents[1] / "assets" / "nedo" / "nedo.eqx",
    )
)

_network = None


def setUpModule():
    global _network
    if not CHECKPOINT.exists():
        raise unittest.SkipTest(f"no trained NeDO checkpoint at {CHECKPOINT}")
    try:
        from diff_vbd.solver.nedo.checkpoint import load_network
    except ImportError as error:  # equinox is an optional dependency
        raise unittest.SkipTest(f"NeDO dependencies are not installed: {error}")
    jax.config.update("jax_enable_x64", True)
    network = load_network(CHECKPOINT)
    _network = jax.tree_util.tree_map(
        lambda leaf: leaf.astype(jnp.float64) if hasattr(leaf, "astype") else leaf,
        network,
    )


def _solver(**options):
    from diff_vbd.solver.nedo import NedoOptions, NedoSolver

    return NedoSolver(_network, NedoOptions(**options))


def _with_iterations(problem, count):
    return dataclasses.replace(
        problem,
        solver=dataclasses.replace(
            problem.solver, iteration_schedule=jnp.arange(count, dtype=jnp.int32)
        ),
    )


def _residual(problem, position, target, step_start):
    from diff_vbd.solver.nedo.solver import _objective_gradient

    gradient = _objective_gradient(problem, position, target, step_start)
    gradient = jnp.where(problem.boundary_conditions.dirichlet_component_mask, 0.0, gradient)
    return float(jnp.sqrt(jnp.mean(gradient * gradient)))


def _residual_ratios(solver, problem, state, steps):
    """RMS gradient of G after each step's solve, over the RMS gradient it started from."""
    carry = solver.init_carry(problem, state)
    ratios = []
    for _ in range(steps):
        target = predict_inertial_target(problem, state)
        detected, after, carry, _ = solver.step(problem, state, carry)
        before = _residual(detected, state.position, target, state.position)
        ratios.append(_residual(detected, after.position, target, state.position) / before)
        state = after
    return np.asarray(ratios), state


def _geomean(values):
    return float(np.exp(np.mean(np.log(values))))


def _two_blocks(**kwargs):
    lower, lower_tets = kuhn_grid(3, 3, 2, spacing=0.25, origin=(0.0, 0.0, 0.05))
    upper, upper_tets = kuhn_grid(3, 3, 2, spacing=0.25, origin=(0.03, 0.02, 0.36))
    positions = jnp.concatenate([lower, upper])
    tets = jnp.concatenate([lower_tets, upper_tets + lower.shape[0]])
    options = dict(
        dt=0.01,
        num_iterations=20,
        mu=200.0,
        lam=200.0,
        external_acceleration=(0.0, 0.0, -9.81),
        colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}],
        contact_d_hat=1.0e-2,
        contact_model="cubic",
        self_collision=True,
        contact_capacity=2048,
        contact_max_per_vertex=64,
    )
    options.update(kwargs)
    return assemble_problem(positions, tets, jnp.ones((positions.shape[0],)), **options)


def _vertices_inside_other_body(positions, tets, body_of_vertex):
    """Count vertices lying strictly inside a tetrahedron of a *different* body."""
    positions = np.asarray(positions)
    tets = np.asarray(tets)
    corners = positions[tets]  # (T, 4, 3)
    edges = np.stack([corners[:, k] - corners[:, 0] for k in (1, 2, 3)], axis=2)
    inverse = np.linalg.inv(edges)  # (T, 3, 3)
    local = np.einsum("tij,vtj->vti", inverse, positions[:, None] - corners[None, :, 0])
    inside = (local > 1.0e-9).all(axis=2) & (local.sum(axis=2) < 1.0 - 1.0e-9)
    other = body_of_vertex[:, None] != body_of_vertex[tets[:, 0]][None, :]
    return int((inside & other).sum())


class ConvergenceTests(unittest.TestCase):
    """Elasticity only: does the residual fall, and does more work buy more?"""

    def test_more_iterations_reduce_the_residual_further(self):
        problem = cantilever_problem()
        by_budget = {}
        for budget in (5, 10, 20, 30):
            ratios, _ = _residual_ratios(
                _solver(), _with_iterations(problem, budget), initial_state(problem), 12
            )
            by_budget[budget] = _geomean(ratios[2:])
        self.assertLess(by_budget[10], by_budget[5], by_budget)
        self.assertLess(by_budget[20], by_budget[10], by_budget)
        self.assertLess(by_budget[30], RESIDUAL_AT_30, by_budget)

    def test_trajectory_tracks_a_converged_solve(self):
        problem = cantilever_problem()
        steps = 40
        reference, _ = simulate(
            _with_iterations(problem, 200), initial_state(problem), steps, solver=VbdSolver()
        )
        learned, _ = simulate(
            _with_iterations(problem, 20), initial_state(problem), steps, solver=_solver()
        )
        sag = float(jnp.abs(reference.position - problem.mesh.rest_positions).max())
        error = float(jnp.abs(learned.position - reference.position).max())
        self.assertGreater(sag, 1.0e-2)
        self.assertLess(error / sag, TRAJECTORY_ERROR, (error, sag))

    def test_recovers_from_a_scrambled_start(self):
        problem = _with_iterations(cantilever_problem(), 20)
        state = initial_state(problem)
        rng = np.random.default_rng(3)
        free = np.asarray(problem.boundary_conditions.free_mask)[:, None]
        jitter = 0.15 * rng.standard_normal(state.position.shape) * free
        scrambled = dataclasses.replace(state, position=state.position + jitter)
        ratios, final = _residual_ratios(_solver(), problem, scrambled, 30)
        self.assertTrue(bool(jnp.all(jnp.isfinite(final.position))))
        self.assertLess(_geomean(ratios[:5]), SCRAMBLED_RESIDUAL, ratios[:5])
        # The jitter is gone: what remains is a beam sagging under gravity.
        spread = float(jnp.abs(final.position - problem.mesh.rest_positions).max())
        self.assertLess(spread, 0.8)  # measured 0.50: the sag after 30 steps


def _stiff_beam(iterations):
    """A long, stiff cantilever: 25 x 3 x 3 nodes, shear modulus 1 MPa, 60 Hz steps.

    Stiffness times dt^2 over mass is large here, which is where a local method like VBD
    needs many sweeps to carry a correction along the beam.
    """
    positions, tets = kuhn_grid(25, 3, 3, spacing=0.1)
    free_mask = (np.asarray(positions)[:, 0] > 0.0).astype(np.float64)
    return assemble_problem(
        positions,
        tets,
        jnp.asarray(free_mask),
        dt=1.0 / 60.0,
        external_acceleration=(0.0, 0.0, -9.81),
        num_iterations=iterations,
        mu=1.0e6,
        lam=4.0e6,
        density=1000.0,
        eps=1.0e-8,
    )


class AgainstVbdTests(unittest.TestCase):
    """The paper's headline: a smaller residual than VBD for the same iteration count.

    That is a claim about stiff problems. On a small soft mesh VBD converges to rounding
    in ten sweeps and no learned first-order update will match it -- and is not expected
    to; ``test_soft_problems_are_left_to_vbd`` records that rather than hiding it.
    """

    def _compare(self, problem, steps=10):
        learned, _ = _residual_ratios(_solver(), problem, initial_state(problem), steps)
        classical, _ = _residual_ratios(VbdSolver(), problem, initial_state(problem), steps)
        return _geomean(learned[2:]), _geomean(classical[2:])

    def test_stiff_beam_at_equal_iteration_count(self):
        for iterations in (10, 30):
            learned, classical = self._compare(_stiff_beam(iterations))
            self.assertLess(learned, VBD_RATIO_FACTOR * classical, (iterations, learned, classical))

    def test_soft_problems_are_left_to_vbd(self):
        learned, classical = self._compare(_with_iterations(cantilever_problem(), 10), 12)
        self.assertLess(learned, SOFT_RESIDUAL)
        self.assertLess(classical, learned)


class ContactTests(unittest.TestCase):
    def test_block_settles_on_the_plane_without_penetrating(self):
        problem = block_on_plane_problem(contact_model="cubic", num_iterations=20)
        solver = _solver()
        state = initial_state(problem)
        carry = solver.init_carry(problem, state)
        lowest = []
        for _ in range(100):
            _, state, carry, _ = solver.step(problem, state, carry)
            lowest.append(float(state.position[:, 2].min()))
        self.assertGreater(min(lowest), 0.0)
        # Resting inside the contact band, not bouncing away or creeping upward.
        self.assertLess(lowest[-1], float(problem.contact.params.d_hat))
        # Vertically at rest. (Nothing opposes a sideways drift: there is no friction.)
        self.assertLess(float(jnp.abs(state.velocity[:, 2]).max()), REST_SPEED)

    def test_stacked_blocks_stay_apart(self):
        problem = _two_blocks()
        solver = _solver()
        state = initial_state(problem)
        carry = solver.init_carry(problem, state)
        rest = np.asarray(problem.mesh.rest_positions)
        body = (rest[:, 2] > 0.33).astype(int)
        for _ in range(60):
            _, state, carry, _ = solver.step(problem, state, carry)
            self.assertGreater(float(state.position[:, 2].min()), 0.0)
            self.assertEqual(
                _vertices_inside_other_body(state.position, problem.mesh.tets, body), 0
            )
        # The upper block is resting on the lower one: neither hovering nor fallen past.
        z = np.asarray(state.position)[:, 2]
        self.assertGreater(z[body == 1].mean(), z[body == 0].mean() + 0.2)
        self.assertLess(z[body == 1].min(), z[body == 0].max() + 0.03)


# Thresholds, with the shipped checkpoint's measured value beside each.
RESIDUAL_AT_30 = 1.0e-8  # 3.0e-11 (and 1.4e-4, 1.8e-6, 3.6e-9 at 5, 10, 20 iterations)
TRAJECTORY_ERROR = 1.0e-4  # 2.6e-7 of the sag, against a 200-iteration VBD solve
SCRAMBLED_RESIDUAL = 1.0e-3  # 1.1e-7 per step over the first five steps
VBD_RATIO_FACTOR = 0.6  # 0.30 vs 0.96 at 10 iterations, 0.029 vs 0.90 at 30
SOFT_RESIDUAL = 1.0e-4  # 1.8e-6, where VBD reaches 8.0e-8
REST_SPEED = 1.0e-3  # 5.9e-7 vertical speed after 100 steps

if __name__ == "__main__":
    unittest.main()
