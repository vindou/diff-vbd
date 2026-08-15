"""The two boundary-condition API extensions: spatial Dirichlet fields and reactions.

Both close expressiveness gaps in the validation suite rather than adding solver physics,
so what is tested here is the *contract*:

* Dirichlet expressions may now reference the reference coordinates ``x``/``y``/``z``/``r``
  and evaluate per vertex, while a time-only expression must keep behaving exactly as it
  always has -- the spatial names are additions to the environment, not a reinterpretation.
* The ``"array"`` mode accepts an explicit per-vertex displacement, because a manufactured
  solution is easier to supply as data than as a string.
* ``reaction_forces`` reports the constraint reaction as the residual of the equilibrium
  equations. Its sharpest property needs no converged solve at all: the elastic energy is
  translation invariant, so the internal forces sum to zero over the mesh and the reactions
  must sum to exactly the external load, at machine precision, from *any* state.
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd import (
    assemble_dirichlet_boundary_conditions,
    assemble_problem,
    evaluate_dirichlet_targets,
    initial_state,
    reaction_forces,
    simulate,
    step,
)
from diff_vbd.model import DirichletSpec
from diff_vbd.solver.vbd import predict_inertial_target


def setUpModule():
    # conftest declares x64 for the whole suite, but ``diff_vbd.runtime_config`` flips
    # the *global* flag when a CLI test configures float32. In the default alphabetical
    # order this module runs before that happens; restore the declared state anyway so
    # its machine-precision assertions do not depend on test order.
    jax.config.update("jax_enable_x64", True)


def _membership(name, indices, num_vertices):
    mask = np.zeros((num_vertices,), dtype=bool)
    mask[indices] = True
    return type(
        "Membership",
        (),
        {
            "selector_name": name,
            "vertex_indices": jnp.asarray(indices, dtype=jnp.int32),
            "vertex_mask": jnp.asarray(mask),
        },
    )()


_TET_POSITIONS = np.array(
    [
        [3.0, 4.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 5.0],
    ],
    dtype=np.float64,
)


class SpatialDirichletExpressionTests(unittest.TestCase):
    def test_time_only_expression_behaviour_is_unchanged(self):
        """The pre-existing contract: one uniform displacement per group, targets at
        ``t + dt``, velocity from the forward difference. The spatial names must be pure
        additions to the environment, so this pins the old path bit-for-bit."""
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("drive", [0, 1], 4)
        boundary_conditions = assemble_dirichlet_boundary_conditions(
            positions,
            [membership],
            [DirichletSpec("drive", "position", ("0.5 * t", "0.0", "sin(t)"))],
        )
        target_positions, target_velocities = evaluate_dirichlet_targets(
            boundary_conditions, 1.0, 0.5
        )
        expected_displacement = np.array([0.5 * 1.5, 0.0, np.sin(1.5)])
        for vertex in (0, 1):
            np.testing.assert_allclose(
                np.asarray(target_positions)[vertex],
                _TET_POSITIONS[vertex] + expected_displacement,
            )
        expected_velocity = (
            expected_displacement - np.array([0.5, 0.0, np.sin(1.0)])
        ) / 0.5
        np.testing.assert_allclose(np.asarray(target_velocities)[0], expected_velocity)
        np.testing.assert_allclose(np.asarray(target_positions)[2], _TET_POSITIONS[2])
        np.testing.assert_allclose(np.asarray(target_velocities)[2], 0.0)

    def test_spatial_expression_evaluates_per_vertex(self):
        """One expression, different value at every vertex: the radial direction field
        that motivated the extension. ``r`` is the cylindrical radius of the *reference*
        position, so vertex (3, 4, 0) moves along (0.6, 0.8, 0)."""
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("bore", [0, 1, 2], 4)
        boundary_conditions = assemble_dirichlet_boundary_conditions(
            positions,
            [membership],
            [DirichletSpec("bore", "position", ("0.5 * x / r", "0.5 * y / r", "0.0"))],
        )
        target_positions, target_velocities = evaluate_dirichlet_targets(
            boundary_conditions, 0.0, 0.01
        )
        np.testing.assert_allclose(
            np.asarray(target_positions)[0], [3.0 + 0.3, 4.0 + 0.4, 0.0]
        )
        np.testing.assert_allclose(np.asarray(target_positions)[1], [1.5, 0.0, 0.0])
        np.testing.assert_allclose(np.asarray(target_positions)[2], [0.0, 2.5, 0.0])
        np.testing.assert_allclose(np.asarray(target_velocities), 0.0, atol=1e-12)

    def test_spatial_velocity_expression_integrates_per_vertex(self):
        """Velocity mode samples the expression at every past step, so a velocity of
        ``0.1 * x`` must accumulate ``n * dt * 0.1 * x`` after ``n`` steps -- per vertex,
        not once for the group."""
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("drive", [0, 1], 4)
        boundary_conditions = assemble_dirichlet_boundary_conditions(
            positions,
            [membership],
            [DirichletSpec("drive", "velocity", ("0.1 * x", "0.0", "0.0"))],
        )
        dt = 0.5
        target_positions, _ = evaluate_dirichlet_targets(boundary_conditions, 1.0, dt)
        # t + dt = 1.5 -> 3 accumulated samples of dt * 0.1 * x.
        np.testing.assert_allclose(
            np.asarray(target_positions)[0, 0], 3.0 + 3 * dt * 0.1 * 3.0
        )
        np.testing.assert_allclose(
            np.asarray(target_positions)[1, 0], 1.0 + 3 * dt * 0.1 * 1.0
        )

    def test_array_mode_applies_explicit_displacements(self):
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("field", [0, 2], 4)
        values = np.array([[0.1, -0.2, 0.3], [0.0, 0.5, -0.1]])
        boundary_conditions = assemble_dirichlet_boundary_conditions(
            positions,
            [membership],
            [DirichletSpec("field", "array")],
            dirichlet_values={"field": values},
        )
        target_positions, target_velocities = evaluate_dirichlet_targets(
            boundary_conditions, 3.0, 0.01
        )
        np.testing.assert_allclose(
            np.asarray(target_positions)[0], _TET_POSITIONS[0] + values[0]
        )
        np.testing.assert_allclose(
            np.asarray(target_positions)[2], _TET_POSITIONS[2] + values[1]
        )
        # Held for all time: no ramp, so the prescribed velocity is zero.
        np.testing.assert_allclose(np.asarray(target_velocities), 0.0, atol=1e-12)

    def test_array_mode_without_values_raises(self):
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("field", [0], 4)
        with self.assertRaisesRegex(ValueError, "dirichlet_values"):
            assemble_dirichlet_boundary_conditions(
                positions, [membership], [DirichletSpec("field", "array")]
            )

    def test_values_without_array_spec_raise(self):
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("clamp", [0], 4)
        with self.assertRaisesRegex(ValueError, "without an 'array'-mode"):
            assemble_dirichlet_boundary_conditions(
                positions,
                [membership],
                [DirichletSpec("clamp", "position", ("0.0", "0.0", "0.0"))],
                dirichlet_values={"clamp": np.zeros((1, 3))},
            )

    def test_wrong_value_shape_raises(self):
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("field", [0, 1], 4)
        with self.assertRaisesRegex(ValueError, "shape"):
            assemble_dirichlet_boundary_conditions(
                positions,
                [membership],
                [DirichletSpec("field", "array")],
                dirichlet_values={"field": np.zeros((3, 3))},
            )

    def test_unknown_symbol_is_still_rejected(self):
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("drive", [0], 4)
        with self.assertRaisesRegex(ValueError, "Unsupported symbol"):
            assemble_dirichlet_boundary_conditions(
                positions,
                [membership],
                [DirichletSpec("drive", "position", ("position", "0.0", "0.0"))],
            )

    def test_spatial_expression_drives_the_solver_per_vertex(self):
        """End to end through ``step``: two driven vertices of one group land on two
        *different* targets, which is the capability the whole extension exists for."""
        positions = jnp.asarray(_TET_POSITIONS)
        tets = jnp.asarray(np.array([[0, 2, 1, 3]], dtype=np.int32))
        membership = _membership("bore", [0, 1], 4)
        boundary_conditions = assemble_dirichlet_boundary_conditions(
            positions,
            [membership],
            [DirichletSpec("bore", "position", ("0.5 * x / r", "0.5 * y / r", "0.0"))],
        )
        problem = assemble_problem(
            positions,
            tets,
            boundary_conditions,
            dt=0.1,
            num_iterations=1,
            external_acceleration=(0.0, 0.0, 0.0),
        )
        next_state = step(problem, initial_state(problem))
        np.testing.assert_allclose(
            np.asarray(next_state.position)[0], [3.3, 4.4, 0.0], atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(next_state.position)[1], [1.5, 0.0, 0.0], atol=1e-12
        )


class PerComponentDirichletTests(unittest.TestCase):
    """Axis-aligned partial constraints: the roller / symmetry-plane support.

    The quantitative anchor is the classic uniaxial fixture, which is *only*
    expressible with per-component constraints: a block compressed between two
    frictionless platens (z-rollers top and bottom) with two point pins killing the
    in-plane rigid modes, placed on the symmetry axes where the exact field vanishes.
    The exact solution is homogeneous uniaxial stress -- linear in x, so P1 elements
    represent it exactly and the measured error is solver error alone. The field is
    only correct *because* the ends slide: a bonded platen produces barreling and a
    different stiffness, so agreement here is direct evidence the free axes are truly
    free while the constrained axis is truly pinned.
    """

    @staticmethod
    def _kuhn_block(cells):
        """Structured Kuhn-split block on [-0.5, 0.5]^2 x [0, 1]: conforms by
        construction, and its winding is fixed up to positive orientation."""
        line = np.linspace(-0.5, 0.5, cells + 1)
        axis = np.linspace(0.0, 1.0, cells + 1)
        grid_x, grid_y, grid_z = np.meshgrid(line, line, axis, indexing="ij")
        positions = np.stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()], axis=1)

        def node(i, j, k):
            return (i * (cells + 1) + j) * (cells + 1) + k

        kuhn = (
            (0b000, 0b100, 0b110, 0b111),
            (0b000, 0b110, 0b010, 0b111),
            (0b000, 0b010, 0b011, 0b111),
            (0b000, 0b011, 0b001, 0b111),
            (0b000, 0b001, 0b101, 0b111),
            (0b000, 0b101, 0b100, 0b111),
        )
        tets = []
        for i in range(cells):
            for j in range(cells):
                for k in range(cells):
                    corner = [
                        node(i + (b >> 2 & 1), j + (b >> 1 & 1), k + (b & 1))
                        for b in range(8)
                    ]
                    for tet in kuhn:
                        tets.append([corner[v] for v in tet])
        tets = np.asarray(tets, dtype=np.int32)
        volumes = np.linalg.det(positions[tets][:, 1:] - positions[tets][:, :1])
        tets[volumes < 0] = tets[volumes < 0][:, [0, 2, 1, 3]]
        return positions, tets

    def test_uniaxial_roller_fixture_reproduces_the_homogeneous_solution(self):
        mu, lam = 1.1772e7, 1.7658e7
        youngs = mu * (3 * lam + 2 * mu) / (lam + mu)
        poisson = lam / (2 * (lam + mu))
        delta = 1.0e-3

        positions, tets = self._kuhn_block(4)
        z = positions[:, 2]
        top = np.isclose(z, 1.0)
        bottom = np.isclose(z, 0.0)
        # Point pins on the symmetry axes, at interior vertices where the exact field
        # has u_x = u_y = 0 -- so they remove the rigid modes without perturbing it.
        axis_pin = (
            np.isclose(positions[:, 0], 0.0)
            & np.isclose(positions[:, 1], 0.0)
            & np.isclose(z, 0.5)
        )
        y_pin = (
            np.isclose(positions[:, 0], 0.25)
            & np.isclose(positions[:, 1], 0.0)
            & np.isclose(z, 0.5)
        )
        self.assertEqual(int(axis_pin.sum()), 1)
        self.assertEqual(int(y_pin.sum()), 1)

        boundary_conditions = assemble_dirichlet_boundary_conditions(
            jnp.asarray(positions),
            [
                _membership_from_mask("top", top),
                _membership_from_mask("bottom", bottom),
                _membership_from_mask("axis", axis_pin),
                _membership_from_mask("ypin", y_pin),
            ],
            [
                DirichletSpec(
                    "top", "position", ("0.0", "0.0", f"-{delta!r}"), (False, False, True)
                ),
                DirichletSpec(
                    "bottom", "position", ("0.0", "0.0", "0.0"), (False, False, True)
                ),
                DirichletSpec(
                    "axis", "position", ("0.0", "0.0", "0.0"), (True, True, False)
                ),
                DirichletSpec(
                    "ypin", "position", ("0.0", "0.0", "0.0"), (False, True, False)
                ),
            ],
        )
        problem = assemble_problem(
            jnp.asarray(positions),
            jnp.asarray(tets),
            boundary_conditions,
            dt=1000.0,
            num_iterations=10,
            external_acceleration=(0.0, 0.0, 0.0),
            mu=mu,
            lam=lam,
            density=1.0,
            eps=1.0e-6,
            acceleration_enabled=True,
            chebyshev_rho=0.95,
        )
        final, _history = simulate(
            problem, initial_state(problem), num_steps=60, show_progress=False
        )
        displacement = np.asarray(final.position) - positions

        # Constrained axes are pinned exactly (the constraint is an overwrite, so this
        # is equality, not closeness); free axes of the same vertices actually slid.
        np.testing.assert_array_equal(
            np.asarray(final.position)[top, 2], np.full(int(top.sum()), 1.0 - delta)
        )
        np.testing.assert_array_equal(
            np.asarray(final.position)[bottom, 2], np.zeros(int(bottom.sum()))
        )
        self.assertGreater(
            np.abs(displacement[bottom][:, :2]).max(),
            0.5 * poisson * delta * 0.4,
            "platen face never slid: the free axes of the roller are not free",
        )

        # The homogeneous uniaxial-stress field, everywhere, against the exact form.
        exact = np.stack(
            [
                poisson * delta * positions[:, 0],
                poisson * delta * positions[:, 1],
                -delta * z,
            ],
            axis=1,
        )
        self.assertLess(np.abs(displacement - exact).max() / delta, 5.0e-3)

        # The platen load through the reactions: sigma_zz * A = E * delta for a unit
        # cube, to a few parts in ten thousand (measured 6e-4 at this budget).
        reactions = np.asarray(reaction_forces(problem, final))
        load = -reactions[top][:, 2].sum()
        self.assertAlmostEqual(load / (youngs * delta), 1.0, delta=5.0e-3)

    def test_component_mask_is_assembled_per_axis(self):
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("roller", [0, 1], 4)
        boundary_conditions = assemble_dirichlet_boundary_conditions(
            positions,
            [membership],
            [DirichletSpec("roller", "position", ("0.0", "0.0", "0.0"), (False, False, True))],
        )
        mask = np.asarray(boundary_conditions.dirichlet_component_mask)
        np.testing.assert_array_equal(mask[0], [False, False, True])
        np.testing.assert_array_equal(mask[1], [False, False, True])
        np.testing.assert_array_equal(mask[2], [False, False, False])
        # dirichlet_mask stays the any-component mask; fully_constrained excludes rollers
        self.assertTrue(bool(boundary_conditions.dirichlet_mask[0]))
        self.assertFalse(bool(boundary_conditions.fully_constrained_mask[0]))

    def test_axes_constraining_nothing_raise(self):
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("null", [0], 4)
        with self.assertRaisesRegex(ValueError, "constrains no axis"):
            assemble_dirichlet_boundary_conditions(
                positions,
                [membership],
                [DirichletSpec("null", "position", ("0.0", "0.0", "0.0"), (False, False, False))],
            )

    def test_unconstrained_axes_of_targets_stay_at_reference(self):
        """The x and y expressions of a z-roller are ignored: a stale expression on an
        inactive axis must not leak into the targets or the prescribed velocity."""
        positions = jnp.asarray(_TET_POSITIONS)
        membership = _membership("roller", [0], 4)
        boundary_conditions = assemble_dirichlet_boundary_conditions(
            positions,
            [membership],
            [DirichletSpec("roller", "position", ("99.0", "99.0", "0.5 * t"), (False, False, True))],
        )
        target_positions, target_velocities = evaluate_dirichlet_targets(
            boundary_conditions, 1.0, 0.5
        )
        np.testing.assert_allclose(
            np.asarray(target_positions)[0], _TET_POSITIONS[0] + [0.0, 0.0, 0.75]
        )
        np.testing.assert_allclose(np.asarray(target_velocities)[0], [0.0, 0.0, 0.5])


class SpatialBodyForceConfigTests(unittest.TestCase):
    """The YAML face of spatially varying loads: same expression language as Dirichlet."""

    def test_numeric_body_force_passes_through_unchanged(self):
        from diff_vbd.config.loader import _parse_body_force, resolve_body_force

        parsed = _parse_body_force([0.0, 0.0, -9.81])
        self.assertEqual(parsed, (0.0, 0.0, -9.81))
        positions = np.zeros((4, 3))
        self.assertEqual(resolve_body_force(parsed, positions), (0.0, 0.0, -9.81))

    def test_expression_body_force_evaluates_per_vertex(self):
        from diff_vbd.config.loader import _parse_body_force, resolve_body_force

        parsed = _parse_body_force(["sin(x) * 2.0", 0.0, "-9.81 * z / r"])
        positions = np.array([[1.0, 0.0, 2.0], [0.0, 2.0, 4.0]])
        field = np.asarray(resolve_body_force(parsed, positions))
        np.testing.assert_allclose(field[:, 0], np.sin(positions[:, 0]) * 2.0)
        np.testing.assert_allclose(field[:, 1], 0.0)
        np.testing.assert_allclose(
            field[:, 2],
            -9.81 * positions[:, 2] / np.hypot(positions[:, 0], positions[:, 1]),
        )

    def test_time_dependent_body_force_is_rejected(self):
        """The field is evaluated once at assembly; an expression in ``t`` would
        silently freeze at its t=0 value, which is worse than refusing."""
        from diff_vbd.config.loader import _parse_body_force

        with self.assertRaisesRegex(ValueError, "references 't'"):
            _parse_body_force(["0.0", "0.0", "-9.81 * t"])


class ManufacturedSolutionTests(unittest.TestCase):
    """Fast invariants of the MMS helper; the convergence study lives in
    test_validation. These pin the *derivation*, which the study then trusts."""

    _MU, _LAM = 1.1772e7, 1.7658e7

    def test_rest_state_of_the_plain_energy_is_stress_free(self):
        from diff_vbd.validation.manufactured import _plain_stable_neo_hookean_energy

        piola = jax.grad(
            lambda f: _plain_stable_neo_hookean_energy(self._MU, self._LAM, f)
        )(jnp.eye(3))
        self.assertLess(float(jnp.abs(piola).max()), 1.0e-8 * self._MU)

    def test_linear_displacement_field_needs_no_body_force(self):
        """Constant F means constant P, and the divergence of a constant vanishes --
        the manufactured force must be identically zero, not merely small. This is the
        continuum counterpart of the discrete patch test."""
        from diff_vbd.validation import manufactured_solution

        transform = jnp.asarray(
            [[0.02, 0.01, 0.0], [0.0, -0.01, 0.03], [0.01, 0.0, 0.02]]
        )
        solution = manufactured_solution(
            lambda X: transform @ X + jnp.asarray([1.0, -2.0, 0.5]),
            mu=self._MU,
            lam=self._LAM,
        )
        points = np.random.default_rng(0).uniform(-5.0, 5.0, (32, 3))
        self.assertLess(np.abs(solution.body_force_at(points)).max(), 1.0e-6)

    def test_autodiff_divergence_matches_finite_differences(self):
        """Checks the calculus wiring (jacfwd over the Piola map), not the model: both
        sides use the same plain energy, so agreement here plus the constitutive tier's
        plain-vs-solver comparison closes the independence argument end to end."""
        from diff_vbd.validation import manufactured_solution
        from diff_vbd.validation.manufactured import _plain_stable_neo_hookean_energy

        def displacement(X):
            return 0.1 * jnp.array(
                [
                    jnp.sin(0.3 * X[0]) * jnp.cos(0.2 * X[1]),
                    jnp.cos(0.25 * X[1]) * jnp.sin(0.15 * X[2]),
                    jnp.sin(0.2 * X[0] + 0.1 * X[2]),
                ]
            )

        solution = manufactured_solution(displacement, mu=self._MU, lam=self._LAM)
        piola = jax.jit(
            lambda X: jax.grad(
                lambda f: _plain_stable_neo_hookean_energy(self._MU, self._LAM, f)
            )(jnp.eye(3) + jax.jacfwd(displacement)(X))
        )
        step = 1.0e-5
        point = jnp.asarray([1.0, 2.0, 3.0])
        divergence = np.zeros(3)
        for axis in range(3):
            offset = jnp.zeros(3).at[axis].set(step)
            divergence += (
                np.asarray(piola(point + offset)) - np.asarray(piola(point - offset))
            )[:, axis] / (2.0 * step)
        derived = solution.body_force_at(np.asarray(point)[None])[0]
        self.assertLess(
            np.abs(-divergence - derived).max() / np.abs(derived).max(), 1.0e-6
        )

    def test_consistent_load_totals_the_integrated_body_force(self):
        """Global check of the quadrature: summed consistent nodal forces must equal
        the volume integral of b (partition of unity), and agree with the lumped total
        to the O(h^2) their pointwise difference predicts."""
        from diff_vbd.setup.topology import build_lumped_masses
        from diff_vbd.validation import (
            consistent_load_acceleration,
            lumped_load_acceleration,
            manufactured_solution,
        )

        def displacement(X):
            return 0.05 * jnp.array(
                [jnp.sin(0.4 * X[0]), jnp.cos(0.3 * X[1]), jnp.sin(0.2 * X[2])]
            )

        solution = manufactured_solution(displacement, mu=self._MU, lam=self._LAM)
        positions, tets = PerComponentDirichletTests._kuhn_block(3)
        density = 2.0
        mass = np.asarray(
            build_lumped_masses(jnp.asarray(positions), jnp.asarray(tets))
        ) * density
        lumped = lumped_load_acceleration(solution, positions, density=density)
        consistent = consistent_load_acceleration(
            solution, positions, tets, mass, density=density
        )
        total_lumped = (mass[:, None] * lumped).sum(axis=0)
        total_consistent = (mass[:, None] * consistent).sum(axis=0)
        scale = np.abs(total_consistent).max()
        np.testing.assert_allclose(total_consistent, total_lumped, atol=0.02 * scale)
        self.assertGreater(
            np.abs(mass[:, None] * (consistent - lumped)).max(),
            0.0,
            "the two weightings should differ pointwise for a curved field",
        )


def _membership_from_mask(name, mask):
    return type(
        "Membership",
        (),
        {
            "selector_name": name,
            "vertex_indices": jnp.asarray(np.flatnonzero(mask), dtype=jnp.int32),
            "vertex_mask": jnp.asarray(mask),
        },
    )()


class ReactionForceTests(unittest.TestCase):
    def _hanging_bar(self):
        positions = jnp.asarray(_TET_POSITIONS)
        tets = jnp.asarray(np.array([[0, 2, 1, 3]], dtype=np.int32))
        free_mask = jnp.asarray(np.array([0.0, 1.0, 1.0, 1.0]))
        problem = assemble_problem(
            positions,
            tets,
            free_mask,
            dt=0.05,
            num_iterations=2,
            mu=1.0e5,
            lam=1.0e5,
            density=2.0,
            external_acceleration=(0.0, 0.0, -9.81),
        )
        return problem, initial_state(problem)

    def test_reactions_sum_to_the_external_load_from_any_state(self):
        """Translation invariance of the elastic energy makes the internal forces sum to
        zero over the mesh, so the reactions must sum to exactly the total weight -- at
        machine precision, from any state, converged or not. This is the identity that
        makes the reaction a trustworthy load cell."""
        problem, state = self._hanging_bar()
        total_weight = 9.81 * float(jnp.sum(problem.topology.mass))
        for scale in (1.0, 1.1):
            perturbed = initial_state(problem, position=state.position * scale)
            reactions = np.asarray(reaction_forces(problem, perturbed))
            np.testing.assert_allclose(
                reactions.sum(axis=0), [0.0, 0.0, total_weight], atol=1e-9
            )

    def test_reactions_vanish_at_rest_with_no_load(self):
        positions = jnp.asarray(_TET_POSITIONS)
        tets = jnp.asarray(np.array([[0, 2, 1, 3]], dtype=np.int32))
        free_mask = jnp.asarray(np.array([0.0, 1.0, 1.0, 1.0]))
        problem = assemble_problem(
            positions,
            tets,
            free_mask,
            external_acceleration=(0.0, 0.0, 0.0),
        )
        reactions = np.asarray(reaction_forces(problem, initial_state(problem)))
        # The rest-state force cancellation (alpha zeroes the rest stress) is exact in
        # algebra but floating-point in practice, so "zero" means machine epsilon
        # relative to the internal-force scale mu * h^2 ~ 1e6 here -- about 1e-10.
        np.testing.assert_allclose(reactions, 0.0, atol=1e-8)

    def test_variational_form_matches_static_form_in_the_quasi_static_limit(self):
        """With zero velocity the inertial target is ``x + dt^2 a_ext``, so the discrete
        inertia force reduces to exactly ``-M a_ext`` and the two readings must agree.
        This is also the guard against double-counting the external load: if the static
        subtraction ever leaked into the variational path, this would be off by one
        weight."""
        problem, state = self._hanging_bar()
        inertial_target = predict_inertial_target(problem, state)
        static = np.asarray(reaction_forces(problem, state))
        variational = np.asarray(
            reaction_forces(problem, state, inertial_target=inertial_target)
        )
        np.testing.assert_allclose(variational, static, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
