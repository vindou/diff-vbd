"""The experimental megakernel solver on a CUDA device: forward, gradient, and behaviour.

Skipped as a whole when there is no CUDA device or the solver's libraries are not built
(``python -m diff_vbd.solver.newton_mk.build``).

What is checked:

- forward: the megakernel's end-of-step positions against ``reference_step`` (plain JAX, no kernel),
  both taken to a tight stop ratio, on a block landing on a plane with friction and on two blocks
  with mesh-mesh contact; and the kernel's own stop test re-evaluated in JAX at its answer;
- derivative: ``jax.grad`` through ``differentiable_step`` against the implicit rule called directly;
- finite differences of a loss through re-solved steps against that gradient, at the trust tolerance,
  with collider contact and with mesh-mesh pairs and the adaptive first iterate;
- the gradient's refusal of a step above the trust ratio, and ``require_converged=False``;
- constitutive laws: for every law of ``solver.constitutive``, the elastic kernel's energy, gradient
  and Hessian blocks against ``jax.grad`` and ``jax.hessian`` of ``materials.tet_energy`` (at rest,
  near rest, under large and inverting deformations, past the Gent limit and below the Ogden
  stretch floor), a contact step against the JAX reference, and the step gradient;
- behaviour: a rollout through ``simulate``, a stack of ten cubes converging at every step, the
  not-converged error and the accept option.

Tolerances are the measured values with a margin of about ten.
"""

import dataclasses
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _meshes import block_on_plane_problem, kuhn_grid
from diff_vbd import initial_state, simulate
from diff_vbd.setup.problem_builder import assemble_problem
from diff_vbd.solver.newton_mk import NewtonMkOptions, library

pytestmark = pytest.mark.cuda


def setUpModule():
    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() != "gpu":
        raise unittest.SkipTest("newton_mk needs a CUDA device")
    try:
        library.check()
    except library.NewtonMkLibraryError as error:
        raise unittest.SkipTest(str(error))


def landing_block(**kwargs):
    """A block that reaches the ground plane within a few steps, with friction."""
    return block_on_plane_problem(contact_model="cubic", contact_friction_mu=0.4, **kwargs)


def two_blocks(**kwargs):
    """Two free blocks, one resting above the other, over a ground plane: mesh-mesh pairs."""
    # The lower block starts just above the ground and the upper one 0.012 above it (inside the
    # query radius of 1.5 d_hat), so mesh pairs exist from the first step and close within a few.
    lower, lower_tets = kuhn_grid(3, 3, 2, spacing=0.25, origin=(0.0, 0.0, 0.005))
    upper, upper_tets = kuhn_grid(3, 3, 2, spacing=0.25, origin=(0.03, 0.02, 0.267))
    positions = jnp.concatenate([lower, upper])
    tets = jnp.concatenate([lower_tets, upper_tets + lower.shape[0]])
    options = dict(
        dt=0.01, num_iterations=15, mu=200.0, lam=200.0, external_acceleration=(0.0, 0.0, -9.81),
        colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}],
        contact_d_hat=1.0e-2, contact_model="cubic", self_collision=True, contact_capacity=2048,
        contact_max_per_vertex=64,
    )
    options.update(kwargs)
    return assemble_problem(positions, tets, jnp.ones((positions.shape[0],)), **options)


def stack(count=10, cells=4, **kwargs):
    """``count`` free cubes stacked over a ground plane, each a little off the one below.

    The hard case for the Newton loop: once the cubes meet, residuals rise and fall for many passes
    while the contacts sort themselves out. A stall rule that reads that as "no progress" leaves
    early with a large residual (an earlier rule did).
    """
    size = 0.2
    spacing = size / cells
    rng = np.random.default_rng(10)
    positions, tets, offset = [], [], 0
    for layer in range(count):
        shift = rng.uniform(-0.3, 0.3, 2) * spacing
        # Half a cell above the ground and a third of a cell between cubes: the lowest cube lands after
        # about twenty steps and the ones above run into it.
        origin = (shift[0], shift[1], 0.5 * spacing + layer * (size + 0.3 * spacing))
        block, block_tets = kuhn_grid(cells + 1, cells + 1, cells + 1, spacing=spacing, origin=origin)
        positions.append(np.asarray(block))
        tets.append(np.asarray(block_tets) + offset)
        offset += block.shape[0]
    positions, tets = jnp.asarray(np.concatenate(positions)), jnp.asarray(np.concatenate(tets))
    options = dict(
        dt=1.0 / 300.0, num_iterations=10, mu=1.0e5, lam=1.0e5, external_acceleration=(0.0, 0.0, -9.81),
        colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}],
        contact_d_hat=0.15 * spacing, contact_model="cubic", self_collision=True, contact_capacity=16384,
        contact_max_per_vertex=256,
    )
    options.update(kwargs)
    return assemble_problem(positions, tets, jnp.ones((positions.shape[0],)), **options)


TIGHT = NewtonMkOptions(stop_ratio=1.0e-9, round_off_ratio=1.0e-10, pair_capacity=2048, max_newton_passes=200)


def advance(solver, problem, steps):
    """States before each of ``steps`` steps and after the last, with the carry before each."""
    state = initial_state(problem)
    carry = solver.init_carry(problem, state)
    states, carries = [state], [carry]
    for _ in range(steps):
        result = solver.step(problem, state, carry)
        state, carry = result.state, result.carry
        states.append(state)
        carries.append(carry)
    return states, carries


class ForwardTests(unittest.TestCase):
    def _against_reference(self, problem, steps, tolerance, options=TIGHT):
        from diff_vbd.solver.newton_mk import NewtonMkSolver
        from diff_vbd.solver.newton_mk.reference import reference_step

        solver = NewtonMkSolver(options)
        states, carries = advance(solver, problem, steps)
        worst, pairs = 0.0, 0
        for index in range(steps):
            state, carry = states[index], carries[index]
            self.assertTrue(carries[index + 1].report.converged, f"step {index}")
            pairs = max(pairs, carries[index + 1].report.pairs_found)
            reference = reference_step(problem, state, options, carry.previous_velocity)
            self.assertTrue(reference.converged, f"reference, step {index}: residual {reference.residual:.3e}")
            moved = float(jnp.max(jnp.abs(reference.position - state.position)))
            difference = float(jnp.max(jnp.abs(states[index + 1].position - reference.position)))
            worst = max(worst, difference / moved)
            report = carries[index + 1].report
            print(f"newton_mk forward: step {index}: |x_mk - x_ref| {difference:.2e}, moved {moved:.2e}, "
                  f"passes {report.passes} / {reference.passes}, residual {report.residual:.1e} / "
                  f"{reference.residual:.1e}, threshold {report.threshold:.1e}, pairs {report.pairs_found}, "
                  f"stalled {report.stalled}")
        self.assertLess(worst, tolerance)
        return pairs

    def test_block_landing_on_a_plane_matches_the_jax_reference(self):
        self._against_reference(landing_block(), steps=6, tolerance=1.0e-6)

    def test_two_blocks_in_mesh_contact_match_the_jax_reference(self):
        # Stiffer and in free fall at first: the line search's rounding floor sits near 3e-8 of the start
        # residual here, so this scene is run at a stop ratio of 1e-7, not the tight one.
        options = dataclasses.replace(TIGHT, stop_ratio=1.0e-7, round_off_ratio=1.0e-8)
        pairs = self._against_reference(two_blocks(), steps=10, tolerance=1.0e-4, options=options)
        self.assertGreater(pairs, 0, "the scene never produced a mesh pair, so it tests nothing new")

    def test_the_adaptive_first_iterate_matches_the_jax_reference(self):
        # The other tests start each step from the previous position; this one runs the kernel's
        # truncation of the adaptive guess (stage A of the megakernel).
        self._against_reference(landing_block(), steps=6, tolerance=1.0e-6,
                                options=dataclasses.replace(TIGHT, initial_guess="adaptive"))

    def test_the_stop_test_holds_in_jax_at_the_kernels_answer(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver
        from diff_vbd.solver.newton_mk.reference import reference_step

        problem = landing_block()
        solver = NewtonMkSolver(NewtonMkOptions(pair_capacity=2048))
        states, carries = advance(solver, problem, 4)
        # A reference step that is allowed no Newton pass only builds the threshold: same number.
        report = carries[4].report
        check = reference_step(problem, states[3], solver.options, carries[3].previous_velocity, max_passes=0)
        self.assertAlmostEqual(check.threshold, report.threshold, delta=1.0e-9 * report.threshold)
        # The free residual at the kernel's answer, evaluated by the JAX frame and gradient.
        from diff_vbd.solver.newton_mk import reference
        from diff_vbd.solver.newton_mk.solver import SEPARATION_FRACTION
        from diff_vbd.solver.stepping import predict_inertial_target

        options, x = solver.options, states[4].position
        d_hat = float(problem.contact.params.d_hat)
        radius = options.query_radius_factor * d_hat
        detected = reference.detect_on_host(problem, x, radius, options.pair_capacity)
        _, residual = reference._start_residuals(
            detected, x, predict_inertial_target(problem, states[3]), states[3].position,
            jnp.asarray(radius), jnp.asarray(options.gap_fraction), jnp.asarray(SEPARATION_FRACTION * d_hat),
            near=options.near_separations, probe=options.probe_separations)
        print(f"newton_mk forward: free residual at the kernel's answer {float(residual):.3e} (kernel "
              f"{report.residual:.3e}), threshold {report.threshold:.3e}")
        self.assertLessEqual(float(residual), report.threshold * (1.0 + 1.0e-6))
        self.assertAlmostEqual(float(residual), report.residual, delta=1.0e-6 * report.threshold)

    def test_the_first_newton_update_solves_the_system_assembled_outside_the_kernel(self):
        # Pass level, independent of the kernel's own assembly and PCG: with the linear solve taken
        # to a tight tolerance in double precision, the megakernel's first update direction d must
        # satisfy P (H d + g) = 0, with g the gradient from JAX autodiff, H summed here from the
        # stand-alone block kernels (Gauss-Newton pair blocks, as on a first pass) and P the contact
        # frame's projection computed in JAX.
        from diff_vbd.solver.newton_mk import NewtonMkSolver, coarse, frame, kernel
        from diff_vbd.solver.newton_mk.gradient import detect_at
        from diff_vbd.solver.newton_mk.linearization import _projector
        from diff_vbd.solver.newton_mk.stepping import objective_gradient, truncate_from_anchor

        problem = two_blocks()
        options = NewtonMkOptions(pair_capacity=2048)
        solver = NewtonMkSolver(options)
        states, carries = advance(solver, problem, 4)
        state, carry = states[3], carries[3]
        setup = solver.prepare(problem, state, carry)
        tight = kernel.KernelSettings(single=False, near_separations=options.near_separations,
                                      probe_separations=options.probe_separations, forcing=1.0e-12, max_cg=5000,
                                      max_backtracks=options.max_backtracks)
        # Called without a guess: the kernel takes x0 as it is and the threshold given (0: never stop).
        detected = detect_at(solver, problem, carry, state.position)
        x0, _ = truncate_from_anchor(detected, state.position, setup.first, **setup.device)
        result = kernel.make_step(carry.detector, tight)(
            detected, setup.space, x0, setup.target, state.position, setup.prescribed_position,
            jnp.asarray(0.0, x0.dtype), budget=1, **setup.device)
        row = np.asarray(result.rows[0])
        alpha = float(row[3])
        self.assertEqual(float(row[5]), 0.0, "the update was truncated; pick another step")
        self.assertEqual(float(row[9]), 0.0, "bad curvature or a non-descent direction")
        d = (result.position - x0) / alpha

        locked = problem.boundary_conditions.dirichlet_component_mask
        g = jnp.where(locked, 0.0, objective_gradient(detected, x0, setup.target, state.position))
        contact = frame.contact_frame(detected, x0, g, setup.device["query_radius"], setup.device["relaxation"],
                                      setup.device["separation"], near_separations=options.near_separations,
                                      probe_separations=options.probe_separations)
        project = _projector(contact, x0.shape[0])
        apply = lambda v: jnp.einsum("vij,vj->vi", project, v)  # noqa: E731
        vertex, tets, tet, pairs, pair = coarse.hessian_blocks(detected, x0, state.position, gn=jnp.asarray(True))
        product = jnp.einsum("vij,vj->vi", vertex, d)
        product = product.at[tets].add(jnp.einsum("eabij,ebj->eai", tet, d[tets]))
        product = product.at[pairs].add(jnp.einsum("eabij,ebj->eai", pair, d[pairs]))
        rms = lambda v: float(jnp.sqrt(jnp.mean(v * v)))  # noqa: E731
        outside, residual, right = rms(d - apply(d)), rms(apply(product + g)), rms(apply(g))
        print(f"newton_mk first update: |P(Hd + g)| / |Pg| {residual / right:.2e}, |d - Pd| / |d| {outside / rms(d):.2e}, "
              f"step length {alpha:g}, CG {int(row[2])}, pairs {int(result.found)}")
        self.assertLess(outside, 1.0e-12 * rms(d))
        self.assertLess(residual, 1.0e-8 * right)

    def test_no_contact_cantilever_runs(self):
        from _meshes import cantilever_problem
        from diff_vbd.solver.newton_mk import NewtonMkSolver

        problem = cantilever_problem()
        final, _ = simulate(problem, initial_state(problem), 3, show_progress=False,
                            solver=NewtonMkSolver(NewtonMkOptions(pair_capacity=64)))
        self.assertTrue(bool(jnp.all(jnp.isfinite(final.position))))


class QuadraticForwardTests(ForwardTests):
    """The megakernel's own quadratic (10-node) element, checked against plain JAX: against the
    reference solver's converged steps, and, at the level of one Newton update, against a system
    whose gradient is JAX autodiff of the potential and whose Hessian is ``jax.hessian`` of
    ``materials.tet10_energy`` (``kernels._quadratic_elastic_blocks``), neither of which shares code
    with the kernel's element."""

    @staticmethod
    def _problem(**kwargs):
        from _meshes import cantilever_problem

        return cantilever_problem(quadratic=True, **kwargs)

    # The contact scenes of the base class do not apply: quadratic tets take no mesh contact.
    test_block_landing_on_a_plane_matches_the_jax_reference = None
    test_two_blocks_in_mesh_contact_match_the_jax_reference = None
    test_the_adaptive_first_iterate_matches_the_jax_reference = None
    test_the_stop_test_holds_in_jax_at_the_kernels_answer = None
    test_no_contact_cantilever_runs = None

    def test_a_quadratic_cantilever_matches_the_jax_reference(self):
        self._against_reference(self._problem(), steps=4, tolerance=1.0e-6)

    def test_a_stiff_nearly_incompressible_quadratic_cantilever_matches_the_jax_reference(self):
        # Poisson ratio 0.49: lam = 49 mu.
        self._against_reference(self._problem(mu=50.0, lam=2450.0), steps=4, tolerance=1.0e-6)

    def test_the_first_newton_update_solves_the_system_assembled_outside_the_kernel(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver, coarse, kernel
        from diff_vbd.solver.newton_mk.gradient import detect_at
        from diff_vbd.solver.newton_mk.stepping import objective_gradient

        problem = self._problem()
        options = NewtonMkOptions(pair_capacity=64)
        solver = NewtonMkSolver(options)
        states, carries = advance(solver, problem, 4)  # sagging under gravity: a deformed, moving state
        state, carry = states[3], carries[3]
        setup = solver.prepare(problem, state, carry)
        tight = kernel.KernelSettings(single=False, near_separations=options.near_separations,
                                      probe_separations=options.probe_separations, forcing=1.0e-12, max_cg=5000,
                                      max_backtracks=options.max_backtracks)
        detected = detect_at(solver, problem, carry, state.position)
        x0 = setup.first
        result = kernel.make_step(carry.detector, tight)(
            detected, setup.space, x0, setup.target, state.position, setup.prescribed_position,
            jnp.asarray(0.0, x0.dtype), budget=1, **setup.device)
        row = np.asarray(result.rows[0])
        alpha = float(row[3])
        self.assertEqual(float(row[9]), 0.0, "bad curvature or a non-descent direction")
        d = (result.position - x0) / alpha

        locked = problem.boundary_conditions.dirichlet_component_mask
        g = jnp.where(locked, 0.0, objective_gradient(detected, x0, setup.target, state.position))
        vertex, tets, tet, _, _ = coarse.hessian_blocks(detected, x0, state.position)
        self.assertEqual(tet.shape[1:], (10, 10, 3, 3))
        product = jnp.einsum("vij,vj->vi", vertex, d)
        product = product.at[tets].add(jnp.einsum("eabij,ebj->eai", tet, d[tets]))
        rms = lambda v: float(jnp.sqrt(jnp.mean(v * v)))  # noqa: E731
        residual, right = rms(jnp.where(locked, 0.0, product + g)), rms(g)
        print(f"newton_mk quadratic first update: |H d + g| / |g| {residual / right:.2e}, step length {alpha:g}, "
              f"CG {int(row[2])}, |d| {rms(d):.2e}")
        self.assertGreater(rms(d), 0.0)
        self.assertLess(residual, 1.0e-8 * right)

    def test_quadratic_tets_refuse_what_they_do_not_implement(self):
        from diff_vbd.solver import constitutive
        from diff_vbd.solver.newton_mk import NewtonMkSolver

        problem = self._problem()
        other_law = dataclasses.replace(problem, material=dataclasses.replace(problem.material, law=constitutive.gent(30.0)))
        solver = NewtonMkSolver(NewtonMkOptions(pair_capacity=64))
        state = initial_state(other_law)
        with self.assertRaisesRegex(NotImplementedError, "stable Neo-Hookean law only"):
            solver.step(other_law, state, solver.init_carry(other_law, state))


class GradientTests(unittest.TestCase):
    def setUp(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver

        self.problem = landing_block()
        self.options = NewtonMkOptions(pair_capacity=2048, max_newton_passes=200)
        self.solver = NewtonMkSolver(self.options)
        states, carries = advance(self.solver, self.problem, 4)  # in contact by now
        self.state, self.carry = states[4], carries[4]
        self.weights = jax.random.normal(jax.random.PRNGKey(0), self.state.position.shape)
        material = self.problem.material
        self.theta = (material.mu, material.lam, self.state.position, self.state.velocity)

    def _grad(self):
        from diff_vbd.solver.newton_mk import differentiable_step

        step = differentiable_step(self.solver, self.problem, self.state, self.carry)
        loss = lambda mu, lam, xp, vp: jnp.vdot(self.weights, step(mu, lam, xp, vp))
        return jax.grad(loss, argnums=(0, 1, 2, 3))(*self.theta), step

    def test_grad_through_the_step_is_the_direct_rule(self):
        from diff_vbd.solver.newton_mk import gradient

        grads, step = self._grad()
        x = step.last.state.position
        detected = gradient.detect_at(self.solver, self.problem, self.carry, x)
        (d_mu, d_lam), (d_xp, d_vp), info = gradient.make_implicit_gradient(self.options)(
            detected, self.carry.space, x, *self.theta, self.weights)
        self.assertEqual(int(info[1]), 0, "the adjoint solve met negative curvature")
        for name, a, b in zip(("mu", "lam", "previous position", "previous velocity"), grads, (d_mu, d_lam, d_xp, d_vp)):
            relative = float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))
            print(f"newton_mk gradient: custom_vjp against the direct rule, {name}: {relative:.1e}")
            self.assertLess(relative, 1.0e-10, name)

    def test_grad_matches_finite_differences(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver

        grads, _ = self._grad()
        tight = NewtonMkSolver(dataclasses.replace(self.options, stop_ratio=1.0e-10, round_off_ratio=0.0,
                                                   on_not_converged="accept"))
        problem, state, material = self.problem, self.state, self.problem.material
        carry = dataclasses.replace(tight.init_carry(problem, state), previous_velocity=self.carry.previous_velocity)

        def loss_at(problem_, state_):
            return float(jnp.vdot(self.weights, tight.step(problem_, state_, carry).state.position))

        key = jax.random.PRNGKey(5)
        shape = state.position.shape
        s_mu = jax.random.normal(key, jnp.shape(material.mu)) * material.mu
        s_lam = jax.random.normal(jax.random.fold_in(key, 1), jnp.shape(material.lam)) * material.lam
        s_x = jax.random.normal(jax.random.fold_in(key, 2), shape)
        s_v = jax.random.normal(jax.random.fold_in(key, 3), shape)
        with_material = lambda **c: dataclasses.replace(problem, material=dataclasses.replace(material, **c))
        cases = {
            "mu": (lambda e: (with_material(mu=material.mu + e * s_mu), state), 1e-4, s_mu, grads[0]),
            "lam": (lambda e: (with_material(lam=material.lam + e * s_lam), state), 1e-4, s_lam, grads[1]),
            "previous position": (lambda e: (problem, dataclasses.replace(state, position=state.position + e * s_x)),
                                  1e-7, s_x, grads[2]),
            "previous velocity": (lambda e: (problem, dataclasses.replace(state, velocity=state.velocity + e * s_v)),
                                  1e-5, s_v, grads[3]),
        }
        for name, (perturb, eps, direction, grad) in cases.items():
            fd = (loss_at(*perturb(eps)) - loss_at(*perturb(-eps))) / (2 * eps)
            relative = abs(float(jnp.vdot(grad, direction)) - fd) / abs(fd)
            print(f"newton_mk gradient: against finite differences, {name}: {relative:.1e}")
            self.assertLess(relative, 5.0e-6, name)

    def test_a_step_above_the_trust_ratio_is_refused_unless_asked_for(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver, differentiable_step

        # One Newton pass: the step ends far above 1e-6 of its start residual. The solver's own
        # policy is "raise"; differentiable_step decides for itself, on the residual.
        starved = NewtonMkSolver(dataclasses.replace(self.options, max_newton_passes=1))
        carry = dataclasses.replace(starved.init_carry(self.problem, self.state),
                                    previous_velocity=self.carry.previous_velocity)
        strict = differentiable_step(starved, self.problem, self.state, carry)
        with self.assertRaisesRegex(RuntimeError, "trusted at 1e-06 of the start residual"):
            strict(*self.theta)
        report = strict.last.carry.report  # the refused step is still there to inspect
        self.assertGreater(report.residual, 1.0e-6 * report.start_residual)
        lenient = differentiable_step(starved, self.problem, self.state, carry, require_converged=False)
        loss = lambda mu, lam, xp, vp: jnp.vdot(self.weights, lenient(mu, lam, xp, vp))
        grads = jax.grad(loss, argnums=(0, 1, 2, 3))(*self.theta)  # neither the step nor the adjoint raises
        self.assertFalse(lenient.last.carry.report.converged)
        self.assertTrue(bool(jnp.all(jnp.isfinite(lenient.last.state.position))))
        self.assertEqual([g.shape for g in grads], [jnp.shape(t) for t in self.theta])

    def test_grad_with_mesh_pairs_and_the_adaptive_guess_matches_finite_differences(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver, differentiable_step

        # Two blocks in mesh-mesh contact (the other gradient tests have collider contact only),
        # with the adaptive first iterate.
        problem = two_blocks()
        options = NewtonMkOptions(pair_capacity=2048, max_newton_passes=200, initial_guess="adaptive")
        solver = NewtonMkSolver(options)
        states, carries = advance(solver, problem, 4)
        state, carry = states[4], carries[4]
        material = problem.material
        weights = jax.random.normal(jax.random.PRNGKey(1), state.position.shape)
        step = differentiable_step(solver, problem, state, carry)
        loss = lambda mu, lam, xp, vp: jnp.vdot(weights, step(mu, lam, xp, vp))
        grads = jax.grad(loss, argnums=(0, 1, 2, 3))(material.mu, material.lam, state.position, state.velocity)
        report = step.last.carry.report
        self.assertGreater(report.pairs_found, 0)
        print(f"newton_mk gradient: mesh pairs {report.pairs_found}, residual {report.residual:.1e} of start "
              f"{report.start_residual:.1e}, adjoint {step.last_adjoint}")

        # The reference solves. On this scene a tight solve often leaves through the stall exit at
        # 1e-8 to 4e-7 of its start residual (and is reported converged); finite differences of such
        # solves scatter by 1e-4 and more (measured), while the gradient above does not move. So each
        # reference solve starts from the previous position (fewer stalls than the adaptive guess; the
        # minimiser is the same), is repeated until its residual is below 1e-9 of the start (run-to-run
        # rounding decides whether it stalls), and the steps are large enough to stand above what is left.
        tight = NewtonMkSolver(dataclasses.replace(options, stop_ratio=1.0e-10, round_off_ratio=0.0,
                                                   initial_guess="previous", on_not_converged="accept"))
        tight_carry = dataclasses.replace(tight.init_carry(problem, state), previous_velocity=carry.previous_velocity)
        worst_ratio = [0.0]

        def loss_at(problem_, state_):
            best = None
            for _ in range(5):
                result = tight.step(problem_, state_, tight_carry)
                found = result.carry.report
                ratio = found.residual / found.start_residual
                if best is None or ratio < best[0]:
                    best = (ratio, float(jnp.vdot(weights, result.state.position)))
                if ratio <= 1.0e-9:
                    break
            worst_ratio[0] = max(worst_ratio[0], best[0])
            return best[1]

        key = jax.random.PRNGKey(6)
        s_mu = jax.random.normal(key, jnp.shape(material.mu)) * material.mu
        s_v = jax.random.normal(jax.random.fold_in(key, 3), state.position.shape)
        with_material = lambda **c: dataclasses.replace(problem, material=dataclasses.replace(material, **c))
        cases = {
            "mu": (lambda e: (with_material(mu=material.mu + e * s_mu), state), 1e-2, s_mu, grads[0]),
            "previous velocity": (lambda e: (problem, dataclasses.replace(state, velocity=state.velocity + e * s_v)),
                                  1e-4, s_v, grads[3]),
        }
        for name, (perturb, eps, direction, grad) in cases.items():
            fd = (loss_at(*perturb(eps)) - loss_at(*perturb(-eps))) / (2 * eps)
            relative = abs(float(jnp.vdot(grad, direction)) - fd) / abs(fd)
            print(f"newton_mk gradient: mesh pairs, against finite differences, {name}: {relative:.1e} "
                  f"(reference solves at {worst_ratio[0]:.1e} of their start residual or below)")
            # Measured over six runs on two machines: 4e-8 to 2e-6 for mu, 4e-9 to 2e-7 for the velocity.
            self.assertLess(relative, 5.0e-5, name)

    def test_a_loose_stop_ratio_is_refused(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver, differentiable_step

        loose = NewtonMkSolver(dataclasses.replace(self.options, stop_ratio=1.0e-3))
        with self.assertRaisesRegex(ValueError, "trusted"):
            differentiable_step(loose, self.problem, self.state)


class TangentTests(unittest.TestCase):
    """The forward derivative of a step (``tangent``), and the explicit boundary targets it is driven with."""

    def setUp(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver

        self.problem = landing_block()
        self.options = NewtonMkOptions(pair_capacity=2048, max_newton_passes=200)
        self.solver = NewtonMkSolver(self.options)
        states, carries = advance(self.solver, self.problem, 4)  # in contact by now
        self.state, self.carry = states[4], carries[4]
        material = self.problem.material
        key = jax.random.PRNGKey(11)
        shape = self.state.position.shape
        self.directions = {
            "d_mu": jax.random.normal(key, jnp.shape(material.mu)) * material.mu,
            "d_lam": jax.random.normal(jax.random.fold_in(key, 1), jnp.shape(material.lam)) * material.lam,
            "d_previous_position": 1.0e-3 * jax.random.normal(jax.random.fold_in(key, 2), shape),
            "d_previous_velocity": 1.0e-1 * jax.random.normal(jax.random.fold_in(key, 3), shape),
        }

    def test_the_tangent_is_the_transpose_of_the_adjoint(self):
        """``<w, dx(d theta)> == <dL/d theta (w), d theta>`` for a random ``w`` and each input direction.

        Both sides apply the same operator, one from the left and one from the right, so they agree
        to the two linear solves' tolerance. No finite difference is involved.
        """
        from diff_vbd.solver.newton_mk import gradient, tangent

        result = self.solver.step(self.problem, self.state, self.carry)
        x = result.state.position
        weights = jax.random.normal(jax.random.PRNGKey(0), x.shape)
        material = self.problem.material
        theta = (material.mu, material.lam, self.state.position, self.state.velocity)
        detected = gradient.detect_at(self.solver, self.problem, result.carry, x)
        (g_mu, g_lam), (g_xp, g_vp), info = gradient.make_implicit_gradient(self.options, 1.0e-12)(
            detected, result.carry.space, x, *theta, weights)
        self.assertEqual(int(info[1]), 0)
        adjoint = {"d_mu": g_mu, "d_lam": g_lam, "d_previous_position": g_xp, "d_previous_velocity": g_vp}
        lin = tangent.linearize_step(self.solver, self.problem, self.state, result, forcing=1.0e-12)
        for name, direction in self.directions.items():
            pushed = lin.tangent(**{name: direction})
            self.assertFalse(pushed.bad_curvature)
            left = float(jnp.vdot(weights, pushed.position))
            right = float(jnp.vdot(adjoint[name], direction))
            relative = abs(left - right) / abs(right)
            print(f"newton_mk tangent: against the adjoint, {name}: {relative:.1e}")
            self.assertLess(relative, 1.0e-8, name)
        # Linear in the direction: all four at once is their sum.
        together = lin.tangent(**self.directions).position
        separate = sum(lin.tangent(**{name: direction}).position for name, direction in self.directions.items())
        self.assertLess(float(jnp.max(jnp.abs(together - separate))), 1.0e-9 * float(jnp.max(jnp.abs(together))))

    def test_the_tangent_matches_finite_differences_of_the_whole_state(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver, tangent

        tight = NewtonMkSolver(dataclasses.replace(self.options, stop_ratio=1.0e-10, round_off_ratio=0.0,
                                                   on_not_converged="accept"))
        problem, state, material = self.problem, self.state, self.problem.material
        carry = dataclasses.replace(tight.init_carry(problem, state), previous_velocity=self.carry.previous_velocity)
        result = tight.step(problem, state, carry)
        lin = tangent.linearize_step(tight, problem, state, result)

        def stepped(problem_, state_):
            return tight.step(problem_, state_, carry).state

        with_material = lambda **c: dataclasses.replace(problem, material=dataclasses.replace(material, **c))
        d = self.directions
        cases = {
            "d_mu": (lambda e: (with_material(mu=material.mu + e * d["d_mu"]), state), 1e-4),
            "d_lam": (lambda e: (with_material(lam=material.lam + e * d["d_lam"]), state), 1e-4),
            "d_previous_position": (
                lambda e: (problem, dataclasses.replace(state, position=state.position + e * d["d_previous_position"])),
                1e-4),
            "d_previous_velocity": (
                lambda e: (problem, dataclasses.replace(state, velocity=state.velocity + e * d["d_previous_velocity"])),
                1e-4),
        }
        for name, (perturb, eps) in cases.items():
            plus, minus = stepped(*perturb(eps)), stepped(*perturb(-eps))
            pushed = lin.tangent(**{name: d[name]})
            for part, analytic, numeric in (
                ("position", pushed.position, (plus.position - minus.position) / (2 * eps)),
                ("velocity", pushed.velocity, (plus.velocity - minus.velocity) / (2 * eps)),
            ):
                relative = float(jnp.max(jnp.abs(analytic - numeric)) / jnp.max(jnp.abs(numeric)))
                print(f"newton_mk tangent: against finite differences, {name}, {part}: {relative:.1e}")
                self.assertLess(relative, 5.0e-6, f"{name} {part}")
            # Free vertices carry no reaction, so its derivative there is the solve's residual.
            self.assertLess(float(jnp.max(jnp.abs(pushed.reaction))), 1.0e-6 * float(jnp.max(jnp.abs(pushed.position))) * 50.0)


class BoundaryDrivenTests(unittest.TestCase):
    """A clamped beam whose clamp is moved by the caller: explicit targets, and the tangent through them."""

    @staticmethod
    def make_problem(**kwargs):
        from _meshes import cantilever_problem

        return cantilever_problem(**kwargs)

    def setUp(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver

        self.problem = self.make_problem(external_acceleration=(0.0, 0.0, 0.0))
        self.solver = NewtonMkSolver(NewtonMkOptions(pair_capacity=64, stop_absolute=1.0e-11, max_newton_passes=200))
        self.state = initial_state(self.problem)
        self.carry = self.solver.init_carry(self.problem, self.state)
        self.locked = self.problem.boundary_conditions.dirichlet_component_mask
        rest = self.state.position
        # The clamp is pulled, sheared and tilted a little: every component of the boundary moves.
        shift = jnp.asarray([-0.03, 0.02, 0.01]) + 0.05 * jnp.stack([rest[:, 2], 0.0 * rest[:, 0], -rest[:, 1]], axis=1)
        self.target = jnp.where(self.locked, rest + shift, rest)

    def _reaction(self, problem, state, next_state):
        from diff_vbd.solver.reactions import reaction_forces
        from diff_vbd.solver.stepping import predict_inertial_target

        return reaction_forces(problem, next_state, previous_position=state.position,
                               inertial_target=predict_inertial_target(problem, state))

    def test_explicit_targets_place_the_boundary_and_match_the_carry_route(self):
        dt = float(self.problem.solver.dt)
        explicit = self.solver.step(self.problem, self.state, self.carry, prescribed_position=self.target)
        np.testing.assert_array_equal(
            np.asarray(explicit.state.position)[np.asarray(self.locked)], np.asarray(self.target)[np.asarray(self.locked)])
        # The default boundary velocity is the discrete one.
        np.testing.assert_allclose(
            np.asarray(explicit.state.velocity)[np.asarray(self.locked)],
            np.asarray((self.target - self.state.position) / dt)[np.asarray(self.locked)], rtol=0, atol=1e-13)
        self.assertGreater(float(jnp.max(jnp.abs(explicit.state.position - self.state.position)[5:])), 1.0e-3)
        # The same step through the carry's fixed targets, the route that existed before.
        velocity = (self.target - self.state.position) / dt
        carried = self.solver.step(
            self.problem, self.state, dataclasses.replace(self.carry, fixed_targets=(self.target, velocity)))
        np.testing.assert_allclose(
            np.asarray(explicit.state.position), np.asarray(carried.state.position), rtol=0, atol=1e-11)
        # An explicit velocity is taken as given.
        given = self.solver.step(self.problem, self.state, self.carry, prescribed_position=self.target,
                                 prescribed_velocity=jnp.zeros_like(self.target))
        self.assertEqual(float(jnp.max(jnp.abs(given.state.velocity[np.asarray(self.locked)]))), 0.0)
        with self.assertRaisesRegex(ValueError, "needs prescribed_position"):
            self.solver.step(self.problem, self.state, self.carry, prescribed_velocity=velocity)
        with self.assertRaisesRegex(ValueError, "must have shape"):
            self.solver.step(self.problem, self.state, self.carry, prescribed_position=self.target[:3])

    def test_a_boundary_driven_step_from_rest_is_resolved_but_not_trusted_by_the_adjoint_test(self):
        from diff_vbd.solver.newton_mk import gradient, tangent

        report = self.solver.step(self.problem, self.state, self.carry, prescribed_position=self.target).carry.report
        self.assertTrue(report.converged)
        # At rest with no load, the residual at the start position is round-off: nothing can be
        # "1e-6 of it". The residual at the first iterate, with the clamp moved, is the real scale.
        self.assertLess(report.start_residual, 1.0e-12)
        self.assertGreater(report.guess_residual, 1.0e-3)
        self.assertFalse(gradient.step_is_trusted(report))
        self.assertTrue(tangent.step_is_resolved(report))
        self.assertLess(report.residual, 1.0e-6 * report.guess_residual)

    def test_the_tangent_through_the_boundary_and_the_material_matches_finite_differences(self):
        """Position, velocity and the clamp's reaction, along a boundary direction and along mu and lam."""
        from diff_vbd.solver.newton_mk import tangent

        problem, state, material = self.problem, self.state, self.problem.material
        # Second step of a motion, so the previous velocity is not zero and inertia is in play.
        first = self.solver.step(problem, state, self.carry, prescribed_position=self.target)
        state, carry = first.state, first.carry
        target = jnp.where(self.locked, 2.0 * self.target - self.problem.mesh.rest_positions, state.position)
        result = self.solver.step(problem, state, carry, prescribed_position=target)
        lin = tangent.linearize_step(self.solver, problem, state, result)

        direction = jnp.where(self.locked, jax.random.normal(jax.random.PRNGKey(3), target.shape), 0.0)
        dt = problem.solver.dt
        with_material = lambda **c: dataclasses.replace(problem, material=dataclasses.replace(material, **c))
        cases = {
            # Moving the target also changes the discrete boundary velocity, by direction / dt.
            "boundary": (dict(d_prescribed_position=direction, d_prescribed_velocity=direction / dt),
                         lambda e: (problem, target + e * direction), 1e-5),
            "mu": (dict(d_mu=material.mu), lambda e: (with_material(mu=material.mu * (1 + e)), target), 1e-4),
            "lam": (dict(d_lam=material.lam), lambda e: (with_material(lam=material.lam * (1 + e)), target), 1e-4),
        }
        for name, (directions, perturb, eps) in cases.items():
            pushed = lin.tangent(**directions)
            outcomes = []
            for sign in (1.0, -1.0):
                problem_, target_ = perturb(sign * eps)
                next_state = self.solver.step(problem_, state, carry, prescribed_position=target_).state
                outcomes.append((next_state.position, next_state.velocity, self._reaction(problem_, state, next_state)))
            for part, analytic, plus, minus in zip(
                    ("position", "velocity", "reaction"), (pushed.position, pushed.velocity, pushed.reaction), *outcomes):
                numeric = (plus - minus) / (2 * eps)
                relative = float(jnp.max(jnp.abs(analytic - numeric)) / jnp.max(jnp.abs(numeric)))
                print(f"newton_mk tangent: boundary-driven, {name}, {part}: {relative:.1e}")
                self.assertLess(relative, 5.0e-6, f"{name} {part}")
            # The reaction's derivative lives on the clamp; free vertices stay in equilibrium.
            free_part = jnp.where(self.locked, 0.0, pushed.reaction)
            self.assertLess(float(jnp.max(jnp.abs(free_part))), 1.0e-7 * float(jnp.max(jnp.abs(pushed.reaction))))

    def test_the_tangent_through_the_rest_positions_matches_finite_differences(self):
        """Reference-geometry derivative: position, velocity and clamp reaction, under gravity.

        Moving the rest positions changes every tet's rest shape and, through the rest volumes,
        the lumped masses; with gravity on, both reach the reaction. The mass part is checked on
        its own as well: a direction that only rescales the mesh in a way the elastic energy
        cannot ignore is compared with and without the mass change.
        """
        from diff_vbd.setup.topology import build_lumped_masses
        from diff_vbd.solver.newton_mk import tangent

        problem = self.make_problem()  # gravity on
        state = initial_state(problem)
        carry = self.solver.init_carry(problem, state)
        rest = problem.mesh.rest_positions
        shift = jnp.asarray([-0.03, 0.02, 0.01]) + 0.05 * jnp.stack([rest[:, 2], 0.0 * rest[:, 0], -rest[:, 1]], axis=1)
        clamp = jnp.where(self.locked, rest + shift, rest)
        first = self.solver.step(problem, state, carry, prescribed_position=clamp)
        state, carry = first.state, first.carry  # a moving, loaded state: nothing here is at rest
        target = jnp.where(self.locked, 2.0 * clamp - rest, state.position)
        result = self.solver.step(problem, state, carry, prescribed_position=target)
        lin = tangent.linearize_step(self.solver, problem, state, result)

        def moved(scale, direction, with_mass=True):
            new_rest = rest + scale * direction
            mass = build_lumped_masses(new_rest, problem.mesh.tets) * problem.material.density
            topology = dataclasses.replace(problem.topology, mass=mass) if with_mass else problem.topology
            return dataclasses.replace(
                problem, mesh=dataclasses.replace(problem.mesh, rest_positions=new_rest), topology=topology)

        np.testing.assert_allclose(  # the problem's masses are the formula's, so the two agree at zero
            np.asarray(problem.topology.mass), np.asarray(build_lumped_masses(rest, problem.mesh.tets)), rtol=1e-12)
        direction = 0.3 * jax.random.normal(jax.random.PRNGKey(21), rest.shape)
        pushed = lin.tangent(d_rest_positions=direction)
        eps = 1.0e-5
        outcomes = []
        for sign in (1.0, -1.0):
            problem_ = moved(sign * eps, direction)
            next_state = self.solver.step(problem_, state, carry, prescribed_position=target).state
            outcomes.append((next_state.position, next_state.velocity, self._reaction(problem_, state, next_state)))
        for part, analytic, plus, minus in zip(
                ("position", "velocity", "reaction"), (pushed.position, pushed.velocity, pushed.reaction), *outcomes):
            numeric = (plus - minus) / (2 * eps)
            relative = float(jnp.max(jnp.abs(analytic - numeric)) / jnp.max(jnp.abs(numeric)))
            print(f"newton_mk tangent: rest positions, {part}: {relative:.1e}")
            self.assertLess(relative, 5.0e-6, part)
        # The mass change is part of it: leave it out of the finite difference and the reaction no
        # longer matches, by an amount of the size of the weight's own change.
        without = []
        for sign in (1.0, -1.0):
            problem_ = moved(sign * eps, direction, with_mass=False)
            next_state = self.solver.step(problem_, state, carry, prescribed_position=target).state
            without.append(self._reaction(problem_, state, next_state))
        elastic_only = (without[0] - without[1]) / (2 * eps)
        gap = float(jnp.max(jnp.abs(pushed.reaction - elastic_only)) / jnp.max(jnp.abs(pushed.reaction)))
        print(f"newton_mk tangent: rest positions, share of the reaction derivative that is mass: {gap:.1e}")
        self.assertGreater(gap, 1.0e-4)
        # Linear in the direction, and additive with the others.
        both = lin.tangent(d_rest_positions=direction, d_mu=problem.material.mu)
        apart = lin.tangent(d_rest_positions=direction).position + lin.tangent(d_mu=problem.material.mu).position
        self.assertLess(float(jnp.max(jnp.abs(both.position - apart))), 1.0e-8 * float(jnp.max(jnp.abs(apart))))

    def test_pull_is_the_gradient_of_a_scalar_of_the_state_and_its_tangents(self):
        """Reverse mode through a step and two forward tangents taken at it (a second derivative).

        The scalar is a random linear functional of the step's position, velocity and clamp reaction and of each
        tangent's position, velocity and clamp reaction. ``pull`` gives its gradient with respect
        to the previous state, the rest positions and each tangent's previous-state inputs. The
        tangents are linear in their own inputs, so that part is checked exactly; the rest against
        central differences of the whole computation (step, linearization, tangents).
        """
        from diff_vbd.setup.topology import build_lumped_masses
        from diff_vbd.solver.newton_mk import tangent

        problem = self.make_problem()  # gravity on
        material = problem.material
        rest = problem.mesh.rest_positions
        start = initial_state(problem)
        carry0 = self.solver.init_carry(problem, start)
        shift = jnp.asarray([-0.03, 0.02, 0.01]) + 0.05 * jnp.stack([rest[:, 2], 0.0 * rest[:, 0], -rest[:, 1]], axis=1)
        clamp = jnp.where(self.locked, rest + shift, rest)
        first = self.solver.step(problem, start, carry0, prescribed_position=clamp)
        state, carry = first.state, first.carry
        target = jnp.where(self.locked, 2.0 * clamp - rest, state.position)
        clamp_velocity = jnp.where(self.locked, (target - state.position) / problem.solver.dt, 0.0)  # held fixed below

        key = jax.random.PRNGKey(40)
        normal = lambda i, scale=1.0: scale * jax.random.normal(jax.random.fold_in(key, i), rest.shape)  # noqa: E731
        inputs = [dict(d_mu=material.mu, d_previous_position=normal(1, 0.02), d_previous_velocity=normal(2, 0.5)),
                  dict(d_lam=material.lam, d_previous_position=normal(3, 0.02), d_previous_velocity=normal(4, 0.5))]
        w_x, w_v, w_r = normal(5), normal(6, 0.01), normal(13, 0.1)
        w = [(normal(7), normal(8, 0.01), normal(9, 0.1)), (normal(10), normal(11, 0.01), normal(12, 0.1))]

        def run(problem_, state_, inputs_):
            result = self.solver.step(problem_, state_, carry, prescribed_position=target,
                                      prescribed_velocity=clamp_velocity)
            lin = tangent.linearize_step(self.solver, problem_, state_, result)
            pushed = [lin.tangent(**d) for d in inputs_]
            total = jnp.vdot(w_x, result.state.position) + jnp.vdot(w_v, result.state.velocity)
            total = total + jnp.vdot(jnp.where(self.locked, w_r, 0.0), self._reaction(problem_, state_, result.state))
            for (wz, wv, wr), t in zip(w, pushed):
                total = total + jnp.vdot(wz, t.position) + jnp.vdot(wv, t.velocity)
                total = total + jnp.vdot(jnp.where(self.locked, wr, 0.0), t.reaction)
            return float(total), lin, pushed

        value, lin, pushed = run(problem, state, inputs)
        pulled = lin.pull(
            [tangent.TangentDirection(position=t.position, **{k: v for k, v in d.items()}) for t, d in zip(pushed, inputs)],
            position_bar=w_x, velocity_bar=w_v, reaction_bar=w_r,
            direction_bars=[tangent.TangentCotangent(position=wz, velocity=wv, reaction=wr) for wz, wv, wr in w])
        self.assertFalse(pulled.bad_curvature)

        def with_rest(new_rest):
            mass = build_lumped_masses(new_rest, problem.mesh.tets) * material.density
            return dataclasses.replace(problem, mesh=dataclasses.replace(problem.mesh, rest_positions=new_rest),
                                       topology=dataclasses.replace(problem.topology, mass=mass))

        def vary_input(j, name, direction):
            def at(e):
                changed = [dict(d) for d in inputs]
                changed[j][name] = changed[j][name] + e * direction
                return run(problem, state, changed)[0]
            return at

        s_x, s_v, s_rest = normal(20, 0.01), normal(21, 0.3), normal(22, 0.3)
        cases = {
            "previous position": (lambda e: run(problem, dataclasses.replace(state, position=state.position + e * s_x), inputs)[0],
                                  1e-4, jnp.vdot(pulled.previous_position, s_x), 5.0e-6),
            "previous velocity": (lambda e: run(problem, dataclasses.replace(state, velocity=state.velocity + e * s_v), inputs)[0],
                                  1e-4, jnp.vdot(pulled.previous_velocity, s_v), 5.0e-6),
            "rest positions": (lambda e: run(with_rest(rest + e * s_rest), state, inputs)[0],
                               1e-5, jnp.vdot(pulled.rest_positions, s_rest), 5.0e-6),
        }
        for j in range(2):
            s_a, s_b = normal(30 + j), normal(32 + j)
            cases[f"tangent {j} previous position"] = (
                vary_input(j, "d_previous_position", s_a), 1e-2, jnp.vdot(pulled.directions[j][0], s_a), 1.0e-7)
            cases[f"tangent {j} previous velocity"] = (
                vary_input(j, "d_previous_velocity", s_b), 1e-2, jnp.vdot(pulled.directions[j][1], s_b), 1.0e-7)
        for name, (at, eps, analytic, tolerance) in cases.items():
            numeric = (at(eps) - at(-eps)) / (2 * eps)
            relative = abs(float(analytic) - numeric) / abs(numeric)
            print(f"newton_mk pull: {name}: {relative:.1e}  (value {numeric:.4e})")
            self.assertLess(relative, tolerance, name)
        self.assertEqual(len(pulled.directions), 2)
        # With no tangents it is the plain adjoint of the step: the same answer as differentiable_step's rule.
        plain = lin.pull(position_bar=w_x)
        from diff_vbd.solver.newton_mk import gradient
        detected = gradient.detect_at(self.solver, problem, carry, state.position)
        result = self.solver.step(problem, state, carry, prescribed_position=target, prescribed_velocity=clamp_velocity)
        _, (g_xp, g_vp), _ = gradient.make_implicit_gradient(self.solver.options, 1.0e-10)(
            detected, result.carry.space, result.state.position, material.mu, material.lam,
            state.position, state.velocity, w_x)
        for name, ours, theirs in (("position", plain.previous_position, g_xp), ("velocity", plain.previous_velocity, g_vp)):
            relative = float(jnp.max(jnp.abs(ours - theirs)) / jnp.max(jnp.abs(theirs)))
            print(f"newton_mk pull: plain adjoint against gradient.py, previous {name}: {relative:.1e}")
            self.assertLess(relative, 1.0e-7, name)

    def test_an_unresolved_step_is_refused_unless_asked_for(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver, tangent

        starved = NewtonMkSolver(NewtonMkOptions(pair_capacity=64, max_newton_passes=1, on_not_converged="accept"))
        carry = starved.init_carry(self.problem, self.state)
        result = starved.step(self.problem, self.state, carry, prescribed_position=self.target)
        with self.assertRaisesRegex(RuntimeError, "the tangent is trusted at 1e-06"):
            tangent.tangent_step(starved, self.problem, self.state, result, d_mu=self.problem.material.mu)
        lenient = tangent.tangent_step(starved, self.problem, self.state, result, require_converged=False,
                                       d_mu=self.problem.material.mu)
        self.assertTrue(bool(jnp.all(jnp.isfinite(lenient.position))))
        with self.assertRaisesRegex(ValueError, "a tangent has shape"):
            tangent.linearize_step(starved, self.problem, self.state, result, require_converged=False).tangent(
                d_previous_position=jnp.zeros((3, 3)))


    # ---- a stiffness and a density that vary from tet to tet ----------------------------------

    def _with_factors(self, problem, factors, *, mu=None, lam=None, mass=None):
        """``problem`` with every tet's Lame parameters and mass scaled by its factor (Poisson's
        ratio kept); ``mu``, ``lam`` (per tet) and ``mass`` (per vertex) override the result."""
        from diff_vbd.setup.topology import build_lumped_masses

        material = self.problem.material
        tets = problem.mesh.tets
        ones = jnp.ones(tets.shape[0], dtype=problem.mesh.rest_positions.dtype)
        mu_ = material.mu * ones * factors if mu is None else mu
        lam_ = material.lam * ones * factors if lam is None else lam
        mass_ = (build_lumped_masses(problem.mesh.rest_positions, tets, factors) * material.density
                 if mass is None else mass)
        return dataclasses.replace(problem, material=dataclasses.replace(material, mu=mu_, lam=lam_),
                                   topology=dataclasses.replace(problem.topology, mass=mass_))

    def test_unit_factors_are_the_plain_problem(self):
        """Per-tet Lame parameters and masses with every factor one: the same step."""
        problem = self.make_problem()
        ones = jnp.ones(problem.mesh.tets.shape[0])
        scaled = self._with_factors(problem, ones)
        self.assertLess(float(jnp.max(jnp.abs(scaled.topology.mass - problem.topology.mass))),
                        1.0e-14 * float(jnp.max(problem.topology.mass)))
        state = initial_state(problem)
        carry = self.solver.init_carry(problem, state)
        plain = self.solver.step(problem, state, carry, prescribed_position=self.target).state.position
        again = self.solver.step(problem, state, carry, prescribed_position=self.target).state.position
        carry_scaled = self.solver.init_carry(scaled, state)
        with_ones = self.solver.step(scaled, state, carry_scaled, prescribed_position=self.target).state.position
        repeat = float(jnp.max(jnp.abs(again - plain)))
        difference = float(jnp.max(jnp.abs(with_ones - plain)))
        print(f"newton_mk factors: unit factors against the plain step {difference:.1e} (the plain step repeats to {repeat:.1e})")
        self.assertLess(difference, 1.0e-8)

    def test_the_tangent_through_per_tet_factors_and_the_mass_matches_finite_differences(self):
        """Along a direction of the per-tet factors (stiffness and mass together) and of the masses alone."""
        from diff_vbd.setup.topology import build_lumped_masses
        from diff_vbd.solver.newton_mk import tangent

        base = self.make_problem()  # gravity on: the mass matters
        tets = base.mesh.tets
        key = jax.random.PRNGKey(50)
        factors = 0.6 + 0.8 * jax.random.uniform(key, (tets.shape[0],))
        problem = self._with_factors(base, factors)
        material = problem.material
        state = initial_state(problem)
        carry0 = self.solver.init_carry(problem, state)
        first = self.solver.step(problem, state, carry0, prescribed_position=self.target)
        state, carry = first.state, first.carry
        target = jnp.where(self.locked, 2.0 * self.target - base.mesh.rest_positions, state.position)
        result = self.solver.step(problem, state, carry, prescribed_position=target)
        lin = tangent.linearize_step(self.solver, problem, state, result)

        d_factors = jax.random.normal(jax.random.fold_in(key, 1), factors.shape)
        d_mass = problem.topology.mass * jax.random.normal(jax.random.fold_in(key, 2), problem.topology.mass.shape)
        unit_mass = lambda w: build_lumped_masses(base.mesh.rest_positions, tets, w) * self.problem.material.density  # noqa: E731
        cases = {
            "factors": (dict(d_mu=self.problem.material.mu * d_factors, d_lam=self.problem.material.lam * d_factors,
                             d_mass=unit_mass(d_factors)),
                        lambda e: self._with_factors(base, factors + e * d_factors), 1e-4),
            "mass": (dict(d_mass=d_mass),
                     lambda e: self._with_factors(base, factors, mass=problem.topology.mass + e * d_mass), 1e-4),
        }
        self.assertEqual(material.mu.shape, (tets.shape[0],))
        for name, (directions, perturb, eps) in cases.items():
            pushed = lin.tangent(**directions)
            outcomes = []
            for sign in (1.0, -1.0):
                problem_ = perturb(sign * eps)
                next_state = self.solver.step(problem_, state, carry, prescribed_position=target).state
                outcomes.append((next_state.position, next_state.velocity, self._reaction(problem_, state, next_state)))
            for part, analytic, plus, minus in zip(
                    ("position", "velocity", "reaction"), (pushed.position, pushed.velocity, pushed.reaction), *outcomes):
                numeric = (plus - minus) / (2 * eps)
                relative = float(jnp.max(jnp.abs(analytic - numeric)) / jnp.max(jnp.abs(numeric)))
                print(f"newton_mk factors: tangent, {name}, {part}: {relative:.1e}")
                self.assertLess(relative, 5.0e-6, f"{name} {part}")

    def test_pull_gives_the_gradient_with_respect_to_per_tet_material_and_mass(self):
        """``pull(material=True)``: the cotangents of mu, lam (per tet), the masses, and each
        tangent's own d_mu and d_lam, for a scalar of the state, its reaction and two tangents."""
        from diff_vbd.solver.newton_mk import tangent

        base = self.make_problem()  # gravity on
        tets = base.mesh.tets
        key = jax.random.PRNGKey(60)
        factors = 0.6 + 0.8 * jax.random.uniform(key, (tets.shape[0],))
        problem = self._with_factors(base, factors)
        material = problem.material
        rest = base.mesh.rest_positions
        start = initial_state(problem)
        carry0 = self.solver.init_carry(problem, start)
        first = self.solver.step(problem, start, carry0, prescribed_position=self.target)
        state, carry = first.state, first.carry
        target = jnp.where(self.locked, 2.0 * self.target - rest, state.position)
        clamp_velocity = jnp.where(self.locked, (target - state.position) / problem.solver.dt, 0.0)

        normal = lambda i, shape=rest.shape, scale=1.0: scale * jax.random.normal(jax.random.fold_in(key, i), shape)  # noqa: E731
        # The tangents with respect to the two global moduli: their directions are the per-tet values.
        inputs = [dict(d_mu=material.mu), dict(d_lam=material.lam)]
        w_x, w_v, w_r = normal(5), normal(6, scale=0.01), normal(13, scale=0.1)
        w = [(normal(7), normal(8, scale=0.01), normal(9, scale=0.1)),
             (normal(10), normal(11, scale=0.01), normal(12, scale=0.1))]

        def run(problem_, inputs_):
            result = self.solver.step(problem_, state, carry, prescribed_position=target,
                                      prescribed_velocity=clamp_velocity)
            lin = tangent.linearize_step(self.solver, problem_, state, result)
            pushed = [lin.tangent(**d) for d in inputs_]
            total = jnp.vdot(w_x, result.state.position) + jnp.vdot(w_v, result.state.velocity)
            total = total + jnp.vdot(jnp.where(self.locked, w_r, 0.0), self._reaction(problem_, state, result.state))
            for (wz, wv, wr), t in zip(w, pushed):
                total = total + jnp.vdot(wz, t.position) + jnp.vdot(wv, t.velocity)
                total = total + jnp.vdot(jnp.where(self.locked, wr, 0.0), t.reaction)
            return float(total), lin, pushed

        value, lin, pushed = run(problem, inputs)
        directions = [tangent.TangentDirection(position=t.position, **d) for t, d in zip(pushed, inputs)]
        bars = [tangent.TangentCotangent(position=wz, velocity=wv, reaction=wr) for wz, wv, wr in w]
        pulled = lin.pull(directions, position_bar=w_x, velocity_bar=w_v, reaction_bar=w_r, direction_bars=bars,
                          material=True)
        plain = lin.pull(directions, position_bar=w_x, velocity_bar=w_v, reaction_bar=w_r, direction_bars=bars)
        self.assertIsNone(plain.mu)
        for name in ("previous_position", "previous_velocity", "rest_positions"):
            a, b = getattr(pulled, name), getattr(plain, name)
            self.assertLess(float(jnp.max(jnp.abs(a - b))), 1.0e-9 * float(jnp.max(jnp.abs(b))), name)

        per_tet = (tets.shape[0],)
        s_mu, s_lam = material.mu * normal(20, per_tet, 0.3), material.lam * normal(21, per_tet, 0.3)
        s_mass = problem.topology.mass * normal(22, problem.topology.mass.shape, 0.3)
        change = lambda **c: self._with_factors(base, factors, **{"mu": material.mu, "lam": material.lam,  # noqa: E731
                                                                   "mass": problem.topology.mass, **c})

        def vary_input(j, name, direction):
            def at(e):
                changed = [dict(d) for d in inputs]
                changed[j][name] = changed[j].get(name, jnp.zeros(per_tet)) + e * direction
                return run(problem, changed)[0]
            return at

        cases = {
            "mu": (lambda e: run(change(mu=material.mu + e * s_mu), inputs)[0], 1e-4, jnp.vdot(pulled.mu, s_mu), 5.0e-6),
            "lam": (lambda e: run(change(lam=material.lam + e * s_lam), inputs)[0], 1e-4, jnp.vdot(pulled.lam, s_lam), 5.0e-6),
            "mass": (lambda e: run(change(mass=problem.topology.mass + e * s_mass), inputs)[0], 1e-4,
                     jnp.vdot(pulled.mass, s_mass), 5.0e-6),
        }
        for j in range(2):
            cases[f"tangent {j} d_mu"] = (vary_input(j, "d_mu", s_mu), 1e-2, jnp.vdot(pulled.direction_materials[j][0], s_mu), 1.0e-7)
            cases[f"tangent {j} d_lam"] = (vary_input(j, "d_lam", s_lam), 1e-2, jnp.vdot(pulled.direction_materials[j][1], s_lam), 1.0e-7)
        for name, (at, eps, analytic, tolerance) in cases.items():
            numeric = (at(eps) - at(-eps)) / (2 * eps)
            relative = abs(float(analytic) - numeric) / abs(numeric)
            print(f"newton_mk factors: pull, {name}: {relative:.1e}  (value {numeric:.4e})")
            self.assertLess(relative, tolerance, name)


def constitutive_laws():
    from diff_vbd.solver import constitutive

    return {
        "neo_hookean preset": constitutive.neo_hookean(),
        "mooney_rivlin": constitutive.mooney_rivlin(0.3, 0.1),
        "yeoh": constitutive.yeoh(1.0, -0.05, 0.01),
        "polynomial": constitutive.Polynomial(
            coefficients=jnp.asarray([[0.0, 0.2, 0.03], [0.5, 0.04, 0.0], [0.06, 0.0, 0.0]])),
        "arruda_boyce": constitutive.arruda_boyce(8.0),
        "gent": constitutive.gent(30.0),
        "ogden": constitutive.ogden([1.3, 0.012, -0.02], [1.3, 5.0, -2.0]),
        "st_venant_kirchhoff": constitutive.st_venant_kirchhoff(),
    }


class QuadraticBoundaryDrivenTests(BoundaryDrivenTests):
    """Every test of ``BoundaryDrivenTests`` again on quadratic (10-node) tets, with the same
    tolerances: explicit targets, the tangent through the boundary, the material and the rest
    positions, and the pull. The megakernel runs its own quadratic element (elastic.cu, tet10_*);
    the linearization takes the element blocks from JAX."""

    @staticmethod
    def make_problem(**kwargs):
        from _meshes import cantilever_problem

        return cantilever_problem(quadratic=True, **kwargs)


class ConstitutiveLawTests(unittest.TestCase):
    def test_kernel_energy_gradient_and_blocks_match_jax_for_every_law(self):
        from diff_vbd.solver.materials import tet_energy
        from diff_vbd.solver.newton_mk.kernels import elastic_blocks

        spacing = 0.25
        rest, tets = kuhn_grid(3, 3, 3, spacing=spacing)
        rng = np.random.default_rng(3)
        noise = rng.normal(size=rest.shape)
        centre = np.asarray(rest).mean(axis=0)
        stretch = lambda *factors: jnp.asarray(centre + (np.asarray(rest) - centre) * np.asarray(factors))  # noqa: E731
        positions = {
            "rest": rest,
            "near rest": rest + 1.0e-6 * spacing * noise,
            "moderate": rest + 0.08 * spacing * noise,
            "large, some tets inverted": rest + 0.6 * spacing * noise,
            "stretched past the Gent limit": stretch(7.0, 1.0, 1.0) + 0.05 * spacing * noise,
            "squeezed below the stretch floor": stretch(0.3, 1.0, 1.1) + 0.02 * spacing * noise,
            "two equal stretches": stretch(1.2, 1.2, 0.9),
            "mirrored": stretch(-1.0, 1.0, 1.0),
        }
        free = jnp.ones(rest.shape)
        worst = {}
        for name, law in constitutive_laws().items():
            problem = landing_block(material_law=law)
            material = problem.material

            def energies(x):
                return jax.vmap(lambda t: tet_energy(material, rest[t], x[t]))(tets)

            reference = jax.jit(lambda x: (
                energies(x), jax.grad(lambda y: jnp.sum(energies(y)))(x),
                jax.vmap(lambda t: jax.hessian(lambda y: tet_energy(material, rest[t], y))(x[t]))(tets)))
            kernel = jax.jit(lambda x: elastic_blocks(x, rest, tets, material.mu, material.lam, free, material.law))
            errors = [0.0, 0.0, 0.0]
            for case, x in positions.items():
                x = jnp.asarray(x)
                energy, gradient, hessian = reference(x)
                hessian = jnp.transpose(hessian, (0, 1, 3, 2, 4))  # (T, 4, 3, 4, 3) -> (T, 4, 4, 3, 3)
                k_gradient, k_blocks, k_energy = kernel(x)
                self.assertTrue(bool(jnp.all(jnp.isfinite(k_blocks))), f"{name}, {case}")
                scale = float(jnp.max(jnp.abs(hessian)))
                found = (
                    float(jnp.max(jnp.abs(k_energy - energy))) / (scale * spacing**2),
                    float(jnp.max(jnp.abs(k_gradient - gradient))) / (scale * spacing),
                    float(jnp.max(jnp.abs(k_blocks - hessian))) / scale,
                )
                errors = [max(a, b) for a, b in zip(errors, found)]
                # Ogden's blocks go through divided differences of the stress, whose switch to the
                # derivative at nearly equal eigenvalues is good to eps^(2/3) on both sides.
                limits = (1.0e-13, 1.0e-13, 1.0e-9 if name == "ogden" else 1.0e-13)
                for what, value, limit in zip(("energy", "gradient", "blocks"), found, limits):
                    self.assertLess(value, limit, f"{name}, {case}: {what}")
            worst[name] = errors
            print(f"newton_mk laws: {name}: kernel against JAX, energy {errors[0]:.1e}, gradient {errors[1]:.1e}, "
                  f"blocks {errors[2]:.1e} (of the largest block entry)")

    def test_a_contact_step_with_each_law_matches_the_jax_reference(self):
        forward = ForwardTests()
        for name, law in constitutive_laws().items():
            with self.subTest(law=name):
                print(f"newton_mk laws: {name}")
                forward._against_reference(landing_block(material_law=law), steps=5, tolerance=1.0e-6)

    def test_a_law_changes_the_answer(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver

        finals = []
        for law in (None, constitutive_laws()["ogden"]):
            problem = landing_block(material_law=law)
            states, _ = advance(NewtonMkSolver(TIGHT), problem, 6)
            finals.append(states[-1].position)
        self.assertGreater(float(jnp.max(jnp.abs(finals[0] - finals[1]))), 1.0e-6)

    def test_grad_through_a_step_with_a_law_matches_finite_differences(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver, differentiable_step

        for name in ("gent", "ogden"):
            problem = landing_block(material_law=constitutive_laws()[name])
            options = NewtonMkOptions(pair_capacity=2048, max_newton_passes=200)
            solver = NewtonMkSolver(options)
            states, carries = advance(solver, problem, 4)
            state, carry = states[4], carries[4]
            weights = jax.random.normal(jax.random.PRNGKey(0), state.position.shape)
            material = problem.material
            step = differentiable_step(solver, problem, state, carry)
            loss = lambda mu, lam, xp, vp: jnp.vdot(weights, step(mu, lam, xp, vp))  # noqa: E731
            grads = jax.grad(loss, argnums=(0, 1, 2, 3))(material.mu, material.lam, state.position, state.velocity)
            tight = NewtonMkSolver(dataclasses.replace(options, stop_ratio=1.0e-10, round_off_ratio=0.0,
                                                       on_not_converged="accept"))
            tight_carry = dataclasses.replace(tight.init_carry(problem, state),
                                              previous_velocity=carry.previous_velocity)

            def loss_at(problem_, state_):
                return float(jnp.vdot(weights, tight.step(problem_, state_, tight_carry).state.position))

            key = jax.random.PRNGKey(5)
            s_mu = jax.random.normal(key, jnp.shape(material.mu)) * material.mu
            s_x = jax.random.normal(jax.random.fold_in(key, 2), state.position.shape)
            with_mu = lambda e: dataclasses.replace(  # noqa: E731
                problem, material=dataclasses.replace(material, mu=material.mu + e * s_mu))
            cases = {
                "mu": (lambda e: (with_mu(e), state), 1e-4, s_mu, grads[0]),
                "previous position": (
                    lambda e: (problem, dataclasses.replace(state, position=state.position + e * s_x)),
                    1e-7, s_x, grads[2]),
            }
            for what, (perturb, eps, direction, grad) in cases.items():
                fd = (loss_at(*perturb(eps)) - loss_at(*perturb(-eps))) / (2 * eps)
                relative = abs(float(jnp.vdot(grad, direction)) - fd) / abs(fd)
                print(f"newton_mk laws: {name}: gradient against finite differences, {what}: {relative:.1e}")
                self.assertLess(relative, 5.0e-6, f"{name}, {what}")


class BehaviourTests(unittest.TestCase):
    def test_rollout_through_simulate(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver

        problem = two_blocks()
        solver = NewtonMkSolver(NewtonMkOptions(pair_capacity=2048))
        final, history = simulate(problem, initial_state(problem), 10, show_progress=False, solver=solver)
        self.assertEqual(history.position.shape[0], 10)
        self.assertTrue(solver.last_report.converged)
        self.assertGreater(float(jnp.min(final.position[:, 2])), 0.0)  # nothing went through the ground

    def test_a_stack_of_ten_converges_at_every_step(self):
        # Rebuilt every step, as the stack needs (README). Every step must converge, and a step that
        # left through the stall exit must be on the rounding floor, not at a large residual.
        from diff_vbd.solver.newton_mk import NewtonMkSolver

        problem = stack()
        solver = NewtonMkSolver(NewtonMkOptions(coarse_rebuild_interval=1))
        state = initial_state(problem)
        carry = solver.init_carry(problem, state)
        most_passes, most_pairs = 0, 0
        history = []
        for index in range(45):
            result = solver.step(problem, state, carry)
            state, carry = result.state, result.carry
            report = carry.report
            self.assertTrue(report.converged, f"step {index}: {report}")
            if report.stalled:
                self.assertLess(report.residual, 1.0e-4 * report.start_residual, f"step {index}: {report}")
            most_passes, most_pairs = max(most_passes, report.passes), max(most_pairs, report.pairs_found)
            history.append(report.passes)
        print(f"newton_mk stack of ten: most passes in a step {most_passes}, most pairs {most_pairs}, "
              f"passes per step {history}")
        self.assertGreater(most_pairs, 500)  # the cubes did meet
        self.assertGreater(most_passes, 8)  # and the contact phase was reached
        self.assertGreater(float(jnp.min(state.position[:, 2])), 0.0)

    def test_a_small_pair_buffer_grows_and_gives_the_same_step(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver
        from diff_vbd.solver.newton_mk.detector import PairOverflow

        problem = two_blocks()
        # Both to a tight stop ratio, so that the two answers can be compared below the default one.
        roomy = NewtonMkSolver(TIGHT)
        tight = NewtonMkSolver(dataclasses.replace(TIGHT, pair_capacity=16))  # the scene has 67 pairs
        states, _ = advance(roomy, problem, 2)
        grown_states, grown_carries = advance(tight, problem, 2)
        self.assertGreaterEqual(grown_carries[-1].detector.capacity, 128)
        self.assertGreater(grown_carries[-1].report.pairs_found, 16)
        difference = float(jnp.max(jnp.abs(grown_states[-1].position - states[-1].position)))
        print(f"newton_mk pair buffer: grown to {grown_carries[-1].detector.capacity}, difference {difference:.2e}")
        self.assertLess(difference, 1.0e-9)
        capped = NewtonMkSolver(NewtonMkOptions(pair_capacity=16, pair_capacity_max=32))
        state = initial_state(problem)
        with self.assertRaisesRegex(PairOverflow, "pair_capacity_max"):
            capped.step(problem, state, capped.init_carry(problem, state))

    def test_a_step_that_cannot_converge_raises_or_is_accepted(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver
        from diff_vbd.solver.newton_mk.solver import NewtonMkNotConverged

        problem = landing_block()
        state = initial_state(problem)
        starved = NewtonMkOptions(pair_capacity=2048, max_newton_passes=1, stop_ratio=1.0e-12, round_off_ratio=0.0)
        solver = NewtonMkSolver(starved)
        with self.assertRaisesRegex(NewtonMkNotConverged, "on_not_converged"):
            solver.step(problem, state, solver.init_carry(problem, state))
        lenient = NewtonMkSolver(dataclasses.replace(starved, on_not_converged="accept"))
        result = lenient.step(problem, state, lenient.init_carry(problem, state))
        self.assertFalse(lenient.last_report.converged)
        self.assertGreater(lenient.last_report.residual, lenient.last_report.threshold)
        self.assertTrue(bool(jnp.all(jnp.isfinite(result.state.position))))

    def test_float32_is_refused(self):
        from diff_vbd.solver.newton_mk import NewtonMkSolver

        problem = landing_block()
        state = initial_state(problem)
        single = dataclasses.replace(state, position=state.position.astype(jnp.float32))
        with self.assertRaisesRegex(ValueError, "float64"):
            NewtonMkSolver().init_carry(problem, single)


if __name__ == "__main__":
    unittest.main()
