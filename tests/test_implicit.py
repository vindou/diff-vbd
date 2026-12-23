"""The experimental SDF (trilinear) discretisation and its projected Newton reference solver."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_vbd.model import MaterialParams
from diff_vbd.solver.implicit import sdf
from diff_vbd.solver.implicit.grid import build_trilinear, evaluate_trilinear
from diff_vbd.solver.implicit.model import deformation_gradients
from diff_vbd.solver.implicit.newton import NewtonOptions, Problem
from diff_vbd.solver.implicit.tets import build_tetrahedral, kuhn_box


def _material():
    young, poisson = 1.0e6, 0.3
    return MaterialParams(mu=jnp.asarray(young / (2 * (1 + poisson))),
                          lam=jnp.asarray(young * poisson / ((1 + poisson) * (1 - 2 * poisson))),
                          density=jnp.asarray(1.0e3))


def _bar(h):
    return build_trilinear(sdf.box((0.5, 1 / 16, 1 / 16), (0.5, 1 / 16, 1 / 16)), (0, 0, 0), (1, 1 / 8, 1 / 8), h)


def test_aligned_box_has_no_cut_cells_and_exact_volume():
    model = _bar(1 / 16)
    assert model.rest.shape[0] == 17 * 3 * 3
    assert model.num_points == 16 * 2 * 2 * 8
    assert model.volume() == pytest.approx(1 / 64, rel=1e-12)


def test_sphere_volume_converges_and_basis_is_partition_of_unity():
    errors = []
    for h in (0.25, 0.125):
        model = build_trilinear(sdf.sphere((0, 0, 0), 1.0), (-1.25, -1.25, -1.25), (1.25, 1.25, 1.25), h, depth=3,
                                alpha=0.0)
        errors.append(abs(model.volume() - 4 / 3 * np.pi))
        np.testing.assert_allclose(model.basis.sum(axis=1), 1.0, atol=1e-12)
        assert model.basis.min() >= 0.0
        np.testing.assert_allclose(model.grad_basis.sum(axis=1), 0.0, atol=1e-10)
    assert errors[1] < 0.5 * errors[0]
    assert errors[1] / (4 / 3 * np.pi) < 5e-3


def test_affine_patch_test():
    """An affine displacement gives F = I + A at every point, exactly, for both discretisations."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=(3, 3)) * 0.1
    model = build_trilinear(sdf.torus((0, 0, 0), 0.6, 0.25), (-1, -1, -0.4), (1, 1, 0.4), 0.1, depth=2)
    u = model.rest @ a.T
    f = np.asarray(deformation_gradients(model, jnp.asarray(u)))
    np.testing.assert_allclose(f, np.broadcast_to(np.eye(3) + a, f.shape), atol=1e-12)
    # the hull identity: chi(X) = sum B x_i
    chi = model.points + np.einsum("qk,qki->qi", model.basis, u[model.point_nodes])
    hull = np.einsum("qk,qki->qi", model.basis, (model.rest + u)[model.point_nodes])
    np.testing.assert_allclose(chi, hull, atol=1e-12)


def test_tetrahedral_patch_test_and_volume():
    rest, tets = kuhn_box(5, 3, 3, 0.25)
    model = build_tetrahedral(rest, tets)
    assert model.volume() == pytest.approx(1.0 * 0.5 * 0.5, rel=1e-12)
    a = np.random.default_rng(2).normal(size=(3, 3)) * 0.1
    f = np.asarray(deformation_gradients(model, jnp.asarray(rest @ a.T)))
    np.testing.assert_allclose(f, np.broadcast_to(np.eye(3) + a, f.shape), atol=1e-12)


@pytest.mark.parametrize("dt", [None, 1 / 60])
def test_projected_hessian_matches_autodiff_at_rest_and_gradient_matches_fd(dt):
    model = _bar(1 / 8)
    fixed = model.rest[:, 0] < 1e-9
    problem = Problem(model, _material(), (0, 0, -9.81), fixed=fixed, dt=dt)
    rng = np.random.default_rng(3)
    u = jnp.asarray(rng.normal(size=model.rest.shape) * 1e-3 * (~fixed)[:, None])
    ut = jnp.zeros_like(u)
    # at rest the constitutive Hessian is PSD (its rotational eigenvalues are zero), so the projected product equals
    # the true one there; under stress the rotational eigenvalues scale with the stress and projection clips them
    zero = jnp.zeros_like(u)
    c, _ = problem.hessian_data(zero)
    v = jnp.asarray(rng.normal(size=u.shape))
    exact = jax.jvp(lambda x: problem.gradient(x, ut), (zero,), (v * problem.free,))[1]
    scale = float(jnp.max(jnp.abs(exact)))
    np.testing.assert_allclose(np.asarray(problem.hvp(c, v)), np.asarray(exact), rtol=1e-7, atol=1e-9 * scale)
    g = problem.gradient(u, ut)
    eps = 1e-7
    for _ in range(4):
        d = jnp.asarray(rng.normal(size=u.shape)) * problem.free
        fd = (problem.energy(u + eps * d, ut) - problem.energy(u - eps * d, ut)) / (2 * eps)
        assert float(fd) == pytest.approx(float(jnp.sum(g * d)), rel=1e-5)


def test_block_diagonal_matches_hessian_columns():
    model = _bar(1 / 8)
    fixed = model.rest[:, 0] < 1e-9
    problem = Problem(model, _material(), (0, 0, -9.81), fixed=fixed)
    c, dinv = problem.hessian_data(jnp.zeros(model.rest.shape))
    node = int(np.flatnonzero(~fixed)[5])
    block = np.zeros((3, 3))
    for m in range(3):
        e = np.zeros(model.rest.shape)
        e[node, m] = 1.0
        block[:, m] = np.asarray(problem.hvp(c, jnp.asarray(e)))[node]
    np.testing.assert_allclose(np.linalg.inv(np.asarray(dinv[node])), block, rtol=1e-10, atol=1e-10 * np.abs(block).max())


def test_static_bar_converges_and_tip_matches_between_discretisations():
    """A coarse static cantilever: Newton converges on both discretisations and they agree on the tip sag to ~10%."""
    model = _bar(1 / 16)
    fixed = model.rest[:, 0] < 1e-9
    report = Problem(model, _material(), (0, 0, -9.81), fixed=fixed).solve(np.zeros(model.rest.shape),
                                                                            options=NewtonOptions(tol=1e-8))
    assert report.converged
    tip_sdf = evaluate_trilinear((0, 0, 0), 1 / 16, model.rest, report.u, np.array([[1.0, 1 / 16, 1 / 16]]))[0, 2]

    rest, tets = kuhn_box(33, 5, 5, 1 / 32)
    tmodel = build_tetrahedral(rest, tets)
    tfixed = rest[:, 0] < 1e-9
    treport = Problem(tmodel, _material(), (0, 0, -9.81), fixed=tfixed).solve(np.zeros(rest.shape),
                                                                              options=NewtonOptions(tol=1e-8))
    assert treport.converged
    tip_nodes = np.flatnonzero((np.abs(rest[:, 0] - 1) < 1e-9) & (np.abs(rest[:, 1] - 1 / 16) < 1e-9)
                               & (np.abs(rest[:, 2] - 1 / 16) < 1e-9))
    tip_tet = treport.u[tip_nodes[0], 2]
    assert tip_sdf < 0 and tip_tet < 0
    assert tip_sdf == pytest.approx(tip_tet, rel=0.15)


def test_sheet_gyroid_is_one_lipschitz_and_classification_is_conservative():
    phi = sdf.intersection(sdf.sheet_gyroid(1.0, 0.3), sdf.box((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    rng = np.random.default_rng(4)
    p = jnp.asarray(rng.uniform(-0.2, 1.2, (20000, 3)))
    grads = jax.vmap(jax.grad(lambda x: phi(x[None])[0]))(p)
    assert float(jnp.max(jnp.linalg.norm(grads, axis=1))) <= 1.0 + 1e-12
    # the Lipschitz constant sqrt(3) k is attained: at the origin grad g = k (1, 1, 1)
    gg = jax.vmap(jax.grad(lambda x: sdf.sheet_gyroid(1.0, 0.3)(x[None])[0]))(p)
    assert float(jnp.max(jnp.linalg.norm(gg, axis=1))) > 0.99
    g0 = jax.grad(lambda x: sdf.sheet_gyroid(1.0, 0.3)(x[None])[0])(jnp.asarray([1e-3, 1e-3, 1e-3]))
    assert float(jnp.linalg.norm(g0)) == pytest.approx(1.0, abs=1e-3)  # 1 at the origin itself, where |g| has a kink
    # every material sample lies in a kept cell, and the basis there is complete and nonnegative
    model = build_trilinear(phi, (0, 0, 0), (1, 1, 1), 1 / 8, depth=2)
    inside = np.asarray(p)[np.asarray(phi(p)) < 0]
    inside = inside[(inside >= 0).all(axis=1) & (inside < 1).all(axis=1)]
    kept = {tuple(np.floor(x / (1 / 8)).astype(int)) for x in model.points}
    assert all(tuple(np.floor(x / (1 / 8)).astype(int)) in kept for x in inside)
    assert 0.0 < sdf.gyroid_wall_thickness(1.0, 0.3, samples=50000) < 0.5


def _two_slabs():
    a = sdf.box((0.35, 0.25, 0.25), (0.05, 0.25, 0.25))  # x in [0.30, 0.40]
    b = sdf.box((0.47, 0.25, 0.25), (0.05, 0.25, 0.25))  # x in [0.42, 0.52]: gap 0.02 < h = 1/16
    return sdf.union(a, b)


def test_split_pieces_changes_nothing_without_disconnected_material():
    stats = {}
    plain = _bar(1 / 16)
    split = build_trilinear(sdf.box((0.5, 1 / 16, 1 / 16), (0.5, 1 / 16, 1 / 16)), (0, 0, 0), (1, 1 / 8, 1 / 8), 1 / 16,
                            split_pieces=True, stats=stats)
    assert stats["cells_split"] == 0 and split.num_nodes == plain.num_nodes
    u = jnp.asarray(np.random.default_rng(5).normal(size=plain.rest.shape) * 1e-3)
    fixed = plain.rest[:, 0] < 1e-9
    e_plain = Problem(plain, _material(), (0, 0, -9.81), fixed=fixed).elastic(u)
    # node order may differ: map by rest position
    index = {tuple(np.round(x, 9)): i for i, x in enumerate(plain.rest)}
    perm = np.array([index[tuple(np.round(x, 9))] for x in split.rest])
    e_split = Problem(split, _material(), (0, 0, -9.81), fixed=fixed[perm]).elastic(u[perm])
    assert float(e_split) == pytest.approx(float(e_plain), rel=1e-12)


def test_split_pieces_decouples_walls_closer_than_a_cell():
    stats = {}
    phi = _two_slabs()
    plain = build_trilinear(phi, (0, 0, 0), (1, 0.5, 0.5), 1 / 16, depth=2)
    split = build_trilinear(phi, (0, 0, 0), (1, 0.5, 0.5), 1 / 16, depth=2, split_pieces=True, stats=stats)
    assert stats["cells_split"] > 0 and split.num_nodes > plain.num_nodes
    material = split.weight > 1e-3 * split.weight.max()
    in_a = material & (split.points[:, 0] < 0.41)
    in_b = material & (split.points[:, 0] > 0.41)
    nodes_a, nodes_b = set(split.point_nodes[in_a].ravel()), set(split.point_nodes[in_b].ravel())
    assert not nodes_a & nodes_b
    material_p = plain.weight > 1e-3 * plain.weight.max()
    shared = set(plain.point_nodes[material_p & (plain.points[:, 0] < 0.41)].ravel()) & set(
        plain.point_nodes[material_p & (plain.points[:, 0] > 0.41)].ravel())
    assert shared  # without the split the walls share coefficients
    np.testing.assert_allclose(split.basis.sum(axis=1), 1.0, atol=1e-12)
    assert split.volume() == pytest.approx(plain.volume(), rel=1e-12) or split.volume() <= plain.volume()


def test_split_gyroid_keeps_patch_test_and_hull_identity():
    stats = {}
    phi = sdf.intersection(sdf.sheet_gyroid(1.0, 0.3), sdf.box((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    # at h = 1/4 (h/t = 4) some cells hold two pieces of sheet; finer grids hold one piece per cell
    model = build_trilinear(phi, (0, 0, 0), (1, 1, 1), 1 / 4, depth=1, split_pieces=True, stats=stats)
    assert stats["cells_split"] > 0
    a = np.random.default_rng(6).normal(size=(3, 3)) * 0.1
    u = model.rest @ a.T
    f = np.asarray(deformation_gradients(model, jnp.asarray(u)))
    np.testing.assert_allclose(f, np.broadcast_to(np.eye(3) + a, f.shape), atol=1e-12)
    chi = model.points + np.einsum("qk,qki->qi", model.basis, u[model.point_nodes])
    hull = np.einsum("qk,qki->qi", model.basis, (model.rest + u)[model.point_nodes])
    np.testing.assert_allclose(chi, hull, atol=1e-12)


# --- P2: surface samples and contact with analytic colliders -------------------------------------------------------

from diff_vbd.solver.implicit.contact import Colliders, SurfaceContact, audit, sample_positions  # noqa: E402
from diff_vbd.solver.implicit.surface import surface_samples  # noqa: E402


def _block(h=0.1, lift=0.0):
    """A cube of side 0.3 on the grid h, bottom face at z = lift (grid-aligned when lift is a multiple of h)."""
    phi = sdf.box((0.15, 0.15, 0.15 + lift), (0.15, 0.15, 0.15))
    return phi, build_trilinear(phi, (0, 0, lift), (0.3, 0.3, 0.3 + lift), h)


def test_surface_samples_of_box_and_sphere():
    phi, model = _block()
    samples = surface_samples(phi, model, (0, 0, 0), 0.1, 0.1 / 8)
    # planar faces are exact; the 12 edges lose an O(delta) chamfer strip
    assert samples.area() == pytest.approx(6 * 0.09, rel=0.03)
    assert samples.fallbacks == 0
    np.testing.assert_allclose(samples.basis.sum(axis=1), 1.0, atol=1e-12)
    assert samples.basis.min() >= 0.0
    x0 = np.asarray(sample_positions(dict(points=jnp.asarray(samples.points), basis=jnp.asarray(samples.basis),
                                          nodes=jnp.asarray(samples.nodes)), jnp.zeros(model.rest.shape)))
    np.testing.assert_allclose(x0, samples.points, atol=1e-15)
    # the sample sits where its basis says: sum B X_nodes = X (linear precision)
    np.testing.assert_allclose(np.einsum("sk,ski->si", samples.basis, model.rest[samples.nodes]), samples.points,
                               atol=1e-12)
    ball = sdf.sphere((0, 0, 0), 1.0)
    errors = []
    for delta in (0.1, 0.05):
        bmodel = build_trilinear(ball, (-1.25,) * 3, (1.25,) * 3, 0.25, depth=1)
        errors.append(abs(surface_samples(ball, bmodel, (-1.25,) * 3, 0.25, delta).area() - 4 * np.pi))
    assert errors[1] < 0.4 * errors[0] and errors[1] / (4 * np.pi) < 2e-3


def _contact_problem(dt, friction, lift=0.004, d_hat=0.01):
    phi, model = _block(0.1, lift)
    samples = surface_samples(phi, model, (0, 0, lift), 0.1, 0.1 / 4)
    contact = SurfaceContact(samples, Colliders.make([{"kind": "plane", "normal": (0, 0, 1), "offset": 0.0}]),
                             d_hat=d_hat, kappa_area=1e8, friction=friction, eps_v=1e-2, separation=1e-5)
    return model, contact, Problem(model, _material(), (0, 0, -9.81), fixed=np.zeros(model.num_nodes, bool), dt=dt,
                                   contact=contact)


def test_contact_gradient_matches_fd_and_hessian_product_matches_autodiff():
    # bottom face inside the band (gap 0.004 < d_hat 0.01): cubic and friction active
    model, contact, problem = _contact_problem(1 / 60, friction=0.5)
    rng = np.random.default_rng(5)
    u_prev = jnp.asarray(rng.normal(size=model.rest.shape) * 1e-4)
    u = u_prev + jnp.asarray(rng.normal(size=model.rest.shape) * 1e-3)
    ut = jnp.zeros_like(u)
    g = problem.gradient(u, ut, u_prev)
    for _ in range(4):
        d = jnp.asarray(rng.normal(size=u.shape))
        eps = 1e-7
        fd = (problem.energy(u + eps * d, ut, u_prev) - problem.energy(u - eps * d, ut, u_prev)) / (2 * eps)
        assert float(fd) == pytest.approx(float(jnp.sum(g * d)), rel=1e-5)
    # frictionless, at rest: the cubic's Hessian 6 kappa w (d_hat - d) n n^T is PSD and the elastic one is exact at
    # rest, so the projected product is the exact one
    model, contact, problem = _contact_problem(1 / 60, friction=0.0)
    zero = jnp.zeros(model.rest.shape)
    c, dinv = problem.hessian_data(zero)
    v = jnp.asarray(rng.normal(size=zero.shape))
    exact = jax.jvp(lambda x: problem.gradient(x, ut), (zero,), (v,))[1]
    scale = float(jnp.max(jnp.abs(exact)))
    np.testing.assert_allclose(np.asarray(problem.hvp(c, v)), np.asarray(exact), rtol=1e-7, atol=1e-9 * scale)
    node = int(np.argmin(model.rest[:, 2] + 1e-3 * model.rest[:, 0]))  # a bottom node, in contact
    block = np.zeros((3, 3))
    for m in range(3):
        e = np.zeros(model.rest.shape)
        e[node, m] = 1.0
        block[:, m] = np.asarray(problem.hvp(c, jnp.asarray(e)))[node]
    np.testing.assert_allclose(np.linalg.inv(np.asarray(dinv[node])), block, rtol=1e-9, atol=1e-9 * np.abs(block).max())


def test_feasible_step_stops_samples_short_of_the_plane():
    model, contact, problem = _contact_problem(1 / 60, friction=0.0, lift=0.02)
    down = jnp.zeros(model.rest.shape).at[:, 2].set(-1.0)  # a whole-body step of 1.0 straight down
    alpha = float(problem.max_step(jnp.zeros(model.rest.shape), down))
    assert alpha == pytest.approx(0.99 * (0.02 - 1e-5), rel=1e-9)
    tilted = down.at[:, 2].multiply(1.0 + model.rest[:, 0])  # the far side moves faster
    alpha = float(problem.max_step(jnp.zeros(model.rest.shape), tilted))
    x = np.asarray(sample_positions(problem._cdev, alpha * tilted))
    assert x[:, 2].min() >= 1e-5 - 1e-15


def test_dropped_block_lands_without_penetration():
    """A few implicit steps of a block falling 1 cm onto a plane: feasible iterates, zero penetration in the audit."""
    phi, model = _block(0.1, 0.01)
    samples = surface_samples(phi, model, (0, 0, 0.01), 0.1, 0.1 / 4)
    dense = surface_samples(phi, model, (0, 0, 0.01), 0.1, 0.1 / 32)
    contact = SurfaceContact(samples, Colliders.make([{"kind": "plane", "normal": (0, 0, 1)}]), d_hat=0.004,
                             kappa_area=1e9, friction=0.5, eps_v=1e-2, separation=1e-6)
    dt = 1 / 60
    problem = Problem(model, _material(), (0, 0, -9.81), fixed=np.zeros(model.num_nodes, bool), dt=dt,
                      contact=contact)
    u, v = np.zeros(model.rest.shape), np.zeros(model.rest.shape)
    for _ in range(12):
        report = problem.solve(u, u + dt * v, NewtonOptions(tol=1e-6, max_newton=200), warm_up=False, u_prev=u)
        assert report.converged
        v, u = (report.u - u) / dt, report.u
        result = audit(contact, dense, u)
        assert result["penetrating"] == 0
    assert u[:, 2].mean() < -0.005  # it fell into the band


def test_feasible_step_is_exact_for_a_container_and_does_not_lock_sliding():
    """Inside a spherical container, the step bound is the exact exit along the line; tangential motion is not cut."""
    phi, model = _block(0.1, 0.0)
    samples = surface_samples(phi, model, (0, 0, 0), 0.1, 0.1 / 4)
    center = np.array([0.15, 0.15, 0.0])
    # the container just encloses the block: the farthest sample sits at distance r_max from the centre
    r_max = np.linalg.norm(samples.points - center, axis=1).max()
    contact = SurfaceContact(samples, Colliders.make([{"kind": "sphere", "center": center, "radius": r_max + 0.01,
                                                       "outside": False}]), d_hat=0.02, kappa_area=1e8,
                             separation=1e-4)
    problem = Problem(model, _material(), (0, 0, -9.81), fixed=np.zeros(model.num_nodes, bool), dt=1 / 60,
                      contact=contact)
    zero = jnp.zeros(model.rest.shape)
    # a rigid rotation about the container's centre keeps every distance: no cut at all
    angle = 0.3
    rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    spin = jnp.asarray((model.rest - center) @ rot.T + center - model.rest)
    # the chord between two points at the same radius stays inside the ball: at most the gap fraction is taken off.
    # A Lipschitz bound (d - s) / |dx| would allow only about 0.01 / 0.06 of this step.
    assert float(problem.max_step(zero, spin)) >= 0.99
    # a translation: exact exit of the farthest-reaching sample, checked by bisection on the samples
    shift = jnp.zeros(model.rest.shape).at[:, 0].set(1.0)
    alpha = float(problem.max_step(zero, shift))

    def worst(a):
        x = samples.points + a * np.array([1.0, 0, 0])
        return (r_max + 0.01 - 1e-4) - np.linalg.norm(x - center, axis=1).max()

    lo_, hi_ = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo_ + hi_)
        lo_, hi_ = (mid, hi_) if worst(mid) > 0 else (lo_, mid)
    assert alpha == pytest.approx(0.99 * lo_, rel=1e-9)


def test_impact_beyond_the_penalty_converges_on_active_constraints():
    """A drop with a deliberately weak cubic: the band cannot stop the body, samples reach the separation, and the
    solver converges on them as active constraints (KKT residual), with zero penetration in the dense audit."""
    phi, model = _block(0.1, 0.01)
    samples = surface_samples(phi, model, (0, 0, 0.01), 0.1, 0.1 / 4)
    dense = surface_samples(phi, model, (0, 0, 0.01), 0.1, 0.1 / 32)
    contact = SurfaceContact(samples, Colliders.make([{"kind": "plane", "normal": (0, 0, 1)}]), d_hat=0.004,
                             kappa_area=1e5, friction=0.5, eps_v=1e-2, separation=1e-6)
    dt = 1 / 60
    problem = Problem(model, _material(), (0, 0, -9.81), fixed=np.zeros(model.num_nodes, bool), dt=dt,
                      contact=contact)
    u, v = np.zeros(model.rest.shape), np.zeros(model.rest.shape)
    most_active = 0
    for _ in range(10):
        report = problem.solve(u, u + dt * v, NewtonOptions(tol=1e-6, max_newton=100), warm_up=False, u_prev=u)
        assert report.converged and not report.stalled
        most_active = max(most_active, report.active)
        v, u = (report.u - u) / dt, report.u
        assert audit(contact, dense, u)["penetrating"] == 0
    assert most_active > 0


def test_guard_points_cover_the_material_and_certify_a_corner_in_a_bowl():
    from diff_vbd.solver.implicit.surface import guard_points

    phi, model = _block(0.1, 0.0)
    guards = guard_points(phi, model, (0, 0, 0), 0.1, depth=2)
    # the box's true corners are guards (the samples' chamfer misses them)
    for corner in [(0, 0, 0), (0.3, 0.3, 0.3), (0.3, 0, 0.3)]:
        assert np.min(np.linalg.norm(guards.points - np.array(corner), axis=1)) < 1e-12
    np.testing.assert_allclose(guards.basis.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("sk,ski->si", guards.basis, model.rest[guards.nodes]), guards.points,
                               atol=1e-12)
    # a block dropped corner-first into a tight bowl with a weak cubic: zero penetration with guards
    phi, model = _block(0.1, 0.02)
    centre = np.array([0.15, 0.15, 0.6])
    samples = surface_samples(phi, model, (0, 0, 0.02), 0.1, 0.1 / 4)
    dense = surface_samples(phi, model, (0, 0, 0.02), 0.1, 0.1 / 40)
    radius = np.max(np.linalg.norm(dense.points - centre, axis=1)) + 0.005
    colliders = Colliders.make([{"kind": "sphere", "center": centre, "radius": radius, "outside": False}])
    guards = guard_points(phi, model, (0, 0, 0.02), 0.1, depth=2)
    contact = SurfaceContact(samples, colliders, d_hat=0.003, kappa_area=1e5, guards=guards, friction=0.3,
                             eps_v=1e-2, separation=1e-6)
    dt = 1 / 60
    problem = Problem(model, _material(), (0.0, -6.0, -9.81), fixed=np.zeros(model.num_nodes, bool), dt=dt,
                      contact=contact)
    u, v = np.zeros(model.rest.shape), np.zeros(model.rest.shape)
    for _ in range(8):
        report = problem.solve(u, u + dt * v, NewtonOptions(tol=1e-6, max_newton=100), warm_up=False, u_prev=u)
        assert report.converged
        v, u = (report.u - u) / dt, report.u
        assert audit(contact, dense, u)["penetrating"] == 0


# --- P2 (b): per-piece coarse spaces for multigrid -----------------------------------------------------------------

from diff_vbd.solver.implicit.multigrid import coarse_space, match_coarse_model, nested_transfer  # noqa: E402


def test_coarse_space_is_a_partition_of_unity_reproduces_affine_fields_and_nests():
    phi = sdf.intersection(sdf.sheet_gyroid(1.0, 0.3), sdf.box((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    model = build_trilinear(phi, (0, 0, 0), (1, 1, 1), 1 / 16, depth=1, split_pieces=True)
    s2 = coarse_space(model, (0, 0, 0), 1 / 16, 2)
    s4 = coarse_space(model, (0, 0, 0), 1 / 16, 4)
    for s in (s2, s4):
        np.testing.assert_allclose(np.asarray(s.prolongation.sum(axis=1)).ravel(), 1.0, atol=1e-12)
        a = np.random.default_rng(7).normal(size=(3, 3))
        np.testing.assert_allclose(s.prolongation @ (s.rest @ a.T), model.rest @ a.T, atol=1e-11)
    t = nested_transfer(s2.prolongation, s4.prolongation)
    assert abs(s2.prolongation @ t - s4.prolongation).max() < 1e-10


def test_coarse_space_never_couples_pieces_and_matches_the_model_built_at_2h():
    phi = _two_slabs()  # gap 0.02 < h: the fine split keeps them apart, and so must every coarse cell
    fine = build_trilinear(phi, (0, 0, 0), (1, 0.5, 0.5), 1 / 32, depth=2, split_pieces=True)
    s = coarse_space(fine, (0, 0, 0), 1 / 32, 2)
    material = fine.weight > 1e-3 * fine.weight.max()
    pn = fine.point_nodes
    nodes_a = np.unique(pn[material & (fine.points[:, 0] < 0.41)])
    nodes_b = np.unique(pn[material & (fine.points[:, 0] > 0.41)])
    p = s.prolongation.tocsr()
    assert not set(p[nodes_a].indices) & set(p[nodes_b].indices)
    coarse = build_trilinear(phi, (0, 0, 0), (1, 0.5, 0.5), 1 / 16, depth=3, split_pieces=True)
    mapping, _ = match_coarse_model(fine, s, coarse, (0, 0, 0), 1 / 16)
    np.testing.assert_allclose(s.rest[mapping], coarse.rest, atol=1e-12)
