"""Divide-and-Truncate tests.

The claim under test is geometric and absolute: a truncated displacement never carries a
tracked pair through each other, whatever displacement was asked for. So the core tests
are adversarial -- they ask for motion straight through the obstacle, at random, and check
the outcome against oracles that do not share code with the truncation (sampled pair
distances along the path, and which side of a triangle a vertex is on).
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from _meshes import block_on_plane_problem, kuhn_grid
from diff_vbd import assemble_problem
from diff_vbd.solver.contact import dat
from diff_vbd.solver.contact.distances import pair_distance_sq

GAMMA = jnp.asarray(dat.DEFAULT_RELAXATION)
SEPARATION = jnp.asarray(1.0e-9)
TRUE = jnp.asarray(True)
VT = jnp.asarray(0, dtype=jnp.int32)
EE = jnp.asarray(1, dtype=jnp.int32)


def setUpModule():
    jax.config.update("jax_enable_x64", True)


def _ratios(points, moves, pair_type, gamma=GAMMA):
    return np.asarray(
        dat.pair_truncation_ratios(
            jnp.asarray(points), jnp.asarray(moves), pair_type, TRUE, gamma, SEPARATION
        )
    )


_path_distances = jax.jit(
    lambda points, moves, pair_type, ts: jax.vmap(
        lambda t: pair_distance_sq(points + t * moves, pair_type)
    )(ts)
)


def _path_min_distance(points, moves, pair_type, resolution):
    """Smallest pair distance along the straight path, to within ``resolution``.

    Each side is rigid-free but every point moves in a straight line, so the pair
    distance is Lipschitz in the path parameter with constant at most the two fastest
    points' speeds combined. Sampling finely enough for that constant turns a sampled
    minimum into a certified one: the true minimum is no more than ``resolution`` below
    it. That makes this an oracle that owes nothing to the truncation's own planes.
    """
    speeds = np.linalg.norm(moves, axis=1)
    lipschitz = 2.0 * float(speeds.max())
    samples = int(np.ceil(lipschitz / (2.0 * resolution))) + 2
    # Round up to a power of two: the sample count is an array shape, and a fresh shape
    # per case would recompile the kernel a few hundred times.
    samples = 1 << int(np.ceil(np.log2(samples)))
    ts = jnp.linspace(0.0, 1.0, samples)
    squared = _path_distances(jnp.asarray(points), jnp.asarray(moves), pair_type, ts)
    return float(np.sqrt(np.maximum(np.asarray(squared), 0.0)).min())


# Both sides of a pair stop at least (1 - gamma) of their own room short of the plane,
# and the two rooms add up to the gap -- so the pair can never come closer than this
# fraction of where it started, at any point along the truncated path.
_KEPT = 1.0 - float(dat.DEFAULT_RELAXATION)


TRIANGLE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _vertex_triangle(height=0.1, xy=(0.25, 0.25)):
    return np.vstack([[xy[0], xy[1], height], TRIANGLE])


class PairTruncationTests(unittest.TestCase):
    def test_motion_away_from_the_other_side_is_not_truncated(self):
        moves = np.zeros((4, 3))
        moves[0] = [0.3, -0.2, 5.0]  # vertex leaves
        moves[1:] = [0.1, 0.1, -2.0]  # triangle leaves the other way
        np.testing.assert_array_equal(_ratios(_vertex_triangle(), moves, VT), 1.0)

    def test_tangential_motion_is_not_truncated(self):
        moves = np.zeros((4, 3))
        moves[0] = [0.2, 0.1, 0.0]
        np.testing.assert_array_equal(_ratios(_vertex_triangle(), moves, VT), 1.0)

    def test_a_short_approach_inside_the_relaxed_room_is_not_truncated(self):
        """Eq. 16: the step is kept whenever the plane is at least 1/gamma steps away."""
        moves = np.zeros((4, 3))
        moves[0] = [0.0, 0.0, -0.05]  # gap 0.1; vertex gets 95% of it
        np.testing.assert_array_equal(_ratios(_vertex_triangle(), moves, VT), 1.0)

    def test_vertex_driven_at_a_static_triangle_gets_most_of_the_gap(self):
        gap = 0.1
        moves = np.zeros((4, 3))
        moves[0] = [0.0, 0.0, -1.0]
        ratio = _ratios(_vertex_triangle(gap), moves, VT)[0]
        # The static side keeps its 5% floor; the vertex travels gamma of the rest.
        self.assertAlmostEqual(ratio, float(GAMMA) * 0.95 * gap, places=7)

    def test_the_gap_is_split_in_proportion_to_approach(self):
        gap = 0.1
        moves = np.zeros((4, 3))
        moves[0] = [0.0, 0.0, -3.0]
        moves[1:] = [0.0, 0.0, 1.0]
        ratios = _ratios(_vertex_triangle(gap), moves, VT)
        self.assertAlmostEqual(ratios[0] * 3.0, float(GAMMA) * 0.75 * gap, places=7)
        self.assertAlmostEqual(ratios[1] * 1.0, float(GAMMA) * 0.25 * gap, places=7)

    def test_invalid_pair_asks_for_nothing(self):
        moves = np.zeros((4, 3))
        moves[0] = [0.0, 0.0, -1.0]
        ratios = dat.pair_truncation_ratios(
            jnp.asarray(_vertex_triangle()),
            jnp.asarray(moves),
            VT,
            jnp.asarray(False),
            GAMMA,
            SEPARATION,
        )
        np.testing.assert_array_equal(np.asarray(ratios), 1.0)

    def test_padded_coincident_pair_is_finite(self):
        ratios = dat.pair_truncation_ratios(
            jnp.zeros((4, 3)), jnp.ones((4, 3)), VT, jnp.asarray(False), GAMMA, SEPARATION
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(ratios))))

    def test_random_vertex_triangle_motion_never_crosses(self):
        rng = np.random.default_rng(0)
        crossed_untruncated = 0
        for _ in range(150):
            triangle = rng.normal(size=(3, 3))
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            normal /= np.linalg.norm(normal)
            weights = rng.dirichlet(np.ones(3))
            height = rng.uniform(0.01, 0.3)
            vertex = weights @ triangle + height * normal
            points = np.vstack([vertex, triangle])
            moves = rng.normal(scale=rng.uniform(0.05, 2.0), size=(4, 3))
            # Bias half the cases into a head-on collision course.
            if rng.random() < 0.5:
                moves[0] -= 3.0 * height * normal

            ratios = _ratios(points, moves, VT)
            self.assertTrue(np.all((ratios >= 0.0) & (ratios <= 1.0)))
            truncated = ratios[:, None] * moves

            closest = _path_min_distance(points, truncated, VT, 0.01 * height)
            self.assertGreater(closest, (_KEPT - 0.02) * height)
            if _path_min_distance(points, moves, VT, 0.01 * height) < 0.02 * height:
                crossed_untruncated += 1
        # The test is vacuous unless the raw displacements really were dangerous.
        self.assertGreater(crossed_untruncated, 20)

    def test_random_edge_edge_motion_never_crosses(self):
        rng = np.random.default_rng(1)
        for _ in range(150):
            a0, a1 = rng.normal(size=(2, 3))
            direction_b = rng.normal(size=3)
            normal = np.cross(a1 - a0, direction_b)
            if np.linalg.norm(normal) < 0.2:
                continue
            normal /= np.linalg.norm(normal)
            gap = rng.uniform(0.01, 0.3)
            middle = 0.5 * (a0 + a1) - gap * normal
            b0, b1 = middle - 0.7 * direction_b, middle + 0.7 * direction_b
            points = np.vstack([a0, a1, b0, b1])
            moves = rng.normal(scale=rng.uniform(0.05, 2.0), size=(4, 3))
            if rng.random() < 0.5:
                moves[:2] -= 3.0 * gap * normal

            ratios = _ratios(points, moves, EE)
            truncated = ratios[:, None] * moves
            start = np.sqrt(float(pair_distance_sq(jnp.asarray(points), EE)))
            closest = _path_min_distance(points, truncated, EE, 0.01 * start)
            self.assertGreater(closest, (_KEPT - 0.02) * start)

    def test_repeated_truncation_approaches_but_never_reaches_the_plane(self):
        """Gamma < 1 makes the approach geometric: the gap shrinks, never to zero."""
        points = _vertex_triangle(0.1)
        for _ in range(60):
            moves = np.zeros((4, 3))
            moves[0] = [0.0, 0.0, -10.0]
            points = points + _ratios(points, moves, VT)[:, None] * moves
            self.assertGreater(points[0, 2], 0.0)
        self.assertLess(points[0, 2], 1.0e-3)


class ColliderTruncationTests(unittest.TestCase):
    def _colliders(self, specs):
        positions, tets = kuhn_grid(2, 2, 2, origin=(0.0, 0.0, 1.0))
        problem = assemble_problem(
            positions, tets, jnp.ones((positions.shape[0],)), colliders=specs
        )
        return problem.contact.colliders

    def _ratio(self, colliders, position, move):
        return float(
            dat.collider_truncation_ratio(
                colliders, jnp.asarray(position), jnp.asarray(move), GAMMA, SEPARATION
            )
        )

    def test_plane_gives_the_vertex_the_whole_gap(self):
        plane = self._colliders([{"kind": "plane", "normal": (0, 0, 1), "offset": 0.0}])
        ratio = self._ratio(plane, [0.3, 0.2, 0.1], [0.0, 0.0, -1.0])
        self.assertAlmostEqual(ratio, float(GAMMA) * 0.1, places=7)
        self.assertEqual(self._ratio(plane, [0.3, 0.2, 0.1], [5.0, 0.0, 0.0]), 1.0)
        self.assertEqual(self._ratio(plane, [0.3, 0.2, 0.1], [0.0, 0.0, 9.0]), 1.0)

    def test_sphere_obstacle_is_never_entered(self):
        sphere = self._colliders(
            [{"kind": "sphere", "center": (0, 0, 0), "radius": 1.0, "outside": True}]
        )
        rng = np.random.default_rng(2)
        for _ in range(100):
            direction = rng.normal(size=3)
            position = direction / np.linalg.norm(direction) * rng.uniform(1.01, 1.5)
            move = rng.normal(scale=2.0, size=3) - 2.0 * position
            end = position + self._ratio(sphere, position, move) * move
            self.assertGreater(np.linalg.norm(end), 1.0)

    def test_spherical_container_is_never_left(self):
        container = self._colliders(
            [{"kind": "sphere", "center": (0, 0, 0), "radius": 1.0, "outside": False}]
        )
        rng = np.random.default_rng(3)
        for _ in range(100):
            direction = rng.normal(size=3)
            position = direction / np.linalg.norm(direction) * rng.uniform(0.0, 0.99)
            move = rng.normal(scale=3.0, size=3)
            end = position + self._ratio(container, position, move) * move
            self.assertLess(np.linalg.norm(end), 1.0)

    def test_no_colliders_is_no_truncation(self):
        none = self._colliders(
            [{"kind": "plane", "normal": (0, 0, 1), "offset": 0.0, "enabled": False}]
        )
        self.assertEqual(self._ratio(none, [0.0, 0.0, 0.1], [0.0, 0.0, -9.0]), 1.0)


class WholeMeshTruncationTests(unittest.TestCase):
    def _truncate(self, problem, anchor, move, query_radius=0.05):
        contact = problem.contact
        return dat.truncate_displacement(
            contact.params,
            contact.colliders,
            contact.state,
            anchor,
            move,
            jnp.asarray(query_radius),
            GAMMA,
            SEPARATION,
        )

    def test_only_the_vertices_heading_into_the_plane_are_slowed(self):
        """The point of per-vertex truncation: the top of the block is untouched."""
        problem = block_on_plane_problem(contact_model="cubic")
        anchor = problem.mesh.rest_positions
        move = jnp.zeros_like(anchor).at[:, 2].set(-0.2)
        truncated, ratios = self._truncate(problem, anchor, move)
        height = np.asarray(anchor)[:, 2]
        ratios = np.asarray(ratios)
        self.assertTrue(np.all(ratios[height < 0.1] < 0.1))
        np.testing.assert_array_equal(ratios[height > 0.3], 1.0)
        self.assertTrue(np.all(np.asarray(anchor + truncated)[:, 2] > 0.0))

    def test_disabled_contact_truncates_nothing(self):
        problem = block_on_plane_problem(contact_model="cubic", contact_enabled=False)
        anchor = problem.mesh.rest_positions
        move = jnp.zeros_like(anchor).at[:, 2].set(-0.2)
        truncated, ratios = self._truncate(problem, anchor, move)
        np.testing.assert_array_equal(np.asarray(ratios), 1.0)
        np.testing.assert_array_equal(np.asarray(truncated), np.asarray(move))


if __name__ == "__main__":
    unittest.main()
