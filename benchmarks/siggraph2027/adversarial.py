"""Adversarial contact scenes (``final.md`` §3.4), as canonical scenes with ids ``adv_*``.

Small scenes made to break feasibility, not to look good: impacts that cross a whole body in one
step, degenerate first contacts (edge on edge, nearly parallel edges, a corner on a face, coincident
aligned faces), fast sliding across the triangulation, a thin plate, a crushed stack, convex and
concave analytic colliders at speed, and a slender bar driven to fold onto itself. They are run
through the audits of ``benchmarks.siggraph2027.audit``; nothing here is a timing scene.

Every body is a jittered Kuhn box of the speed table's generator with the table's standard material
and contact rule (d_hat = 0.15 spacing, kappa from ``cubic_stiffness``), so a failure here is not an
artefact of unusual parameters. The rest shape of a rotated body is the rotated box.
"""

import numpy as np

from benchmarks.siggraph2027.scene import CanonicalScene

SPACING = 0.05
DT = 1.0 / 60.0
YOUNG, POISSON, DENSITY = 1.0e6, 0.3, 1.0e3
FRICTION, EPS_V_FACTOR = 0.5, 1.0e-2
GRAVITY = (0.0, 0.0, -9.81)
PLANE = {"kind": "plane", "normal": [0.0, 0.0, 1.0], "offset": 0.0}


def rotation(axis, angle):
    """Rotation matrix about ``axis`` by ``angle`` radians (Rodrigues)."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def body(rng, nodes=(5, 5, 5), scale=(1.0, 1.0, 1.0), rotate=None, lowest=None, centre=(0.0, 0.0), velocity=(0.0, 0.0, 0.0),
         jitter=0.1, place=None):
    """One box: ``nodes`` per side at ``SPACING`` (then scaled per axis), rotated about its centre.

    Placed with its centre over ``centre`` (x, y) and its lowest vertex at height ``lowest``, or with
    its centre at ``place`` (x, y, z). Returns ``(positions, tets, velocities)``.
    """
    from benchmarks.newton_mk import generator

    positions, tets = generator.kuhn_box(*nodes, SPACING, (0.0, 0.0, 0.0), jitter, rng)
    positions = positions * np.asarray(scale, dtype=np.float64)
    middle = 0.5 * (positions.min(0) + positions.max(0))
    positions = positions - middle
    if rotate is not None:
        positions = positions @ np.asarray(rotate).T
    if place is not None:
        positions = positions + np.asarray(place, dtype=np.float64)
    else:
        positions = positions + np.array([centre[0], centre[1], lowest - positions[:, 2].min()])
    return positions, tets, np.tile(np.asarray(velocity, dtype=np.float64), (positions.shape[0], 1))


def scene(scene_id, bodies, colliders=(PLANE,), gravity=GRAVITY, steps=60, description="", seed=0, parameters=None):
    """A canonical scene of ``bodies`` (each ``(positions, tets, velocities)``) with the table's contact rule."""
    from diff_vbd.solver.contact.barrier import cubic_stiffness

    positions, tets, velocities, offset = [], [], [], 0
    for p, t, v in bodies:
        positions.append(p)
        tets.append(t + offset)
        velocities.append(v)
        offset += p.shape[0]
    positions, tets, velocities = np.concatenate(positions), np.concatenate(tets).astype(np.int32), np.concatenate(velocities)
    edges = positions[tets[:, 1:]] - positions[tets[:, :1]]
    volume = np.abs(np.linalg.det(edges)) / 6.0
    mass = np.zeros(positions.shape[0])
    np.add.at(mass, tets.reshape(-1), np.repeat(volume * DENSITY / 4.0, 4))
    d_hat = 0.15 * SPACING
    return CanonicalScene(
        scene_id=scene_id, rest_positions=positions.copy(), tets=tets,
        mu=np.asarray(YOUNG / (2.0 * (1.0 + POISSON))), lam=np.asarray(YOUNG * POISSON / ((1.0 + POISSON) * (1.0 - 2.0 * POISSON))),
        density=DENSITY, initial_position=positions.copy(), initial_velocity=velocities,
        dirichlet_mask=np.zeros(positions.shape[0], dtype=bool),
        colliders=tuple(dict(collider) for collider in colliders), self_collision=True,
        contact=dict(model="cubic", d_hat=d_hat, kappa=float(cubic_stiffness(float(mass.mean()), DT, d_hat)),
                     friction=FRICTION, eps_v=EPS_V_FACTOR * SPACING / DT),
        dt=DT, gravity=tuple(gravity), steps=steps,
        provenance=dict(source="benchmarks.siggraph2027.adversarial", description=description, seed=seed,
                        parameters=parameters or {}),
        hints={"newton_mk": dict(contact_capacity=32768, contact_max_per_vertex=256)},
    )


def _rest(rng):
    """A cube resting just above the plane."""
    return body(rng, lowest=0.5 * SPACING)


def impact(speed):
    """A cube thrown down at a resting cube. At 30 m/s it travels 0.5 m a step, 2.5 body sizes."""
    rng = np.random.default_rng(1)
    lower = _rest(rng)
    upper = body(rng, lowest=lower[0][:, 2].max() + SPACING, centre=(0.3 * SPACING, -0.2 * SPACING), velocity=(0.0, 0.0, -speed))
    return scene(f"adv_impact_v{speed:g}", [lower, upper], description=impact.__doc__, seed=1, parameters=dict(speed=speed))


def plane_impact(speed):
    """A cube thrown at the plane (analytic collider only in contact, pair tracking on)."""
    rng = np.random.default_rng(2)
    return scene(f"adv_plane_v{speed:g}", [body(rng, lowest=SPACING, velocity=(0.0, 0.0, -speed))],
                 description=plane_impact.__doc__, seed=2, parameters=dict(speed=speed))


def head_on(speed):
    """Two identical unjittered cubes, faces aligned vertex to vertex, thrown at each other: every
    face vertex heads for the same dividing plane and first contact is vertex-vertex and edge-edge at once."""
    rng = np.random.default_rng(3)
    left = body(rng, place=(-0.15, 0.0, 0.5), velocity=(speed, 0.0, 0.0), jitter=0.0)
    right = body(rng, place=(0.15, 0.0, 0.5), velocity=(-speed, 0.0, 0.0), jitter=0.0)
    return scene(f"adv_headon_v{speed:g}", [left, right], colliders=(), gravity=(0.0, 0.0, 0.0),
                 description=head_on.__doc__, seed=3, parameters=dict(speed=speed))


def edge_edge(twist, speed=5.0):
    """Two cubes standing on edges, the upper thrown down so its lowest edge meets the lower's highest
    edge: crossed at a right angle (twist = pi/2) or nearly parallel (twist = 1e-3 rad)."""
    rng = np.random.default_rng(4)
    tilt = rotation((0.0, 1.0, 0.0), np.pi / 4.0)
    lower = body(rng, rotate=tilt, lowest=0.5 * SPACING)
    upper = body(rng, rotate=rotation((0.0, 0.0, 1.0), twist) @ tilt, lowest=lower[0][:, 2].max() + SPACING,
                 velocity=(0.0, 0.0, -speed))
    name = "adv_edge_cross" if twist > 0.1 else "adv_edge_parallel"
    return scene(name, [lower, upper], description=edge_edge.__doc__, seed=4, parameters=dict(twist=twist, speed=speed))


def corner_on_face(speed=5.0):
    """A cube with a body diagonal vertical, thrown corner first at the top face of a resting cube, aimed
    half a cell off the face centre so the corner lands beside triangle boundaries."""
    rng = np.random.default_rng(5)
    lower = _rest(rng)
    diagonal = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    axis = np.cross(diagonal, [0.0, 0.0, -1.0])
    turn = rotation(axis, np.arccos(-diagonal[2]))
    upper = body(rng, rotate=turn, lowest=lower[0][:, 2].max() + SPACING, centre=(0.02 * SPACING, 0.5 * SPACING),
                 velocity=(0.0, 0.0, -speed))
    return scene("adv_corner_face", [lower, upper], description=corner_on_face.__doc__, seed=5, parameters=dict(speed=speed))


def graze(speed=10.0):
    """A cube sliding at 10 m/s (3.3 cells a step) half a d_hat above the top of a resting cube, coming on
    from the side: sliding across triangulation boundaries, grazing contact, an edge passing over an edge."""
    rng = np.random.default_rng(6)
    lower = _rest(rng)
    d_hat = 0.15 * SPACING
    upper = body(rng, lowest=lower[0][:, 2].max() + 0.5 * d_hat, centre=(-0.15, 0.0), velocity=(speed, 0.0, 0.0))
    return scene("adv_graze", [lower, upper], description=graze.__doc__, seed=6, parameters=dict(speed=speed))


def thin_plate(speed=10.0):
    """A plate one cell thick, 0.01 m (1.3 d_hat), thrown flat at 10 m/s onto the upward corner of a cube
    standing on its corner: a thin feature that one step's travel crosses many times over."""
    rng = np.random.default_rng(7)
    diagonal = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    turn = rotation(np.cross(diagonal, [0.0, 0.0, 1.0]), np.arccos(diagonal[2]))
    lower = body(rng, rotate=turn, lowest=0.5 * SPACING)
    plate = body(rng, nodes=(9, 9, 2), scale=(1.0, 1.0, 0.2), lowest=lower[0][:, 2].max() + SPACING, velocity=(0.0, 0.0, -speed))
    return scene("adv_thin_plate", [lower, plate], description=thin_plate.__doc__, seed=7, parameters=dict(speed=speed))


def crush(factor):
    """Three stacked cubes under ``factor`` times gravity: extreme compression and a growing contact area."""
    rng = np.random.default_rng(8)
    bodies, height = [], 0.5 * SPACING
    for _ in range(3):
        bodies.append(body(rng, lowest=height, centre=tuple(rng.uniform(-0.3, 0.3, 2) * SPACING)))
        height = bodies[-1][0][:, 2].max() + SPACING
    return scene(f"adv_crush_g{factor:g}", bodies, gravity=(0.0, 0.0, -9.81 * factor), description=crush.__doc__, seed=8,
                 parameters=dict(factor=factor))


def sphere(speed, concave):
    """A cube thrown at an analytic sphere: from outside onto a convex ball of radius 0.3, or inside a
    concave bowl of radius 0.6 on a slanting path into its wall."""
    rng = np.random.default_rng(9)
    if concave:
        collider = {"kind": "sphere", "center": [0.0, 0.0, 0.6], "radius": 0.6, "outside": False}
        cube = body(rng, place=(0.0, 0.0, 0.5), velocity=(speed / np.sqrt(2.0), 0.0, -speed / np.sqrt(2.0)))
        name = f"adv_bowl_v{speed:g}"
    else:
        collider = {"kind": "sphere", "center": [0.0, 0.0, 0.0], "radius": 0.3, "outside": True}
        cube = body(rng, lowest=0.3 + SPACING, centre=(0.4 * SPACING, 0.0), velocity=(0.0, 0.0, -speed))
        name = f"adv_ball_v{speed:g}"
    return scene(name, [cube], colliders=(collider,), description=sphere.__doc__, seed=9, parameters=dict(speed=speed, concave=concave))


def fold(speed=15.0):
    """A slender bar (0.8 x 0.1 x 0.1) in free space whose ends are thrown at each other at 15 m/s each,
    with a small sideways bow: it buckles and folds onto itself (self-contact through large bending)."""
    rng = np.random.default_rng(10)
    positions, tets, velocities = body(rng, nodes=(17, 3, 3), place=(0.0, 0.0, 0.5))
    x = positions[:, 0]
    velocities[:, 0] = -speed * x / 0.4
    velocities[:, 2] = 2.0 * np.cos(0.5 * np.pi * x / 0.4)
    return scene("adv_fold", [(positions, tets, velocities)], colliders=(), gravity=(0.0, 0.0, 0.0),
                 description=fold.__doc__, seed=10, parameters=dict(speed=speed))


BUILDERS = {
    "adv_impact_v10": lambda: impact(10.0), "adv_impact_v30": lambda: impact(30.0), "adv_impact_v100": lambda: impact(100.0),
    "adv_plane_v100": lambda: plane_impact(100.0),
    "adv_headon_v20": lambda: head_on(20.0),
    "adv_edge_cross": lambda: edge_edge(np.pi / 2.0), "adv_edge_parallel": lambda: edge_edge(1.0e-3),
    "adv_corner_face": corner_on_face, "adv_graze": graze, "adv_thin_plate": thin_plate,
    "adv_crush_g10": lambda: crush(10.0), "adv_crush_g100": lambda: crush(100.0),
    "adv_ball_v30": lambda: sphere(30.0, False), "adv_bowl_v30": lambda: sphere(30.0, True),
    "adv_fold": fold,
}
