"""Procedural tetrahedral scenes for training and evaluating NeDO.

The paper trains on garments draped over motion-capture bodies. This package has no
cloth, so the network is trained on volumetric bodies instead -- which the paper shows
its garment-trained network transferring *to*, and which is the only thing this package
simulates. The training procedure is otherwise the paper's.

A **template** fixes everything that is a shape or a string: the mesh, which vertices are
constrained and by what expression, the colliders, the contact buffers. An **instance**
is a template with everything that is merely a number re-drawn: material, density,
timestep, gravity, friction, contact stiffness, initial deformation and velocity. Numbers
are array leaves, so a thousand instances of one template share one compiled function.

What makes a scene worth including is that it puts the optimiser somewhere different:
soft modes dominating (a cantilever), stiff modes dominating (a stretched or twisted
bar), contact switching on and off (a drop), contact between two deforming bodies (a
stack), and a start far from equilibrium (a randomly deformed body).
"""

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.model import DirichletSpec, SimulationProblem, SimulationState
from diff_vbd.setup.boundary_conditions import assemble_boundary_conditions
from diff_vbd.setup.problem_builder import assemble_problem, initial_state
from diff_vbd.setup.selector_io import SelectorVertexMembership
from diff_vbd.solver.contact.barrier import cubic_stiffness

GRAVITY = 9.81


def kuhn_box(nx, ny, nz, spacing, origin=(0.0, 0.0, 0.0), jitter=0.0, rng=None):
    """A Kuhn-split tetrahedral box, optionally with its vertices jittered.

    The jitter (a fraction of the spacing) is what stops every training mesh from being
    the same perfectly regular lattice; 0.1 keeps every tetrahedron well clear of
    inverting. Returns ``(positions float64 (V, 3), tets int32 (T, 4))``.
    """
    grid = np.stack(
        np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1
    )
    positions = grid.reshape(-1, 3).astype(np.float64) * spacing
    if jitter > 0.0:
        positions = positions + rng.uniform(-jitter, jitter, positions.shape) * spacing
    positions = positions + np.asarray(origin, dtype=np.float64)

    def index(i, j, k):
        return (i * ny + j) * nz + k

    tets = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                c = [
                    index(i + a, j + b, k + d)
                    for a in (0, 1)
                    for b in (0, 1)
                    for d in (0, 1)
                ]
                v000, v001, v010, v011, v100, v101, v110, v111 = c
                tets += [
                    [v000, v100, v110, v111],
                    [v000, v101, v100, v111],
                    [v000, v110, v010, v111],
                    [v000, v010, v011, v111],
                    [v000, v001, v101, v111],
                    [v000, v011, v001, v111],
                ]
    return positions, np.asarray(tets, dtype=np.int32)


@dataclasses.dataclass(frozen=True)
class SceneTemplate:
    name: str
    problem: SimulationProblem
    #: Per-vertex lumped mass at unit density, to rescale when density is re-drawn.
    unit_mass: np.ndarray
    spacing: float
    #: Whether the body is held by Dirichlet vertices (so it must not be moved bodily).
    anchored: bool
    # Host-side copies of what drawing an instance reads, so that it reads nothing back
    # from the device.
    rest: np.ndarray
    free: np.ndarray
    d_hat: float


def _memberships(masks):
    return [
        SelectorVertexMembership(
            selector_name=name,
            vertex_mask=jnp.asarray(mask),
            vertex_indices=jnp.asarray(np.flatnonzero(mask), dtype=jnp.int32),
        )
        for name, mask in masks.items()
    ]


def _assemble(name, positions, tets, boundary, spacing, dtype, anchored, **options):
    positions = jnp.asarray(positions, dtype=dtype)
    defaults = dict(
        dt=1.0 / 300.0,
        mu=1.0e5,
        lam=1.0e5,
        density=1.0,
        num_iterations=10,
        contact_model="cubic",
        contact_d_hat=0.15 * spacing,
    )
    defaults.update(options)
    problem = assemble_problem(positions, jnp.asarray(tets), boundary, **defaults)
    return SceneTemplate(
        name=name,
        problem=problem,
        unit_mass=np.asarray(problem.topology.mass, dtype=np.float64),
        spacing=float(spacing),
        anchored=anchored,
        rest=np.asarray(problem.mesh.rest_positions, dtype=np.float64),
        free=~np.asarray(problem.boundary_conditions.dirichlet_mask),
        d_hat=float(problem.contact.params.d_hat),
    )


def _dims(rng, long_range, cross_range):
    return (
        int(rng.integers(*long_range)),
        int(rng.integers(*cross_range)),
        int(rng.integers(*cross_range)),
    )


def cantilever(rng, dtype, long_range=(8, 33), cross_range=(3, 9)):
    """A bar clamped at one end: the soft, slowly propagating modes."""
    nx, ny, nz = _dims(rng, long_range, cross_range)
    spacing = float(rng.uniform(0.02, 0.1))
    positions, tets = kuhn_box(nx, ny, nz, spacing, jitter=0.1, rng=rng)
    clamp = np.arange(positions.shape[0]) < ny * nz  # the i = 0 layer
    boundary = assemble_boundary_conditions(
        positions, _memberships({"clamp": clamp}), [DirichletSpec("clamp", "position")]
    )
    return _assemble("cantilever", positions, tets, boundary, spacing, dtype, True)


def pulled_bar(rng, dtype, long_range=(6, 25), cross_range=(3, 9)):
    """A bar clamped at one end and drawn out at the other: the stiff modes."""
    nx, ny, nz = _dims(rng, long_range, cross_range)
    spacing = float(rng.uniform(0.02, 0.1))
    positions, tets = kuhn_box(nx, ny, nz, spacing, jitter=0.1, rng=rng)
    layer = np.arange(positions.shape[0]) // (ny * nz)
    speed = float(rng.uniform(-0.5, 2.0)) * spacing * nx
    boundary = assemble_boundary_conditions(
        positions,
        _memberships({"clamp": layer == 0, "grip": layer == nx - 1}),
        [
            DirichletSpec("clamp", "position"),
            DirichletSpec("grip", "position", components=(f"{speed:.6g} * t", "0.0", "0.0")),
        ],
    )
    return _assemble("pulled_bar", positions, tets, boundary, spacing, dtype, True)


def twisted_bar(rng, dtype, long_range=(8, 33), cross_range=(3, 9)):
    """A bar with one end rotated about its axis: large rotations, as in the paper."""
    nx, ny, nz = _dims(rng, long_range, cross_range)
    spacing = float(rng.uniform(0.02, 0.1))
    positions, tets = kuhn_box(nx, ny, nz, spacing, jitter=0.1, rng=rng)
    layer = np.arange(positions.shape[0]) // (ny * nz)
    cy, cz = 0.5 * (ny - 1) * spacing, 0.5 * (nz - 1) * spacing
    rate = float(rng.uniform(2.0, 12.0)) * float(rng.choice([-1.0, 1.0]))
    y, z = f"(y - {cy:.6g})", f"(z - {cz:.6g})"
    angle = f"({rate:.6g} * t)"
    boundary = assemble_boundary_conditions(
        positions,
        _memberships({"clamp": layer == 0, "grip": layer == nx - 1}),
        [
            DirichletSpec("clamp", "position"),
            DirichletSpec(
                "grip",
                "position",
                components=(
                    "0.0",
                    f"{y} * (cos{angle} - 1.0) - {z} * sin{angle}",
                    f"{y} * sin{angle} + {z} * (cos{angle} - 1.0)",
                ),
            ),
        ],
    )
    return _assemble("twisted_bar", positions, tets, boundary, spacing, dtype, True)


def _free(positions, dtype):
    return jnp.ones((positions.shape[0],), dtype=dtype)


def drop_on_plane(rng, dtype, size_range=(3, 13)):
    """A free body over a ground plane: contact that switches on, and friction."""
    nx, ny, nz = (int(rng.integers(*size_range)) for _ in range(3))
    spacing = float(rng.uniform(0.02, 0.1))
    height = float(rng.uniform(0.3, 3.0)) * spacing
    positions, tets = kuhn_box(nx, ny, nz, spacing, (0.0, 0.0, height), 0.1, rng)
    return _assemble(
        "drop_on_plane",
        positions,
        tets,
        _free(positions, dtype),
        spacing,
        dtype,
        False,
        colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}],
    )


def drop_on_sphere(rng, dtype, size_range=(3, 13)):
    """A free body over a ball: curved contact, and a body that slides off."""
    nx, ny, nz = (int(rng.integers(*size_range)) for _ in range(3))
    spacing = float(rng.uniform(0.02, 0.1))
    radius = float(rng.uniform(1.0, 4.0)) * spacing * nx
    height = float(rng.uniform(0.3, 3.0)) * spacing
    offset = rng.uniform(-0.5, 0.5, 2) * spacing * nx
    positions, tets = kuhn_box(nx, ny, nz, spacing, (0.0, 0.0, height), 0.1, rng)
    center = (
        0.5 * (nx - 1) * spacing + offset[0],
        0.5 * (ny - 1) * spacing + offset[1],
        -radius,
    )
    return _assemble(
        "drop_on_sphere",
        positions,
        tets,
        _free(positions, dtype),
        spacing,
        dtype,
        False,
        colliders=[
            {"kind": "sphere", "center": center, "radius": radius, "outside": True},
            # A floor far below, so a body that slides off still has something to meet.
            {"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": -2.5 * radius},
        ],
    )


def stacked_bodies(rng, dtype, size_range=(3, 9), max_per_vertex=1):
    """Two free bodies, one over the other, over a plane: mesh-mesh contact."""
    spacing = float(rng.uniform(0.03, 0.1))
    lower_dims = [int(rng.integers(*size_range)) for _ in range(3)]
    upper_dims = [int(rng.integers(*size_range)) for _ in range(3)]
    lower, lower_tets = kuhn_box(*lower_dims, spacing, (0.0, 0.0, 0.5 * spacing), 0.1, rng)
    top = float(lower[:, 2].max())
    shift = rng.uniform(-0.4, 0.4, 2) * spacing
    upper, upper_tets = kuhn_box(
        *upper_dims,
        spacing,
        (shift[0], shift[1], top + float(rng.uniform(0.5, 2.0)) * spacing),
        0.1,
        rng,
    )
    positions = np.concatenate([lower, upper])
    tets = np.concatenate([lower_tets, upper_tets + lower.shape[0]])
    return _assemble(
        "stacked_bodies",
        positions,
        tets,
        _free(positions, dtype),
        spacing,
        dtype,
        False,
        colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}],
        self_collision=True,
        contact_capacity=32768,
        contact_max_per_vertex=max_per_vertex,
    )


SCENE_BUILDERS = (
    cantilever,
    pulled_bar,
    twisted_bar,
    drop_on_plane,
    drop_on_sphere,
    stacked_bodies,
)


def build_templates(
    rng, dtype, per_kind: int = 2, max_per_vertex: int = 1
) -> list[SceneTemplate]:
    """Build ``per_kind`` templates of every scene kind.

    ``max_per_vertex`` sizes the per-vertex contact incidence table of the mesh-mesh
    scenes. NeDO never reads that table, so training leaves it at 1; pass a real value
    (a few hundred) to build scenes VBD can also solve.
    """
    templates = []
    for builder in SCENE_BUILDERS:
        for _ in range(per_kind):
            if builder is stacked_bodies:
                templates.append(builder(rng, dtype, max_per_vertex=max_per_vertex))
            else:
                templates.append(builder(rng, dtype))
    return templates


def _log_uniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


class InstanceDraw(NamedTuple):
    """One instance's numbers, on the host. ``instantiate`` turns them into a problem."""

    mu: float
    lam: float
    density: float
    dt: float
    kappa: float
    friction: float
    eps_v: float
    gravity: np.ndarray  # (3,)
    position: np.ndarray  # (V, 3)
    velocity: np.ndarray  # (V, 3)


def draw_instance(template: SceneTemplate, rng) -> InstanceDraw:
    """Draw one instance of a template: its numbers, and where it starts.

    The ranges are wide on purpose and are drawn on log scales where a quantity spans
    decades. What the solver's difficulty depends on is the *ratio* of elastic to
    inertial stiffness, ``E dt^2 / (rho h^2)``; Young's modulus, density, timestep and
    mesh spacing together sweep it across about eight orders of magnitude, from
    inertia-dominated (where any method converges in an iteration) to nearly static.

    Nothing here touches the device.
    """
    young = _log_uniform(rng, 1.0e3, 1.0e7)
    poisson = float(rng.uniform(0.15, 0.45))
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    density = _log_uniform(rng, 1.0e2, 3.0e3)
    dt = float(rng.choice([1.0 / 60.0, 1.0 / 120.0, 1.0 / 300.0, 1.0 / 600.0]))

    gravity = np.array([0.0, 0.0, -GRAVITY]) * float(rng.uniform(0.3, 1.5))
    if template.anchored and rng.random() < 0.3:
        direction = rng.normal(size=3)
        gravity = np.linalg.norm(gravity) * direction / np.linalg.norm(direction)

    mean_mass = float(template.unit_mass.mean()) * density
    kappa = cubic_stiffness(mean_mass, dt, template.d_hat) * _log_uniform(rng, 0.1, 10.0)
    friction = 0.0 if rng.random() < 0.3 else float(rng.uniform(0.1, 1.5))
    eps_v = _log_uniform(rng, 1.0e-3, 1.0e-1) * template.spacing / dt

    rest, free = template.rest, template.free
    extent = float(np.linalg.norm(rest.max(axis=0) - rest.min(axis=0)))
    position = rest.copy()
    velocity = np.zeros_like(rest)
    # Speeds are drawn relative to the body and the timestep, so that a step moves the
    # body by a fraction of its own size whatever the units.
    speed = extent * float(rng.uniform(0.0, 3.0))

    if not template.anchored:
        velocity += rng.normal(size=3) * speed / np.sqrt(3.0)
        centroid = rest.mean(axis=0)
        spin = rng.normal(size=3) * float(rng.uniform(0.0, 6.0))
        velocity += np.cross(spin, rest - centroid)
    if rng.random() < 0.5:
        # A start away from equilibrium: a random affine distortion about the centroid,
        # plus vertex noise. Up to the paper's "recovery from random positions" in
        # spirit, though far short of it in size.
        centroid = rest[free].mean(axis=0)
        distortion = rng.normal(scale=float(rng.uniform(0.0, 0.25)), size=(3, 3))
        moved = (rest - centroid) @ distortion.T
        moved += rng.normal(scale=float(rng.uniform(0.0, 0.1)) * template.spacing, size=rest.shape)
        position[free] += moved[free]
    velocity[free] += rng.normal(scale=0.1 * speed + 1.0e-12, size=rest.shape)[free]
    velocity[~free] = 0.0

    return InstanceDraw(
        mu=mu,
        lam=lam,
        density=density,
        dt=dt,
        kappa=kappa,
        friction=friction,
        eps_v=eps_v,
        gravity=gravity,
        position=position,
        velocity=velocity,
    )


_SCALARS = ("mu", "lam", "density", "dt", "kappa", "friction", "eps_v")


@jax.jit
def _instantiate(problem: SimulationProblem, packed: jnp.ndarray):
    scalars = {name: packed[index] for index, name in enumerate(_SCALARS)}
    count = problem.mesh.rest_positions.shape[0]
    offset = len(_SCALARS)
    gravity = packed[offset : offset + 3]
    position = packed[offset + 3 : offset + 3 + 3 * count].reshape(count, 3)
    velocity = packed[offset + 3 + 3 * count :].reshape(count, 3)
    problem = dataclasses.replace(
        problem,
        # The template is assembled at unit density, so its mass is the unit mass.
        topology=dataclasses.replace(
            problem.topology, mass=problem.topology.mass * scalars["density"]
        ),
        material=dataclasses.replace(
            problem.material,
            mu=scalars["mu"],
            lam=scalars["lam"],
            density=scalars["density"],
        ),
        solver=dataclasses.replace(
            problem.solver,
            dt=scalars["dt"],
            external_acceleration=jnp.broadcast_to(gravity, (count, 3)),
        ),
        contact=dataclasses.replace(
            problem.contact,
            params=dataclasses.replace(
                problem.contact.params,
                kappa=scalars["kappa"],
                friction_mu=scalars["friction"],
                eps_v=scalars["eps_v"],
            ),
        ),
    )
    state = SimulationState(
        position=position, velocity=velocity, time=jnp.zeros((), packed.dtype)
    )
    return problem, state


def instantiate(
    template: SceneTemplate, draw: InstanceDraw
) -> tuple[SimulationProblem, SimulationState]:
    """Build the problem and starting state of a draw.

    Everything the draw changes is sent to the device as one array and unpacked there:
    a dozen separate small uploads cost far more than the problem they describe.
    """
    dtype = template.problem.mesh.rest_positions.dtype
    packed = np.concatenate(
        [
            np.asarray([getattr(draw, name) for name in _SCALARS], dtype=np.float64),
            draw.gravity,
            draw.position.ravel(),
            draw.velocity.ravel(),
        ]
    )
    return _instantiate(template.problem, jnp.asarray(packed, dtype=dtype))


def randomize(
    template: SceneTemplate, rng
) -> tuple[SimulationProblem, SimulationState]:
    """Draw one instance of a template and build it: ``draw_instance`` + ``instantiate``."""
    return instantiate(template, draw_instance(template, rng))
