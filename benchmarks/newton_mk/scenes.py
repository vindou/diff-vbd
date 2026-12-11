"""The ten scenes of the megakernel solver's speed table, with the settings each was timed at.

The scenes the solver was developed and timed on, with fixed seeds, so that the table can be re-run
and compared with the figures recorded here (``Scene.recorded``: measured on an RTX 4090 before the solver moved
into the package, with the kernel loop, detection and coarse rebuild charged):

- ``stack3``, ``stack10``: free cubes stacked over a ground plane, mesh-mesh contact;
- ``pile20``: twenty smaller cubes in layers of four;
- ``bowl``: one cube inside a spherical container;
- ``drop1k``, ``drop8k``, ``drop64k``: one cube falling onto a plane, at three resolutions;
- ``bar5k``, ``bar37k``, ``bar280k``: a clamped bar sagging under gravity, at three resolutions.

The mesh generator and the instance builder are in ``generator.py``.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np

from benchmarks.newton_mk import generator
from diff_vbd.model import DirichletSpec
from diff_vbd.setup.boundary_conditions import assemble_boundary_conditions
from diff_vbd.setup.problem_builder import assemble_problem
from diff_vbd.setup.selector_io import SelectorVertexMembership
from diff_vbd.solver.contact.barrier import cubic_stiffness

#: Material, time step and contact numbers shared by every scene.
STANDARD = dict(young=1.0e6, poisson=0.3, density=1.0e3, dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.81),
                friction=0.5, kappa_factor=1.0, eps_v_factor=1.0e-2)


@dataclasses.dataclass(frozen=True)
class Scene:
    kind: str  #: "bodies", "block" or "bar"
    params: dict
    seed: int
    #: ``NewtonMkOptions`` the table used for this scene (everything else at its default).
    options: dict
    overrides: dict = dataclasses.field(default_factory=dict)
    #: Recorded: ms per step (median), Newton solves and CG iterations per step.
    recorded: tuple = ()


SCENES = {
    "stack3": Scene("bodies", dict(count=3), 3, dict(coarse_rebuild_interval=4), recorded=(7.6, 5.9, 110)),
    "stack10": Scene("bodies", dict(count=10), 10, dict(coarse_rebuild_interval=1), recorded=(22.9, 12.2, 314)),
    "pile20": Scene("bodies", dict(count=20, per_layer=4, n=4), 20, dict(coarse_rebuild_interval=2),
                    recorded=(14.9, 7.6, 143)),
    "bowl": Scene("block", dict(n=8, size=0.3, support="bowl"), 8, dict(coarse_rebuild_interval=4),
                  recorded=(2.6, 4.7, 97)),
    "drop1k": Scene("block", dict(n=10), 210, dict(coarse_cells=4), recorded=(3.0, 4.4, 58)),
    "drop8k": Scene("block", dict(n=20), 220, dict(coarse_cells=4), recorded=(7.6, 5.0, 118)),
    "drop64k": Scene("block", dict(n=40), 240, dict(coarse_cells=4), recorded=(33.3, 5.4, 288)),
    "bar5k": Scene("bar", dict(k=8), 8, dict(coarse_cells=16, initial_guess="adaptive"),
                   dict(gravity=(0.0, 0.0, -9.8)), recorded=(5.0, 4.0, 71)),
    "bar37k": Scene("bar", dict(k=16), 16, dict(coarse_cells=16, initial_guess="adaptive"),
                    dict(gravity=(0.0, 0.0, -9.8)), recorded=(14.5, 4.0, 136)),
    "bar280k": Scene("bar", dict(k=32), 32, dict(coarse_cells=16, initial_guess="adaptive"),
                     dict(gravity=(0.0, 0.0, -9.8)), recorded=(179.3, 4.0, 269)),
}


def _template(name, positions, tets, boundary, spacing, dtype, anchored, **options):
    defaults = dict(dt=1.0 / 300.0, mu=1.0e5, lam=1.0e5, density=1.0, num_iterations=10, contact_model="cubic",
                    contact_d_hat=0.15 * spacing)
    defaults.update(options)
    problem = assemble_problem(jnp.asarray(positions, dtype=dtype), jnp.asarray(tets), boundary, **defaults)
    return generator.SceneTemplate(
        name=name, problem=problem, unit_mass=np.asarray(problem.topology.mass, dtype=np.float64),
        spacing=float(spacing), anchored=anchored, rest=np.asarray(problem.mesh.rest_positions, dtype=np.float64),
        free=~np.asarray(problem.boundary_conditions.dirichlet_mask), d_hat=float(problem.contact.params.d_hat))


def _bar(p, dtype, rng):
    """A bar of unit length along x, clamped at x = 0: ``8k+1`` nodes along, ``k+1`` across."""
    k = int(p["k"])
    nx, ny, nz = 8 * k + 1, k + 1, k + 1
    spacing = 1.0 / (nx - 1)
    positions, tets = generator.kuhn_box(nx, ny, nz, spacing, jitter=0.1, rng=rng)
    mask = np.arange(positions.shape[0]) // (ny * nz) == 0
    membership = SelectorVertexMembership(selector_name="clamp", vertex_mask=jnp.asarray(mask),
                                          vertex_indices=jnp.asarray(np.flatnonzero(mask), dtype=jnp.int32))
    boundary = assemble_boundary_conditions(positions, [membership], [DirichletSpec("clamp", "position")])
    return _template("bar", positions, tets, boundary, spacing, dtype, True)


def _block(p, dtype, rng):
    """A free cube of side ``size`` with ``n`` nodes per side, over a plane or inside a bowl."""
    n, size = int(p["n"]), float(p.get("size", 0.5))
    spacing = size / (n - 1)
    positions, tets = generator.kuhn_box(n, n, n, spacing, (0.0, 0.0, 0.05), 0.1, rng)
    if p.get("support", "plane") == "bowl":
        radius = 3.0 * size
        positions = positions - np.array([0.5 * size, 0.5 * size, 0.0])
        colliders = [{"kind": "sphere", "center": (0.0, 0.0, radius), "radius": radius, "outside": False}]
    else:
        colliders = [{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}]
    free = jnp.ones((positions.shape[0],), dtype=dtype)
    return _template("block", positions, tets, free, spacing, dtype, False, colliders=colliders)


def _bodies(p, dtype, rng):
    """Several free cubes in mesh-mesh contact over a plane: a stack, or a pile in layers."""
    count, n = int(p["count"]), int(p.get("n", 5))
    size = 0.2
    spacing = size / (n - 1)
    per_layer = int(p.get("per_layer", 1))
    side = int(np.ceil(np.sqrt(per_layer)))
    all_positions, all_tets, offset = [], [], 0
    for index in range(count):
        layer, slot = divmod(index, per_layer)
        column, row = divmod(slot, side)
        shift = rng.uniform(-0.3, 0.3, 2) * spacing
        origin = (column * (size + spacing) + shift[0], row * (size + spacing) + shift[1],
                  0.5 * spacing + layer * (size + spacing))
        positions, tets = generator.kuhn_box(n, n, n, spacing, origin, 0.1, rng)
        all_positions.append(positions)
        all_tets.append(tets + offset)
        offset += positions.shape[0]
    positions, tets = np.concatenate(all_positions), np.concatenate(all_tets)
    free = jnp.ones((positions.shape[0],), dtype=dtype)
    return _template("bodies", positions, tets, free, spacing, dtype, False,
                     colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}], self_collision=True,
                     contact_capacity=32768 * max(1, count // 2), contact_max_per_vertex=256)


_BUILDERS = {"bar": _bar, "block": _block, "bodies": _bodies}


def build(name: str, dtype=jnp.float64):
    """``(problem, state, options dict)`` of a table scene."""
    scene = SCENES[name]
    template = _BUILDERS[scene.kind](scene.params, dtype, np.random.default_rng(scene.seed))
    values = dict(STANDARD)
    values.update(scene.overrides)
    young, poisson, density, dt = (float(values[key]) for key in ("young", "poisson", "density", "dt"))
    mean_mass = float(template.unit_mass.mean()) * density
    draw = generator.InstanceDraw(
        mu=young / (2.0 * (1.0 + poisson)),
        lam=young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)),
        density=density, dt=dt,
        kappa=cubic_stiffness(mean_mass, dt, template.d_hat) * float(values["kappa_factor"]),
        friction=float(values["friction"]),
        eps_v=float(values["eps_v_factor"]) * template.spacing / dt,
        gravity=np.asarray(values["gravity"], dtype=np.float64),
        position=template.rest.copy(), velocity=np.zeros_like(template.rest),
    )
    problem, state = generator.instantiate(template, draw)
    return problem, state, dict(scene.options)
