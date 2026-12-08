"""The fixed benchmark: four tiers of scenes, each rebuilt deterministically from a spec.

    T1  in distribution   the twelve held-out scenes ``nedo.evaluate`` uses
    T2  scale ladder      the same bodies at growing resolution, fixed physical size
    T3  out of distribution   one factor changed at a time from a base scene
    T4  contact-rich      stacks, a container, a pile

A scene is a ``SceneSpec`` (plain data, JSON-able) and ``build`` turns it into a problem
and a starting state. Nothing is stored but the spec: the mesh is regenerated from its
seed, and ``fingerprint`` lets stored results check they still belong to the same mesh.

Not covered, because the package cannot express it: per-element stiffness (the material
is one ``mu``/``lam`` for the whole mesh), so there is no stiffness-contrast scene.
"""

import dataclasses
import functools
import hashlib

import jax.numpy as jnp
import numpy as np

from diff_vbd.model import DirichletSpec
from diff_vbd.setup.boundary_conditions import assemble_boundary_conditions
from diff_vbd.setup.problem_builder import assemble_problem
from diff_vbd.setup.selector_io import SelectorVertexMembership
from diff_vbd.solver.contact.barrier import cubic_stiffness
from diff_vbd.solver.nedo import scenes as nedo_scenes

GRAVITY = 9.81
TRAIN_SEED, TRAIN_PER_KIND = 4242, 3  # tier TR: never evaluated on
EVALUATE_SEED = 90210  # the seed ``nedo.evaluate`` draws its held-out scenes with

#: The instance every T2-T4 scene starts from; a spec's ``overrides`` change one entry.
STANDARD = dict(
    young=1.0e6,
    poisson=0.3,
    density=1.0e3,
    dt=1.0 / 60.0,
    gravity=(0.0, 0.0, -GRAVITY),
    friction=0.5,
    kappa_factor=1.0,
    eps_v_factor=1.0e-2,
)


@dataclasses.dataclass(frozen=True)
class SceneSpec:
    id: str
    tier: str
    kind: str
    params: tuple = ()  # sorted (key, value) pairs: builder arguments
    overrides: tuple = ()  # sorted (key, value) pairs: changes to STANDARD
    seed: int = 0
    steps: int = 20
    optional: bool = False  # too large to run by default; see ``cli scenes --build``

    def as_dict(self) -> dict:
        record = dataclasses.asdict(self)
        record["params"] = dict(self.params)
        record["overrides"] = dict(self.overrides)
        return record


@dataclasses.dataclass
class BenchScene:
    spec: SceneSpec
    template: nedo_scenes.SceneTemplate
    problem: object
    state: object

    @property
    def num_vertices(self) -> int:
        return int(self.problem.mesh.rest_positions.shape[0])

    @property
    def fingerprint(self) -> str:
        digest = hashlib.sha1()
        digest.update(np.asarray(self.problem.mesh.rest_positions, dtype=np.float64).tobytes())
        digest.update(np.asarray(self.problem.mesh.tets, dtype=np.int64).tobytes())
        digest.update(np.asarray(self.state.position, dtype=np.float64).tobytes())
        return digest.hexdigest()[:16]


def _spec(id, tier, kind, params=None, overrides=None, **rest) -> SceneSpec:
    def freeze(mapping):
        return tuple(sorted((mapping or {}).items()))

    return SceneSpec(id=id, tier=tier, kind=kind, params=freeze(params), overrides=freeze(overrides), **rest)


# ---- meshes and templates --------------------------------------------------------------


def _memberships(masks):
    return [
        SelectorVertexMembership(
            selector_name=name,
            vertex_mask=jnp.asarray(mask),
            vertex_indices=jnp.asarray(np.flatnonzero(mask), dtype=jnp.int32),
        )
        for name, mask in masks.items()
    ]


def _template(name, positions, tets, boundary, spacing, dtype, anchored, **options):
    """The suite's own copy of ``nedo.scenes._assemble`` (which is private there)."""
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
    problem = assemble_problem(
        jnp.asarray(positions, dtype=dtype), jnp.asarray(tets), boundary, **defaults
    )
    return nedo_scenes.SceneTemplate(
        name=name,
        problem=problem,
        unit_mass=np.asarray(problem.topology.mass, dtype=np.float64),
        spacing=float(spacing),
        anchored=anchored,
        rest=np.asarray(problem.mesh.rest_positions, dtype=np.float64),
        free=~np.asarray(problem.boundary_conditions.dirichlet_mask),
        d_hat=float(problem.contact.params.d_hat),
    )


def _rotation(seed: int) -> np.ndarray:
    """A random proper rotation, from the QR factorisation of a Gaussian matrix."""
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _bar(spec, dtype, rng):
    """A bar along x, clamped at x = 0; optionally pulled or twisted at the far end.

    ``k`` sets the resolution: ``8k+1`` nodes along a bar of unit length and ``k+1``
    across a square section an eighth as wide, so refining keeps the physical body.
    ``grading`` is the ratio of the largest to the smallest element along x.
    """
    p = dict(spec.params)
    k = int(p["k"])
    length = float(p.get("length", 1.0))
    nx, ny, nz = 8 * k + 1, k + 1, k + 1
    spacing = length / (nx - 1)
    grading = float(p.get("grading", 1.0))
    jitter = float(p.get("jitter", 0.1)) if grading == 1.0 else 0.0
    positions, tets = nedo_scenes.kuhn_box(nx, ny, nz, spacing, jitter=jitter, rng=rng)
    layer = np.arange(positions.shape[0]) // (ny * nz)
    if grading != 1.0:
        ratio = grading ** (1.0 / max(nx - 2, 1))
        nodes = np.concatenate([[0.0], np.cumsum(ratio ** np.arange(nx - 1))])
        positions[:, 0] = length * nodes[layer] / nodes[-1]

    masks = {"clamp": layer == 0}
    specs = [DirichletSpec("clamp", "position")]
    end = p.get("end", "free")
    if end == "twist":
        cy, cz = 0.5 * (ny - 1) * spacing, 0.5 * (nz - 1) * spacing
        rate = float(p.get("rate", 4.0))
        y, z, angle = f"(y - {cy:.6g})", f"(z - {cz:.6g})", f"({rate:.6g} * t)"
        masks["grip"] = layer == nx - 1
        specs.append(
            DirichletSpec(
                "grip",
                "position",
                components=(
                    "0.0",
                    f"{y} * (cos{angle} - 1.0) - {z} * sin{angle}",
                    f"{y} * sin{angle} + {z} * (cos{angle} - 1.0)",
                ),
            )
        )
    elif end == "pull":
        speed = float(p.get("speed", 0.5)) * length
        masks["grip"] = layer == nx - 1
        specs.append(DirichletSpec("grip", "position", components=(f"{speed:.6g} * t", "0.0", "0.0")))
    elif end != "free":
        raise ValueError(f"unknown bar end {end!r}")

    rotation = p.get("rotation")
    if rotation is not None:
        if end != "free":
            raise ValueError("a rotated bar must have a free end: the grip expressions are axis-aligned")
        positions = positions @ _rotation(int(rotation)).T
    boundary = assemble_boundary_conditions(positions, _memberships(masks), specs)
    return _template(spec.kind, positions, tets, boundary, spacing, dtype, True)


def _block(spec, dtype, rng):
    """A free cube of side ``size`` with ``n`` nodes per side, over a plane or nothing."""
    p = dict(spec.params)
    n = int(p["n"])
    size = float(p.get("size", 0.5))
    spacing = size / (n - 1)
    height = float(p.get("height", 0.05))
    positions, tets = nedo_scenes.kuhn_box(n, n, n, spacing, (0.0, 0.0, height), 0.1, rng)
    support = p.get("support", "plane")
    if support == "plane":
        colliders = [{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}]
    elif support == "bowl":
        # A spherical container resting on the origin; the block starts near its floor.
        radius = float(p.get("radius", 3.0 * size))
        positions = positions - np.array([0.5 * size, 0.5 * size, 0.0])
        colliders = [{"kind": "sphere", "center": (0.0, 0.0, radius), "radius": radius, "outside": False}]
    elif support == "none":
        # Free fall. The package refuses a problem with nothing to stand on, so there is
        # a floor -- far enough below that no rollout reaches it.
        colliders = [{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": -1.0e6}]
    else:
        raise ValueError(f"unknown support {support!r}")
    free = jnp.ones((positions.shape[0],), dtype=dtype)
    return _template(spec.kind, positions, tets, free, spacing, dtype, False, colliders=colliders)


def _bodies(spec, dtype, rng):
    """Several free cubes in mesh-mesh contact over a plane: a stack or a pile."""
    p = dict(spec.params)
    count, n = int(p["count"]), int(p.get("n", 5))
    size = float(p.get("size", 0.2))
    spacing = size / (n - 1)
    gap = float(p.get("gap", 1.0)) * spacing
    per_layer = int(p.get("per_layer", 1))
    side = int(np.ceil(np.sqrt(per_layer)))
    all_positions, all_tets, offset = [], [], 0
    for index in range(count):
        layer, slot = divmod(index, per_layer)
        column, row = divmod(slot, side)
        shift = rng.uniform(-0.3, 0.3, 2) * spacing
        origin = (
            column * (size + gap) + shift[0],
            row * (size + gap) + shift[1],
            0.5 * spacing + layer * (size + gap),
        )
        positions, tets = nedo_scenes.kuhn_box(n, n, n, spacing, origin, 0.1, rng)
        all_positions.append(positions)
        all_tets.append(tets + offset)
        offset += positions.shape[0]
    positions, tets = np.concatenate(all_positions), np.concatenate(all_tets)
    free = jnp.ones((positions.shape[0],), dtype=dtype)
    return _template(
        spec.kind,
        positions,
        tets,
        free,
        spacing,
        dtype,
        False,
        colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}],
        self_collision=True,
        contact_capacity=int(p.get("capacity", 32768 * max(1, count // 2))),
        contact_max_per_vertex=256,  # so VBD can solve the same scene
    )


_BUILDERS = {"bar": _bar, "block": _block, "bodies": _bodies}


# ---- instances ---------------------------------------------------------------------------


def _instance(template, spec):
    """The standard instance with the spec's overrides, as a problem and a state."""
    values = dict(STANDARD)
    overrides = dict(spec.overrides)
    unknown = set(overrides) - set(values) - {"length_unit", "mass_unit", "mass_contrast"}
    if unknown:
        raise ValueError(f"{spec.id}: unknown overrides {sorted(unknown)}")
    values.update({key: overrides[key] for key in overrides if key in values})

    young, poisson = float(values["young"]), float(values["poisson"])
    density, dt = float(values["density"]), float(values["dt"])
    gravity = np.asarray(values["gravity"], dtype=np.float64)
    rest = template.rest

    # A change of units: lengths multiplied by ``a`` are applied to the mesh by the
    # builder's ``length`` argument, so here only the quantities derived from them move.
    a, b = float(overrides.get("length_unit", 1.0)), float(overrides.get("mass_unit", 1.0))
    young, density, gravity = young * b / a, density * b / a**3, gravity * a

    rotation = dict(spec.params).get("rotation")
    if rotation is not None:
        gravity = _rotation(int(rotation)) @ gravity

    mean_mass = float(template.unit_mass.mean()) * density
    draw = nedo_scenes.InstanceDraw(
        mu=young / (2.0 * (1.0 + poisson)),
        lam=young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)),
        density=density,
        dt=dt,
        kappa=cubic_stiffness(mean_mass, dt, template.d_hat) * float(values["kappa_factor"]),
        friction=float(values["friction"]),
        eps_v=float(values["eps_v_factor"]) * template.spacing / dt,
        gravity=gravity,
        position=rest.copy(),
        velocity=np.zeros_like(rest),
    )
    problem, state = nedo_scenes.instantiate(template, draw)

    contrast = overrides.get("mass_contrast")
    if contrast is not None:
        # Alternating heavy and light segments along the first axis of the rest shape.
        segments, ratio = int(contrast[0]), float(contrast[1])
        along = rest[:, 0] - rest[:, 0].min()
        band = np.minimum((along / (np.ptp(rest[:, 0]) + 1e-30) * segments).astype(int), segments - 1)
        factor = np.where(band % 2 == 1, ratio, 1.0)
        mass = problem.topology.mass * jnp.asarray(factor, dtype=problem.topology.mass.dtype)
        problem = dataclasses.replace(problem, topology=dataclasses.replace(problem.topology, mass=mass))
    return problem, state


@functools.lru_cache(maxsize=2)
def _evaluate_set(dtype_name: str):
    """The held-out scenes of ``nedo.evaluate``, drawn exactly as it draws them."""
    dtype = jnp.dtype(dtype_name)
    rng = np.random.default_rng(EVALUATE_SEED)
    templates = nedo_scenes.build_templates(rng, dtype, 2, max_per_vertex=256)
    return [(template, *nedo_scenes.randomize(template, rng)) for template in templates]


@functools.lru_cache(maxsize=2)
def _train_set(dtype_name: str):
    """Scenes for training the suite's own learned methods: the same generator, another seed."""
    dtype = jnp.dtype(dtype_name)
    rng = np.random.default_rng(TRAIN_SEED)
    templates = nedo_scenes.build_templates(rng, dtype, TRAIN_PER_KIND, max_per_vertex=256)
    return [(template, *nedo_scenes.randomize(template, rng)) for template in templates]


def invalid_reason(scene: BenchScene) -> str | None:
    """Why a scene cannot be solved by a truncating solver, or ``None`` if it can.

    DAT keeps a penetration-free state penetration-free and cannot repair one that is
    not, so a start inside an analytic collider is not a valid benchmark state. (A random
    draw can produce one: the T1 scenes distort the body before placing it.)
    """
    from diff_vbd.solver.nedo.solver import _lowest_collider_distance

    contact = scene.problem.contact
    if bool(contact.params.enabled) and contact.colliders.kind.shape[0] > 0:
        lowest = float(_lowest_collider_distance(contact.colliders, scene.state.position))
        if not lowest > 0.0:
            return f"starts inside a collider (signed distance {lowest:.3g})"
    return None


def build(spec: SceneSpec, dtype=jnp.float64) -> BenchScene:
    if spec.kind in ("evaluate", "train"):
        drawn = _evaluate_set if spec.kind == "evaluate" else _train_set
        template, problem, state = drawn(jnp.dtype(dtype).name)[dict(spec.params)["index"]]
        return BenchScene(spec, template, problem, state)
    rng = np.random.default_rng(spec.seed)
    template = _BUILDERS[spec.kind](spec, dtype, rng)
    problem, state = _instance(template, spec)
    return BenchScene(spec, template, problem, state)


# ---- the registry ------------------------------------------------------------------------


def all_specs() -> list[SceneSpec]:
    specs = []

    # T1: two of each kind, in the order ``nedo.scenes.SCENE_BUILDERS`` builds them.
    for index in range(2 * len(nedo_scenes.SCENE_BUILDERS)):
        kind = nedo_scenes.SCENE_BUILDERS[index // 2].__name__
        specs.append(_spec(f"T1-{kind}-{index % 2}", "T1", "evaluate", {"index": index}))

    # TR: training scenes for learned methods built in the suite; same generator as T1.
    for index in range(TRAIN_PER_KIND * len(nedo_scenes.SCENE_BUILDERS)):
        kind = nedo_scenes.SCENE_BUILDERS[index // TRAIN_PER_KIND].__name__
        specs.append(_spec(f"TR-{kind}-{index % TRAIN_PER_KIND}", "TR", "train", {"index": index}))

    # T2: the scale ladder. Vertex counts: bars 825 / 5,265 / 37,281 / 279,873;
    # blocks 1,000 / 8,000 / 64,000 / 512,000.
    for k in (4, 8, 16, 32):
        big = k == 32
        specs.append(_spec(f"T2-cantilever-k{k}", "T2", "bar", {"k": k}, seed=k, optional=big))
        specs.append(_spec(f"T2-twist-k{k}", "T2", "bar", {"k": k, "end": "twist"}, seed=100 + k, optional=big))
    for n in (10, 20, 40, 80):
        specs.append(_spec(f"T2-drop-n{n}", "T2", "block", {"n": n}, seed=200 + n, optional=n == 80))

    # T3: one factor at a time, from the k=4 cantilever and the n=10 drop.
    base, drop = {"k": 4}, {"n": 10}
    for poisson in (0.45, 0.49, 0.499):
        specs.append(_spec(f"T3-cantilever-poisson{poisson}", "T3", "bar", base, {"poisson": poisson}, seed=4))
        specs.append(_spec(f"T3-drop-poisson{poisson}", "T3", "block", drop, {"poisson": poisson}, seed=210))
    specs.append(_spec("T3-cantilever-dt30", "T3", "bar", base, {"dt": 1.0 / 30.0}, seed=4))
    specs.append(_spec("T3-drop-dt30", "T3", "block", drop, {"dt": 1.0 / 30.0}, seed=210))
    specs.append(_spec("T3-cantilever-mass100", "T3", "bar", base, {"mass_contrast": (8, 100.0)}, seed=4))
    specs.append(_spec("T3-cantilever-graded10", "T3", "bar", {"k": 4, "grading": 10.0}, seed=4))
    # The unrotated twin of the rotation set: no jitter, so the meshes are congruent.
    specs.append(_spec("T3-cantilever-rot-none", "T3", "bar", {"k": 4, "jitter": 0.0}, seed=4))
    for index in range(10):
        specs.append(
            _spec(f"T3-cantilever-rot{index}", "T3", "bar", {"k": 4, "jitter": 0.0, "rotation": index}, seed=4)
        )
    # Millimetres and grams: the same body in other units.
    specs.append(
        _spec(
            "T3-cantilever-units",
            "T3",
            "bar",
            {"k": 4, "jitter": 0.0, "length": 1000.0},
            {"length_unit": 1000.0, "mass_unit": 1000.0},
            seed=4,
        )
    )
    specs.append(_spec("T3-long-freefall", "T3", "block", {"n": 6, "support": "none"}, seed=6, steps=500))
    specs.append(_spec("T3-long-rest", "T3", "block", {"n": 6, "height": 0.02}, seed=6, steps=500))
    specs.append(_spec("T3-long-cantilever", "T3", "bar", base, seed=4, steps=500))

    # T4: contact-rich.
    specs.append(_spec("T4-stack3", "T4", "bodies", {"count": 3}, seed=3))
    specs.append(_spec("T4-stack10", "T4", "bodies", {"count": 10}, seed=10))
    specs.append(_spec("T4-pile20", "T4", "bodies", {"count": 20, "per_layer": 4, "n": 4}, seed=20))
    specs.append(_spec("T4-bowl", "T4", "block", {"n": 8, "size": 0.3, "support": "bowl"}, seed=8))
    return specs


def select(tiers=None, ids=None, include_optional=False) -> list[SceneSpec]:
    """Specs by tier and/or id. Naming an id selects it even if it is optional."""
    chosen = []
    for spec in all_specs():
        if ids and spec.id in ids:
            chosen.append(spec)
        elif tiers and spec.tier in tiers and not ids:
            if include_optional or not spec.optional:
                chosen.append(spec)
    if ids:
        missing = set(ids) - {spec.id for spec in chosen}
        if missing:
            raise ValueError(f"unknown scene ids: {sorted(missing)}")
    return chosen
