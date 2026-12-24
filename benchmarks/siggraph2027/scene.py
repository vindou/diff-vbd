"""The canonical scene: one solver-independent description that every adapter translates.

A ``CanonicalScene`` is plain data (NumPy arrays, numbers, strings) in SI units, z up. It holds what
``final.md`` §1.3 lists: reference geometry and tets, material, density, initial state, boundary
conditions, colliders, friction, time integration and horizon. Surface triangles and edges are
derived from the tets (``surface``), so no adapter can disagree about them.

``save`` writes ``scene.npz`` (arrays) and ``scene.json`` (everything else); ``content_hash`` is a
SHA-256 over both, and is what a run's manifest records. Adapter sizing hints (buffer capacities)
live in ``hints`` and are not part of the hash: they do not change the physics.

``from_table(name)`` gives the ten scenes of ``benchmarks.newton_mk.scenes`` in this form; later
scenes register a builder in ``BUILDERS``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

_ARRAYS = ("rest_positions", "tets", "mu", "lam", "initial_position", "initial_velocity", "dirichlet_mask")


@dataclasses.dataclass(frozen=True)
class CanonicalScene:
    scene_id: str
    rest_positions: np.ndarray  #: (V, 3) float64, metres
    tets: np.ndarray  #: (T, 4) int32, positive orientation
    mu: np.ndarray  #: Lame mu, Pa: shape () for a homogeneous body or (T,) per tet
    lam: np.ndarray  #: Lame lambda, Pa: same shape as ``mu``
    density: float  #: kg / m^3
    initial_position: np.ndarray  #: (V, 3)
    initial_velocity: np.ndarray  #: (V, 3), m / s
    dirichlet_mask: np.ndarray  #: (V,) bool: vertices held at their rest position
    law: str = "stable_neo_hookean"
    #: Analytic colliders: {"kind": "plane", "normal", "offset"} or {"kind": "sphere", "center", "radius", "outside"}.
    colliders: tuple = ()
    self_collision: bool = False
    #: Contact: ``model`` ("cubic"), ``d_hat`` (m), ``kappa`` (stiffness), ``friction`` (coefficient), ``eps_v`` (m / s).
    contact: dict = dataclasses.field(default_factory=dict)
    dt: float = 1.0 / 60.0
    gravity: tuple = (0.0, 0.0, -9.81)
    steps: int = 20  #: default horizon; a config may override it
    #: How the scene was made (generator, parameters, seed), for the record only.
    provenance: dict = dataclasses.field(default_factory=dict)
    #: Adapter sizing hints; not hashed.
    hints: dict = dataclasses.field(default_factory=dict)

    def _meta(self, with_hints: bool) -> dict:
        meta = {field.name: getattr(self, field.name) for field in dataclasses.fields(self) if field.name not in _ARRAYS}
        meta["colliders"] = [dict(collider) for collider in self.colliders]
        meta["gravity"] = [float(value) for value in self.gravity]
        if not with_hints:
            meta.pop("hints")
        return meta

    def content_hash(self) -> str:
        digest = hashlib.sha256()
        for name in _ARRAYS:
            array = np.ascontiguousarray(getattr(self, name))
            digest.update(f"{name}:{array.dtype.str}:{array.shape}".encode())
            digest.update(array.tobytes())
        digest.update(json.dumps(self._meta(with_hints=False), sort_keys=True, default=_plain).encode())
        return digest.hexdigest()

    def save(self, directory) -> str:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "scene.npz", **{name: np.asarray(getattr(self, name)) for name in _ARRAYS})
        meta = self._meta(with_hints=True)
        meta["content_hash"] = self.content_hash()
        (directory / "scene.json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=_plain) + "\n")
        return meta["content_hash"]

    @classmethod
    def load(cls, directory) -> "CanonicalScene":
        directory = Path(directory)
        meta = json.loads((directory / "scene.json").read_text())
        recorded = meta.pop("content_hash", None)
        arrays = dict(np.load(directory / "scene.npz"))
        meta["colliders"] = tuple(meta["colliders"])
        meta["gravity"] = tuple(meta["gravity"])
        scene = cls(**arrays, **meta)
        if recorded is not None and scene.content_hash() != recorded:
            raise ValueError(f"{directory}: content hash {scene.content_hash()} differs from the recorded {recorded}")
        return scene

    def summary(self) -> dict:
        return dict(scene_id=self.scene_id, content_hash=self.content_hash(), vertices=int(self.rest_positions.shape[0]),
                    tets=int(self.tets.shape[0]), dirichlet_vertices=int(self.dirichlet_mask.sum()),
                    heterogeneous=bool(np.ndim(self.mu) > 0), density=self.density, dt=self.dt, gravity=list(self.gravity),
                    colliders=[dict(collider) for collider in self.colliders], self_collision=self.self_collision,
                    contact=dict(self.contact), law=self.law, provenance=dict(self.provenance))


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"not JSON: {type(value).__name__}")


def surface(tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boundary triangles (outward for positively oriented tets) and their edges, from the tets alone."""
    tets = np.asarray(tets, dtype=np.int64)
    # Face opposite each vertex, wound outward when the tet has positive volume.
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]])
    key = np.sort(faces, axis=1)
    _, index, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    triangles = faces[index[counts == 1]]
    edges = np.unique(np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1), axis=0)
    return triangles.astype(np.int32), edges.astype(np.int32)


def tet_jacobians(rest_positions: np.ndarray, tets: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """det F per tet, F = Ds Dm^-1 (final.md §3.3)."""
    def shape(x):
        return np.stack([x[tets[:, 1]] - x[tets[:, 0]], x[tets[:, 2]] - x[tets[:, 0]], x[tets[:, 3]] - x[tets[:, 0]]], axis=-1)
    return np.linalg.det(shape(np.asarray(positions, dtype=np.float64))) / np.linalg.det(shape(np.asarray(rest_positions, dtype=np.float64)))


def from_table(name: str) -> CanonicalScene:
    """A scene of the megakernel speed table (``benchmarks.newton_mk.scenes``) in canonical form."""
    import jax

    jax.config.update("jax_enable_x64", True)  # the scenes are float64; without this JAX builds them in float32
    from benchmarks.newton_mk import scenes

    spec = scenes.SCENES[name]
    problem, state, _ = scenes.build(name)
    params = problem.contact.params
    if spec.kind == "block" and spec.params.get("support", "plane") == "bowl":
        radius = 3.0 * float(spec.params.get("size", 0.5))
        colliders = ({"kind": "sphere", "center": [0.0, 0.0, radius], "radius": radius, "outside": False},)
    elif spec.kind in ("block", "bodies"):
        colliders = ({"kind": "plane", "normal": [0.0, 0.0, 1.0], "offset": 0.0},)
    else:
        colliders = ()
    hints = {}
    if spec.kind == "bodies":
        hints["newton_mk"] = dict(contact_capacity=32768 * max(1, int(spec.params["count"]) // 2), contact_max_per_vertex=256)
    return CanonicalScene(
        scene_id=name,
        rest_positions=np.asarray(problem.mesh.rest_positions, dtype=np.float64),
        tets=np.asarray(problem.mesh.tets, dtype=np.int32),
        mu=np.asarray(problem.material.mu, dtype=np.float64), lam=np.asarray(problem.material.lam, dtype=np.float64),
        density=float(problem.material.density),
        initial_position=np.asarray(state.position, dtype=np.float64),
        initial_velocity=np.asarray(state.velocity, dtype=np.float64),
        dirichlet_mask=np.asarray(problem.boundary_conditions.dirichlet_mask, dtype=bool),
        colliders=colliders, self_collision=spec.kind == "bodies",
        contact=dict(model="cubic", d_hat=float(params.d_hat), kappa=float(params.kappa), friction=float(params.friction_mu),
                     eps_v=float(params.eps_v)),
        dt=float(problem.solver.dt), gravity=tuple(float(g) for g in np.asarray(problem.solver.external_acceleration)[0]),
        steps=20,
        provenance=dict(source="benchmarks.newton_mk.scenes", kind=spec.kind, params=dict(spec.params), seed=spec.seed,
                        overrides={key: (list(value) if isinstance(value, tuple) else value) for key, value in spec.overrides.items()}),
        hints=hints,
    )


#: scene id -> builder returning a ``CanonicalScene``. The ten table scenes to start with.
BUILDERS = {name: (lambda name=name: from_table(name)) for name in
            ("stack3", "stack10", "pile20", "bowl", "drop1k", "drop8k", "drop64k", "bar5k", "bar37k", "bar280k")}


def build(scene_id: str) -> CanonicalScene:
    if scene_id.startswith("adv_") and scene_id not in BUILDERS:
        from benchmarks.siggraph2027 import adversarial  # imports this module, so not at the top

        BUILDERS.update(adversarial.BUILDERS)
    if scene_id not in BUILDERS:
        raise KeyError(f"unknown scene {scene_id!r}; known: {', '.join(BUILDERS)}")
    return BUILDERS[scene_id]()
