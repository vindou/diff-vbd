"""Quality checks and selectors for author-supplied validation meshes.

These operate on a mesh that already exists rather than producing one. That inversion matters
for what the checks are *for*: with geometry authored in CAD and meshed externally, the mesh
is an input that can be wrong, and the ways it goes wrong are quiet. A tetrahedron exported
with negative orientation, a model that drifted from its nominal dimensions, an element that
is nearly degenerate -- none of these raise anything, and all of them would be charged to the
solver when a benchmark came out wrong.

So the mesh gets validated before it is used to validate anything else.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np


def tet_orientations(positions: jnp.ndarray, tets: jnp.ndarray) -> np.ndarray:
    """Signed volumes times six, one per tetrahedron.

    ``deformation_gradient`` computes ``Ds @ inv(Dm)`` with no absolute value anywhere, so a
    negatively oriented rest element inverts the sign of ``det F`` for that element forever.
    It would then be reported as an inverted element by the ``jacobian`` field and by
    ``diagnostics.csv``, which is exactly the diagnostic you would be relying on to tell you
    the simulation had gone wrong.
    """
    points = np.asarray(positions)[np.asarray(tets)]
    return np.linalg.det(points[:, 1:] - points[:, :1])


def total_volume(positions: jnp.ndarray, tets: jnp.ndarray) -> float:
    """Summed absolute tet volume."""
    return float(np.abs(tet_orientations(positions, tets)).sum() / 6.0)


def surface_volume(path) -> float:
    """Volume enclosed by a binary STL, by the divergence theorem.

    The tetrahedralisation is supposed to reproduce the CAD solid, so the solid is what it
    should be checked against. Comparing tet volume to the *bounding box* instead only works
    for prisms -- a cone fills pi/12 of its box, a cylinder pi/4 -- so that check would reject
    correct meshes for every asset that is not a box.

    ``sum(v0 . (v1 x v2)) / 6`` is signed, so it also reports orientation: a negative result
    means the surface is wound inward, which fTetWild would tetrahedralise into the complement
    of the intended solid.
    """
    raw = np.fromfile(path, dtype=np.uint8)
    if raw[:5].tobytes().lower() == b"solid" and b"facet normal" in raw[:512].tobytes():
        raise ValueError(f"{path} is ASCII STL; this reader handles binary STL only")
    count = int(np.frombuffer(raw[80:84].tobytes(), dtype="<u4")[0])
    record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    facets = np.frombuffer(raw[84 : 84 + count * 50].tobytes(), dtype=record, count=count)
    v = facets["v"].astype(np.float64)
    return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)


def aspect_ratios(positions: jnp.ndarray, tets: jnp.ndarray) -> np.ndarray:
    """Longest edge divided by the radius of the inscribed sphere, per tetrahedron.

    A sliver has a nearly singular ``Dm``, so ``inv(Dm)`` amplifies whatever error is in the
    deformed positions. Reported rather than enforced -- what counts as too thin depends on
    the case -- but a benchmark that disagrees with theory is worth checking against this
    before anything else is suspected.
    """
    points = np.asarray(positions)[np.asarray(tets)]
    volume = np.abs(tet_orientations(positions, tets)) / 6.0
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    longest = np.max(
        [np.linalg.norm(points[:, a] - points[:, b], axis=-1) for a, b in pairs], axis=0
    )
    faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    area = sum(
        0.5
        * np.linalg.norm(
            np.cross(points[:, b] - points[:, a], points[:, c] - points[:, a]), axis=-1
        )
        for a, b, c in faces
    )
    inradius = np.where(area > 0.0, 3.0 * volume / np.maximum(area, 1e-300), 0.0)
    return np.where(inradius > 0.0, longest / np.maximum(inradius, 1e-300), np.inf)


def face_at_extreme(
    positions: jnp.ndarray, *, axis: int = 0, side: str = "min", tolerance: float = 1.0e-6
) -> np.ndarray:
    """Indices of vertices on the face at the minimum or maximum of ``axis``.

    ``tolerance`` is absolute and defaults loose enough for a CAD export whose nominal
    boundary plane is not exactly representable, which is the usual case.
    """
    coordinate = np.asarray(positions)[:, axis]
    if side == "min":
        return np.flatnonzero(coordinate <= coordinate.min() + tolerance).astype(np.int32)
    if side == "max":
        return np.flatnonzero(coordinate >= coordinate.max() - tolerance).astype(np.int32)
    raise ValueError(f"side must be 'min' or 'max', got {side!r}")


def clamped_end_mask(
    positions: jnp.ndarray, *, axis: int = 0, tolerance: float = 1.0e-6
) -> tuple[jnp.ndarray, np.ndarray]:
    """Return ``(free_mask, clamped_indices)`` for the face at the minimum of ``axis``.

    ``free_mask`` is the float mask ``assemble_problem`` expects: 1.0 where a vertex may
    move, 0.0 where it is held.
    """
    clamped = face_at_extreme(positions, axis=axis, side="min", tolerance=tolerance)
    free_mask = np.ones(int(np.asarray(positions).shape[0]), dtype=np.float64)
    free_mask[clamped] = 0.0
    return jnp.asarray(free_mask, dtype=positions.dtype), clamped


def beam_dimensions(positions: jnp.ndarray) -> tuple[float, float, float]:
    """Return the ``(length, height, depth)`` extent, measured from the mesh.

    Measured rather than declared, so the analytical reference is computed for the geometry
    that actually exists. A model that came out 99.6 long instead of 100 changes the
    Euler-Bernoulli deflection by 1.6% -- comparable to the tolerance the benchmark asserts.
    """
    points = np.asarray(positions)
    extent = points.max(axis=0) - points.min(axis=0)
    return tuple(float(v) for v in extent)
