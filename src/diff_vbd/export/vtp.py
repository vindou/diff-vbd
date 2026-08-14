"""Static analytic collider geometry, as VTK PolyData.

Colliders are not part of the tet mesh and have no business in its XDMF: they are a different
grid with a different topology, and forcing them in would mean carrying a "which part is this"
field on every cell for the rest of the run. They are also *static* -- a plane or a sphere is
fixed for the whole simulation -- so they are written exactly once, at ``open()``, and ParaView
loads them alongside the trajectory as a second source.

A plane is infinite analytically and has to be given a finite extent to be drawn at all. It is
sized from the rest mesh's bounding box and anchored by projecting the mesh centre onto the
plane rather than at ``offset * normal``, so a plane whose foot point is far from the origin
still renders next to the mesh instead of somewhere off in space.

ASCII, uncompressed, on purpose. This file is a handful of kilobytes and written once; the
byte-count arguments that drive the trajectory format do not apply, and being able to read it
in a text editor when a collider is in the wrong place is worth more.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np

from diff_vbd.export.fields import to_numpy
from diff_vbd.export.sink import FrameDiagnostics
from diff_vbd.model import SimulationProblem, SimulationState
from diff_vbd.solver.contact.colliders import COLLIDER_KINDS


def _orthonormal_tangents(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane. Seeded from the least-aligned axis, so the
    cross product is never taken against something nearly parallel to the normal."""
    seed = np.eye(3)[int(np.argmin(np.abs(normal)))]
    first = np.cross(normal, seed)
    first /= np.linalg.norm(first)
    return first, np.cross(normal, first)


def _plane_patch(
    normal: np.ndarray, offset: float, scene_center: np.ndarray, extent: float
) -> tuple[np.ndarray, np.ndarray]:
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    first, second = _orthonormal_tangents(normal)
    anchor = scene_center - (float(np.dot(normal, scene_center)) - offset) * normal
    corners = np.array(
        [
            anchor - first * extent - second * extent,
            anchor + first * extent - second * extent,
            anchor + first * extent + second * extent,
            anchor - first * extent + second * extent,
        ]
    )
    return corners, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)


def _uv_sphere(
    center: np.ndarray, radius: float, meridians: int = 32, parallels: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """A UV sphere with real poles, rather than degenerate rings at the top and bottom."""
    center = np.asarray(center, dtype=np.float64)
    rings = parallels - 1
    thetas = np.linspace(0.0, 2.0 * np.pi, meridians, endpoint=False)
    phis = np.pi * (np.arange(1, parallels) / parallels)

    ring_points = np.stack(
        [
            np.outer(np.sin(phis), np.cos(thetas)),
            np.outer(np.sin(phis), np.sin(thetas)),
            np.repeat(np.cos(phis)[:, None], meridians, axis=1),
        ],
        axis=-1,
    ).reshape(-1, 3)
    points = np.concatenate(
        [[[0.0, 0.0, 1.0]], ring_points, [[0.0, 0.0, -1.0]]]
    ) * radius + center

    north, south = 0, 1 + rings * meridians
    triangles = []
    for j in range(meridians):
        nxt = (j + 1) % meridians
        triangles.append([north, 1 + nxt, 1 + j])
    for i in range(rings - 1):
        upper, lower = 1 + i * meridians, 1 + (i + 1) * meridians
        for j in range(meridians):
            nxt = (j + 1) % meridians
            triangles.append([upper + j, upper + nxt, lower + j])
            triangles.append([upper + nxt, lower + nxt, lower + j])
    last = 1 + (rings - 1) * meridians
    for j in range(meridians):
        nxt = (j + 1) % meridians
        triangles.append([south, last + j, last + nxt])

    return points, np.array(triangles, dtype=np.int32)


def build_collider_polydata(
    problem: SimulationProblem, padding: float = 1.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(points, triangles, collider_id, kind)`` for every enabled collider."""
    colliders = problem.contact.colliders
    enabled = to_numpy(colliders.enabled).astype(bool)
    kinds = to_numpy(colliders.kind).astype(np.int32)

    rest = to_numpy(problem.mesh.rest_positions)
    scene_center = 0.5 * (rest.min(axis=0) + rest.max(axis=0))
    extent = float(np.max(rest.max(axis=0) - rest.min(axis=0))) * padding
    extent = max(extent, 1.0)

    all_points: list[np.ndarray] = []
    all_triangles: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    all_kinds: list[np.ndarray] = []
    vertex_base = 0

    for index in range(kinds.shape[0]):
        if not enabled[index]:
            continue
        if kinds[index] == COLLIDER_KINDS["PLANE"]:
            points, triangles = _plane_patch(
                to_numpy(colliders.normal)[index],
                float(to_numpy(colliders.offset)[index]),
                scene_center,
                extent,
            )
        elif kinds[index] == COLLIDER_KINDS["SPHERE"]:
            points, triangles = _uv_sphere(
                to_numpy(colliders.center)[index],
                float(to_numpy(colliders.radius)[index]),
            )
        else:  # pragma: no cover -- a new kind should fail loudly, not vanish from the view
            raise ValueError(f"collider {index} has unknown kind {int(kinds[index])}")

        all_points.append(points)
        all_triangles.append(triangles + vertex_base)
        all_ids.append(np.full(triangles.shape[0], index, dtype=np.int32))
        all_kinds.append(np.full(triangles.shape[0], kinds[index], dtype=np.int32))
        vertex_base += points.shape[0]

    if not all_points:
        empty_f = np.zeros((0, 3), dtype=np.float64)
        empty_i = np.zeros((0, 3), dtype=np.int32)
        return empty_f, empty_i, np.zeros(0, np.int32), np.zeros(0, np.int32)

    return (
        np.concatenate(all_points),
        np.concatenate(all_triangles),
        np.concatenate(all_ids),
        np.concatenate(all_kinds),
    )


def _data_array(parent, name: str | None, values: np.ndarray, components: int):
    attributes = {
        "type": "Float32" if values.dtype.kind == "f" else "Int32",
        "format": "ascii",
    }
    if components != 1:
        attributes["NumberOfComponents"] = str(components)
    if name is not None:
        attributes["Name"] = name
    element = ElementTree.SubElement(parent, "DataArray", **attributes)
    element.text = " ".join(
        f"{v:.9g}" if values.dtype.kind == "f" else str(int(v))
        for v in values.reshape(-1)
    )
    return element


def export_colliders_vtp(path: str | Path, problem: SimulationProblem) -> Path | None:
    """Write enabled colliders to ``path``. Returns None when there are none to write."""
    points, triangles, collider_ids, kinds = build_collider_polydata(problem)
    if triangles.shape[0] == 0:
        return None

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    root = ElementTree.Element(
        "VTKFile", type="PolyData", version="0.1", byte_order="LittleEndian"
    )
    piece = ElementTree.SubElement(
        ElementTree.SubElement(root, "PolyData"),
        "Piece",
        NumberOfPoints=str(points.shape[0]),
        NumberOfVerts="0",
        NumberOfLines="0",
        NumberOfStrips="0",
        NumberOfPolys=str(triangles.shape[0]),
    )
    _data_array(
        ElementTree.SubElement(piece, "Points"), None, points.astype(np.float32), 3
    )
    polys = ElementTree.SubElement(piece, "Polys")
    _data_array(polys, "connectivity", triangles, 1)
    _data_array(polys, "offsets", 3 * np.arange(1, triangles.shape[0] + 1, dtype=np.int32), 1)
    cell_data = ElementTree.SubElement(piece, "CellData", Scalars="collider_id")
    _data_array(cell_data, "collider_id", collider_ids, 1)
    _data_array(cell_data, "kind", kinds, 1)

    ElementTree.indent(root)
    ElementTree.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    return output


class ColliderSink:
    """Writes collider geometry once at ``open()``; a no-op for every frame after that."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.written: Path | None = None

    def open(self, problem: SimulationProblem, state: SimulationState) -> None:
        self.written = export_colliders_vtp(self.path, problem)

    def write_frame(
        self,
        problem: SimulationProblem,
        state: SimulationState,
        diagnostics: FrameDiagnostics,
    ) -> None: ...

    def close(self) -> None: ...
