"""Streaming XDMF + HDF5 trajectory export, for ParaView.

Why not ``meshio``: its ``TimeSeriesWriter`` signature is ``(filename, data_format)`` and that
is the whole of it -- no compression, no chunking, no dtype control. At six hundred vertices
that is irrelevant; at a million it is the difference between 76 GB and something you can
actually copy to the machine with the GPU in it. It also derives the HDF5 filename without
the directory, so asking it for ``runs/foo/traj.xdmf`` writes ``./traj.h5`` while the XML
points at ``runs/foo/traj.h5`` -- a run directory that is silently unreadable. Writing the
container here costs about a hundred lines and removes both problems.

**Two streams, two strides.** The surface is what you look at and it is cheap: boundary
vertices grow as V^(2/3), so a million-vertex mesh has perhaps forty thousand of them, about
1 MB a frame. The volume is what you *interrogate* -- clipping into the interior, thresholding
J < 0 to find inverted elements -- and it is expensive, tens of MB a frame, but you rarely
need it at full temporal resolution. So they are written independently, each with its own
stride, into one HDF5 with one ``.xdmf`` index apiece. At a million vertices over a thousand
frames that is ~1.1 GB of surface plus ~1.5 GB of volume at stride 50, against 76 GB for the
naive everything-every-frame export.

The surface triangles are stored twice over, deliberately: in surface-local indices because
that is what XDMF requires of a geometry with its own point array, and as a global lookup
(``/surface/vertex_indices``) because otherwise the correspondence between the two streams is
destroyed and you cannot ask which volume vertex a surface vertex is.

Static data -- connectivity, rest state, boundary masks -- is written once and *referenced*
from every timestep. The reference costs a couple of hundred bytes of XML per frame; the
alternative, repeating connectivity in each frame, is what makes a VTU series 2.5x larger
than this for identical content.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from diff_vbd.export.fields import (
    DEFAULT_SURFACE_POINT_FIELDS,
    DEFAULT_VOLUME_CELL_FIELDS,
    compute_cell_fields,
    compute_point_fields,
    static_point_fields,
    to_numpy,
)
from diff_vbd.export.sink import FrameDiagnostics
from diff_vbd.model import SimulationProblem, SimulationState

#: Past this, an un-strided volume stream is very likely a mistake, so say so once at open().
_VOLUME_WARNING_BYTES = 8 * 1024**3


def _xdmf_type(array: np.ndarray) -> tuple[str, int]:
    """Map a numpy dtype onto XDMF's (DataType, Precision) pair."""
    kind = array.dtype.kind
    if kind == "f":
        return "Float", array.dtype.itemsize
    if kind in "iu":
        return "Int", array.dtype.itemsize
    raise TypeError(
        f"cannot describe dtype {array.dtype} in XDMF; cast to a float or integer first"
    )


class XdmfTrajectorySink:
    """Stream a trajectory to ``<directory>/{surface,volume}.xdmf`` + one shared HDF5."""

    def __init__(
        self,
        directory: str | Path,
        *,
        basename: str = "traj",
        surface: bool = True,
        volume: bool = True,
        surface_stride: int = 1,
        volume_stride: int = 1,
        surface_point_fields: tuple[str, ...] = DEFAULT_SURFACE_POINT_FIELDS,
        volume_point_fields: tuple[str, ...] = (),
        volume_cell_fields: tuple[str, ...] = DEFAULT_VOLUME_CELL_FIELDS,
        dtype=np.float32,
        compression: str | None = "gzip",
        compression_level: int = 4,
    ):
        if surface_stride < 1 or volume_stride < 1:
            raise ValueError("strides must be >= 1")
        if not (surface or volume):
            raise ValueError("at least one of surface= or volume= must be enabled")

        self.directory = Path(directory)
        self.basename = basename
        self._want_surface = surface
        self._want_volume = volume
        self._surface_stride = surface_stride
        self._volume_stride = volume_stride
        self._surface_point_fields = tuple(surface_point_fields)
        self._volume_point_fields = tuple(volume_point_fields)
        self._volume_cell_fields = tuple(volume_cell_fields)
        self._dtype = dtype
        self._compression = compression
        self._compression_level = compression_level

        self._file = None
        self._closed = False
        # (hdf5 group path, time) per written frame, per stream: everything the index needs.
        self._surface_frames: list[tuple[str, float]] = []
        self._volume_frames: list[tuple[str, float]] = []
        self._surface_indices: np.ndarray | None = None
        self._surface_gather = None  # the same indices, on device, for per-frame gathers
        self._counts: dict[str, int] = {}

    # -- static -------------------------------------------------------------------------

    def open(self, problem: SimulationProblem, state: SimulationState) -> None:
        try:
            import h5py
        except ImportError as error:  # pragma: no cover -- environment, not logic
            raise ImportError(
                "XdmfTrajectorySink needs h5py. Install the extra: pip install 'diff-vbd[viz]'"
            ) from error

        self.directory.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(self.directory / f"{self.basename}.h5", "w")

        rest = to_numpy(problem.mesh.rest_positions)
        tets = to_numpy(problem.mesh.tets).astype(np.int32)
        num_vertices = int(rest.shape[0])
        self._counts = {"vertices": num_vertices, "tets": int(tets.shape[0])}
        statics = static_point_fields(problem, dtype=self._dtype)

        if self._want_volume:
            group = self._file.create_group("volume")
            self._write_static(group, "tets", tets)
            self._write_static(group, "rest", rest.astype(self._dtype))
            for name, values in statics.items():
                self._write_static(group, f"static/{name}", values)
            self._warn_if_volume_is_large()

        if self._want_surface:
            triangles_global = self._surface_triangles(problem)
            surface_indices = np.unique(triangles_global)
            # Global -> surface-local, as a dense lookup rather than a dict: at a million
            # vertices the dict costs more than the array it is indexing.
            lookup = np.full(num_vertices, -1, dtype=np.int32)
            lookup[surface_indices] = np.arange(surface_indices.shape[0], dtype=np.int32)
            self._surface_indices = surface_indices
            self._surface_gather = jnp.asarray(surface_indices)

            group = self._file.create_group("surface")
            self._write_static(group, "triangles", lookup[triangles_global])
            self._write_static(group, "vertex_indices", surface_indices.astype(np.int32))
            self._write_static(
                group, "rest", rest[surface_indices].astype(self._dtype)
            )
            for name, values in statics.items():
                self._write_static(group, f"static/{name}", values[surface_indices])
            self._counts["surface_vertices"] = int(surface_indices.shape[0])
            self._counts["surface_triangles"] = int(triangles_global.shape[0])

    def _surface_triangles(self, problem: SimulationProblem) -> np.ndarray:
        """The boundary triangles in global indices, reusing contact's copy when it exists.

        ``problem.contact.surface_triangles`` is populated only when self-collision is on --
        otherwise it is a ``(0, 3)`` placeholder -- so a collider-only or elasticity-only run
        has to extract the boundary here. Same function either way, so the two paths cannot
        disagree about winding.
        """
        existing = to_numpy(problem.contact.surface_triangles)
        if existing.shape[0] > 0:
            return existing.astype(np.int32)

        from diff_vbd.setup.topology import build_surface_topology

        triangles, _edges, _vertices = build_surface_topology(problem.mesh.tets)
        return to_numpy(triangles).astype(np.int32)

    def _warn_if_volume_is_large(self) -> None:
        per_frame = self._counts["vertices"] * 3 * np.dtype(self._dtype).itemsize
        per_frame += self._counts["tets"] * len(self._volume_cell_fields) * np.dtype(
            self._dtype
        ).itemsize
        if per_frame * 1000 // self._volume_stride > _VOLUME_WARNING_BYTES:
            import warnings

            warnings.warn(
                f"volume stream is ~{per_frame / 1024**2:.0f} MB per written frame at "
                f"stride {self._volume_stride}. A thousand-step run would produce "
                f"~{per_frame * 1000 / self._volume_stride / 1024**3:.1f} GB. Raise "
                f"volume_stride=, trim volume_cell_fields=, or pass volume=False -- the "
                f"surface stream alone is usually what you want to scrub through.",
                stacklevel=3,
            )

    def _write_static(self, group, name: str, array: np.ndarray) -> None:
        group.create_dataset(name, data=array, **self._dataset_options(array))

    def _dataset_options(self, array: np.ndarray) -> dict:
        # shuffle= reorders bytes by significance before deflate, which is what makes gzip
        # work on float arrays at all: without it neighbouring floats share almost no byte
        # patterns and the ratio is ~1.0.
        if self._compression is None or array.size == 0:
            return {}
        return {
            "compression": self._compression,
            "compression_opts": self._compression_level,
            "shuffle": True,
        }

    # -- per frame ----------------------------------------------------------------------

    def write_frame(
        self,
        problem: SimulationProblem,
        state: SimulationState,
        diagnostics: FrameDiagnostics,
    ) -> None:
        if self._file is None:
            raise RuntimeError("write_frame() before open()")

        time = float(diagnostics.time)
        if self._want_surface and diagnostics.step_index % self._surface_stride == 0:
            path = f"surface/frames/{len(self._surface_frames):06d}"
            group = self._file.create_group(path)
            # Gathered on device, so a large mesh moves only its boundary across the bus.
            # Transferring all V vertices to keep the ~4% that are on the surface would make
            # the cheap stream cost the same as the expensive one.
            positions = to_numpy(state.position[self._surface_gather])
            self._write_static(group, "points", positions.astype(self._dtype))
            for name, values in compute_point_fields(
                problem,
                state,
                self._surface_point_fields,
                dtype=self._dtype,
                indices=self._surface_gather,
            ).items():
                self._write_static(group, name, values)
            self._surface_frames.append((path, time))

        if self._want_volume and diagnostics.step_index % self._volume_stride == 0:
            path = f"volume/frames/{len(self._volume_frames):06d}"
            group = self._file.create_group(path)
            self._write_static(
                group, "points", to_numpy(state.position).astype(self._dtype)
            )
            for name, values in compute_point_fields(
                problem, state, self._volume_point_fields, dtype=self._dtype
            ).items():
                self._write_static(group, name, values)
            for name, values in compute_cell_fields(
                problem, state, self._volume_cell_fields, dtype=self._dtype
            ).items():
                self._write_static(group, name, values)
            self._volume_frames.append((path, time))

    # -- index --------------------------------------------------------------------------

    def close(self) -> None:
        """Write the two XDMF indices and close the container. Idempotent.

        Called from a ``finally``, so it runs after a mid-run failure with however many
        frames were completed -- which is the run you most want to open.
        """
        if self._closed or self._file is None:
            self._closed = True
            return
        try:
            if self._want_surface:
                self._write_index(
                    self.directory / "surface.xdmf",
                    self._surface_frames,
                    topology_type="Triangle",
                    topology_path="surface/triangles",
                    topology_count=self._counts.get("surface_triangles", 0),
                    nodes_per_cell=3,
                    static_group="surface/static",
                    point_count=self._counts.get("surface_vertices", 0),
                    cell_count=self._counts.get("surface_triangles", 0),
                )
            if self._want_volume:
                self._write_index(
                    self.directory / "volume.xdmf",
                    self._volume_frames,
                    topology_type="Tetrahedron",
                    topology_path="volume/tets",
                    topology_count=self._counts.get("tets", 0),
                    nodes_per_cell=4,
                    static_group="volume/static",
                    point_count=self._counts.get("vertices", 0),
                    cell_count=self._counts.get("tets", 0),
                )
        finally:
            self._file.close()
            self._file = None
            self._closed = True

    def _write_index(
        self,
        path: Path,
        frames: list[tuple[str, float]],
        *,
        topology_type: str,
        topology_path: str,
        topology_count: int,
        nodes_per_cell: int,
        static_group: str,
        point_count: int,
        cell_count: int,
    ) -> None:
        container = f"{self.basename}.h5"
        root = ElementTree.Element("Xdmf", Version="3.0")
        domain = ElementTree.SubElement(root, "Domain")
        collection = ElementTree.SubElement(
            domain,
            "Grid",
            Name="TimeSeries",
            GridType="Collection",
            CollectionType="Temporal",
        )

        static_names = list(self._file[static_group]) if static_group in self._file else []

        for group_path, time in frames:
            grid = ElementTree.SubElement(collection, "Grid", GridType="Uniform")
            ElementTree.SubElement(grid, "Time", Value=repr(time))

            topology = ElementTree.SubElement(
                grid,
                "Topology",
                TopologyType=topology_type,
                NumberOfElements=str(topology_count),
            )
            self._data_item(
                topology, container, topology_path, (topology_count, nodes_per_cell)
            )

            geometry = ElementTree.SubElement(grid, "Geometry", GeometryType="XYZ")
            self._data_item(
                geometry, container, f"{group_path}/points", (point_count, 3)
            )

            for name in self._file[group_path]:
                if name == "points":
                    continue
                self._attribute(
                    grid, container, f"{group_path}/{name}", name, point_count, cell_count
                )
            for name in static_names:
                self._attribute(
                    grid,
                    container,
                    f"{static_group}/{name}",
                    name,
                    point_count,
                    cell_count,
                )

        ElementTree.indent(root)
        ElementTree.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

    def _attribute(
        self,
        grid,
        container: str,
        dataset_path: str,
        name: str,
        point_count: int,
        cell_count: int,
    ) -> None:
        """Attach one dataset as an XDMF Attribute, inferring where it lives and its rank.

        ``Center`` is decided by length rather than declared, because a per-vertex and a
        per-cell field are otherwise indistinguishable by name -- and getting it wrong makes
        ParaView silently render a field against the wrong elements.
        """
        dataset = self._file[dataset_path]
        shape = dataset.shape
        if shape[0] == point_count:
            center = "Node"
        elif shape[0] == cell_count:
            center = "Cell"
        else:  # pragma: no cover -- only reachable if a field builder returns a wrong length
            raise ValueError(
                f"{dataset_path} has leading dimension {shape[0]}, which matches neither "
                f"the {point_count} points nor the {cell_count} cells of this stream"
            )
        rank = "Vector" if len(shape) > 1 and shape[1] == 3 else "Scalar"
        attribute = ElementTree.SubElement(
            grid, "Attribute", Name=name, AttributeType=rank, Center=center
        )
        self._data_item(attribute, container, dataset_path, shape)

    def _data_item(self, parent, container: str, dataset_path: str, shape) -> None:
        array = self._file[dataset_path]
        data_type, precision = _xdmf_type(np.empty(0, dtype=array.dtype))
        item = ElementTree.SubElement(
            parent,
            "DataItem",
            DataType=data_type,
            Dimensions=" ".join(str(int(n)) for n in shape),
            Format="HDF",
            Precision=str(precision),
        )
        item.text = f"{container}:/{dataset_path}"
