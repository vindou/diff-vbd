"""Simulation export helpers.

Two products with different jobs, deliberately not merged into one:

``NPZ`` is the *programmatic* artifact -- a whole trajectory as arrays, for regression tests
and for anything that wants to read a run back in as data.

``XDMF + HDF5`` is the *visualisation and diagnostic* artifact -- streamed one frame at a
time, opened in ParaView, and the one that survives a run dying half way through. It is not a
better NPZ and it does not replace it; per-frame streaming is the wrong shape for "load the
whole trajectory as an array", which is exactly what the NPZ is good at.
"""

from diff_vbd.export.diagnostics import DiagnosticsCsvSink
from diff_vbd.export.fields import (
    CELL_FIELDS,
    POINT_FIELDS,
    compute_cell_fields,
    compute_point_fields,
    static_point_fields,
)
from diff_vbd.export.npz import (
    build_export_metadata,
    export_simulation_npz,
    extract_surface_mesh,
    surface_trajectory_from_history,
)
from diff_vbd.export.runs import open_run_directory
from diff_vbd.export.sink import FrameDiagnostics, MultiSink, TrajectorySink
from diff_vbd.export.vtp import ColliderSink, export_colliders_vtp
from diff_vbd.export.xdmf import XdmfTrajectorySink

__all__ = [
    "CELL_FIELDS",
    "POINT_FIELDS",
    "ColliderSink",
    "DiagnosticsCsvSink",
    "FrameDiagnostics",
    "MultiSink",
    "TrajectorySink",
    "XdmfTrajectorySink",
    "build_export_metadata",
    "compute_cell_fields",
    "compute_point_fields",
    "export_colliders_vtp",
    "export_simulation_npz",
    "extract_surface_mesh",
    "open_run_directory",
    "static_point_fields",
    "surface_trajectory_from_history",
]
