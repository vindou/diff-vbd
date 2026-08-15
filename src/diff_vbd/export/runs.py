"""One call that produces a complete, openable run directory.

    runs/two_blocks/
      surface.xdmf      open this to scrub the trajectory
      volume.xdmf       open this to clip into the interior or threshold J < 0
      traj.h5           both indices point here; the only large file
      colliders.vtp     static, load alongside either index
      diagnostics.csv   min_toi, active pairs, minimum Jacobian per frame

The composition is the point. Geometry, colliders and diagnostics are three sinks with three
different lifetimes -- written every frame, written once, and flushed every frame -- and
keeping them separate means a failure in one does not cost you the others. ``MultiSink``
closes all of them even when one raises, which matters because the single most useful file
here when something has gone wrong is also the smallest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from diff_vbd.export.diagnostics import DiagnosticsCsvSink
from diff_vbd.export.fields import (
    DEFAULT_SURFACE_POINT_FIELDS,
    DEFAULT_VOLUME_CELL_FIELDS,
)
from diff_vbd.export.sink import MultiSink
from diff_vbd.export.vtp import ColliderSink
from diff_vbd.export.xdmf import XdmfTrajectorySink


def open_run_directory(
    directory: str | Path,
    *,
    surface: bool = True,
    volume: bool = True,
    surface_stride: int = 1,
    volume_stride: int = 1,
    surface_point_fields: tuple[str, ...] = DEFAULT_SURFACE_POINT_FIELDS,
    volume_point_fields: tuple[str, ...] = (),
    volume_cell_fields: tuple[str, ...] = DEFAULT_VOLUME_CELL_FIELDS,
    diagnostics: bool = True,
    diagnostics_mesh_scalars: bool = True,
    colliders: bool = True,
    dtype=np.float32,
    compression: str | None = "gzip",
    compression_level: int = 4,
) -> MultiSink:
    """Build the sink for a ParaView-ready run directory.

    ``dtype`` defaults to float32 even for a float64 solve. The solver needs the width -- the
    IPC barrier resolves gaps orders of magnitude below the coordinate scale -- but nothing
    you *look at* does, and halving every frame is the cheapest size win available.
    """
    directory = Path(directory)
    sinks = [
        XdmfTrajectorySink(
            directory,
            surface=surface,
            volume=volume,
            surface_stride=surface_stride,
            volume_stride=volume_stride,
            surface_point_fields=surface_point_fields,
            volume_point_fields=volume_point_fields,
            volume_cell_fields=volume_cell_fields,
            dtype=dtype,
            compression=compression,
            compression_level=compression_level,
        )
    ]
    if colliders:
        sinks.append(ColliderSink(directory / "colliders.vtp"))
    if diagnostics:
        sinks.append(
            DiagnosticsCsvSink(
                directory / "diagnostics.csv",
                include_mesh_scalars=diagnostics_mesh_scalars,
            )
        )
    return MultiSink(*sinks)
