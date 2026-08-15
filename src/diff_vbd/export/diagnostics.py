"""Per-frame scalar diagnostics as a flat CSV.

These are the quantities that answer "why did this run look wrong", and they are deliberately
*not* in the XDMF. XDMF field data does not survive a meshio round-trip, ParaView's plotting
of it is awkward, and a scalar-against-time series is something you want in matplotlib or a
spreadsheet thirty seconds after the run -- not something you want to open a 3D viewer for.

The file is line-buffered. When a run dies at step 37 the geometry is usually not what tells
you why: ``min_toi`` collapsing towards zero over the preceding ten steps is, and that is
worth nothing if it is sitting in an unflushed buffer when the exception propagates.

``include_mesh_scalars`` costs one deformation gradient pass per frame -- negligible beside a
solve, and it buys the minimum Jacobian, which is the only thing that will ever tell you an
element inverted. Stable Neo-Hookean is finite and smooth through inversion by construction,
so an inverted mesh raises nothing and keeps running.
"""

from __future__ import annotations

import csv
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from diff_vbd.export.fields import (
    deformation_gradients,
    energy_densities,
    rest_volumes,
    to_numpy,
)
from diff_vbd.export.sink import FrameDiagnostics
from diff_vbd.model import SimulationProblem, SimulationState

_BASE_COLUMNS = (
    "step",
    "time",
    "min_toi",
    "active_pairs",
    "detection_band",
    "max_travel",
)
_MESH_COLUMNS = ("min_jacobian", "inverted_tets", "max_speed", "elastic_energy")


class DiagnosticsCsvSink:
    """Append one row of scalars per frame to a CSV."""

    def __init__(
        self,
        path: str | Path,
        *,
        include_mesh_scalars: bool = True,
        stride: int = 1,
    ):
        if stride < 1:
            raise ValueError("stride must be >= 1")
        self.path = Path(path)
        self._include_mesh_scalars = include_mesh_scalars
        self._stride = stride
        self._handle = None
        self._writer = None

    def open(self, problem: SimulationProblem, state: SimulationState) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # buffering=1 is line buffering, which is the entire point of this file.
        self._handle = open(self.path, "w", newline="", buffering=1)
        self._writer = csv.writer(self._handle)
        columns = list(_BASE_COLUMNS)
        if self._include_mesh_scalars:
            columns.extend(_MESH_COLUMNS)
        self._writer.writerow(columns)

    def write_frame(
        self,
        problem: SimulationProblem,
        state: SimulationState,
        diagnostics: FrameDiagnostics,
    ) -> None:
        if self._writer is None:
            raise RuntimeError("write_frame() before open()")
        if diagnostics.step_index % self._stride:
            return

        row = [
            diagnostics.step_index,
            f"{diagnostics.time:.10g}",
            f"{diagnostics.min_toi:.6g}",
            diagnostics.active_pairs,
            f"{diagnostics.detection_band:.6g}",
            f"{diagnostics.max_travel:.6g}",
        ]
        if self._include_mesh_scalars:
            row.extend(self._mesh_scalars(problem, state))
        self._writer.writerow(row)

    def _mesh_scalars(
        self, problem: SimulationProblem, state: SimulationState
    ) -> list[str]:
        gradients = deformation_gradients(
            problem.mesh.rest_positions, state.position, problem.mesh.tets
        )
        jacobians = to_numpy(jnp.linalg.det(gradients))
        densities = energy_densities(problem.material, gradients)
        volumes = rest_volumes(problem.mesh.rest_positions, problem.mesh.tets)
        speeds = np.linalg.norm(to_numpy(state.velocity), axis=-1)
        return [
            f"{float(jacobians.min()):.6g}",
            int((jacobians <= 0.0).sum()),
            f"{float(speeds.max(initial=0.0)):.6g}",
            f"{float(to_numpy(jnp.sum(densities * volumes))):.8g}",
        ]

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            self._writer = None
