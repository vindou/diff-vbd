"""The streaming export boundary.

A sink is handed one frame at a time and is expected to forget it. That is the whole point:
the alternative -- accumulate every state and write at the end -- costs ``num_steps`` times
the state on the device, which at a million vertices and a thousand frames is roughly 24 GB
of positions and velocities that exist only to be written out once.

It also decides what a *crashed* run leaves behind. ``_audit_step`` raising mid-run is normal
operating behaviour in this solver, not an exceptional case: a collapsing time of impact is a
hard error by design. So ``close()`` is called from a ``finally``, and the run that failed at
step 37 leaves 36 readable frames plus the diagnostics that explain why it stopped. That run
is precisely the one worth looking at, and it is the one a write-at-the-end exporter loses.

Sinks are told the problem on every frame rather than only at ``open()`` because the contact
layer rebuilds ``problem.contact.state`` each step -- the active pair set for *this* frame is
reachable only through the problem the step actually ran with.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from diff_vbd.model import SimulationProblem, SimulationState


@dataclass(frozen=True)
class FrameDiagnostics:
    """Per-frame scalars the solver already knows, which otherwise die in the step loop.

    Deliberately limited to quantities that are free at the point of capture. ``min_toi`` is
    returned by the sweep and then discarded; ``max_travel`` costs one norm over the position
    delta. Anything needing a fresh pass over the mesh (the minimum Jacobian, say) belongs to
    whichever sink actually wants it, so a run that does not ask for it does not pay.
    """

    step_index: int
    time: float
    min_toi: float
    active_pairs: int
    detection_band: float
    max_travel: float


@runtime_checkable
class TrajectorySink(Protocol):
    """Receives a trajectory one frame at a time.

    ``close()`` must be safe to call after a partial run, and safe to call twice -- the
    ``finally`` in ``simulate`` cannot know how far the run got.
    """

    def open(self, problem: SimulationProblem, state: SimulationState) -> None:
        """Write whatever is static: topology, rest state, boundary conditions, colliders."""

    def write_frame(
        self,
        problem: SimulationProblem,
        state: SimulationState,
        diagnostics: FrameDiagnostics,
    ) -> None: ...

    def close(self) -> None:
        """Finalise. Called from a ``finally``, so it runs on the failure path too."""


class MultiSink:
    """Fan one trajectory out to several sinks.

    ``close()`` closes every child even if one of them raises, because the common case for a
    sink failing to close is a full disk -- and the diagnostics CSV, which is the smallest
    file and the most useful one, should not be lost to the geometry writer failing first.
    """

    def __init__(self, *sinks: TrajectorySink):
        self._sinks = tuple(sinks)

    def open(self, problem: SimulationProblem, state: SimulationState) -> None:
        for sink in self._sinks:
            sink.open(problem, state)

    def write_frame(
        self,
        problem: SimulationProblem,
        state: SimulationState,
        diagnostics: FrameDiagnostics,
    ) -> None:
        for sink in self._sinks:
            sink.write_frame(problem, state, diagnostics)

    def close(self) -> None:
        errors = []
        for sink in self._sinks:
            try:
                sink.close()
            except Exception as error:  # noqa: BLE001 -- re-raised below, after the rest close
                errors.append(error)
        if errors:
            raise errors[0]
