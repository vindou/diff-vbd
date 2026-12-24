"""The per-timestep record of ``final.md`` §13.1 and the termination categories of §2.3.

Every record carries every field. A quantity an adapter cannot supply is ``None`` (JSON ``null``),
never zero.
"""

from __future__ import annotations

TIMESTEP_FIELDS = (
    "run_id", "scene_id", "solver_id", "repetition", "step", "simulation_time", "status",
    "wall_time_ms", "gpu_time_ms", "setup_time_ms", "detection_time_ms", "assembly_time_ms",
    "coarse_rebuild_time_ms", "pcg_time_ms", "line_search_time_ms", "update_time_ms",
    "newton_iterations", "pcg_iterations", "line_search_iterations", "coarse_dimension", "coarse_rebuilt",
    "initial_energy", "final_energy", "absolute_residual", "relative_residual", "stop_threshold", "minimum_curvature",
    "candidate_pairs", "active_contacts", "minimum_separation", "intersection_count", "minimum_jacobian",
    "inverted_tet_count", "peak_gpu_memory_bytes",
)

#: Termination categories. ``inactive``: the step took no Newton pass (it started converged).
STATUSES = (
    "converged",            # the requested relative tolerance was met
    "converged_absolute",   # the declared absolute tolerance was met
    "roundoff_floor",       # left through the stall exit on the line search's rounding floor; residual unbounded
    "line_search_stall",    # stalled above the tolerance, not at the rounding floor
    "pcg_failure",
    "negative_curvature",
    "newton_limit",         # the pass budget ran out above the tolerance
    "contact_buffer_overflow",
    "invalid_geometry",
    "inactive",
    "not_reported",         # the solver (an external baseline) does not say why its step ended
    "error",                # anything else; the record's ``error`` field has the message
)

#: Statuses that count as a successful step for timing to tolerance. ``roundoff_floor`` is not one
#: (§2.3: it must not automatically count as successful for differentiation either).
SUCCESS = ("converged", "converged_absolute", "inactive")
#: Neither a success nor a failure: counted apart in the summaries.
UNKNOWN = ("not_reported",)


def timestep(**values) -> dict:
    unknown = set(values) - set(TIMESTEP_FIELDS) - {"error"}
    if unknown:
        raise KeyError(f"not a timestep field: {sorted(unknown)}")
    if values.get("status") not in STATUSES:
        raise ValueError(f"status {values.get('status')!r} is not one of {STATUSES}")
    record = {name: None for name in TIMESTEP_FIELDS}
    record.update(values)
    return record
