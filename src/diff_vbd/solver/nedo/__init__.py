"""Neural Deformable Optimizer (NeDO): a learned iterative solver for implicit Euler.

Needs Equinox (``pip install 'diff-vbd[train]'``); the rest of the package does not.
"""

from diff_vbd.solver.nedo.graph import MeshGraph, build_mesh_graph
from diff_vbd.solver.nedo.network import (
    DEFAULT_HISTORY_LENGTH,
    DEFAULT_WIDTH,
    NedoNetwork,
    feature_size,
    parameter_count,
)
from diff_vbd.solver.nedo.solver import (
    DescentDirection,
    IterationInfo,
    NedoCarry,
    NedoOptions,
    NedoSolver,
    adaptive_initial_guess,
    build_features,
    detect_contact_set,
    force_scale,
    initial_carry,
    nedo_iteration,
    propose_update,
)

__all__ = [
    "DEFAULT_HISTORY_LENGTH",
    "DEFAULT_WIDTH",
    "DescentDirection",
    "IterationInfo",
    "MeshGraph",
    "NedoCarry",
    "NedoNetwork",
    "NedoOptions",
    "NedoSolver",
    "adaptive_initial_guess",
    "build_features",
    "build_mesh_graph",
    "detect_contact_set",
    "feature_size",
    "force_scale",
    "initial_carry",
    "nedo_iteration",
    "parameter_count",
    "propose_update",
]
