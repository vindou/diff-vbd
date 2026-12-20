"""Experimental: projected Newton-Krylov with the whole step in one CUDA kernel (``solver.type: newton_mk``).

Opt-in. VBD remains the default solver and does not import this package. Only the options are
imported here; the solver, its CUDA binding and the gradient load on first use, so that a config
naming this solver can be parsed on a machine without a GPU.
"""

from diff_vbd.solver.newton_mk.options import GRADIENT_TRUST_STOP_RATIO, NewtonMkOptions

__all__ = [
    "GRADIENT_TRUST_STOP_RATIO",
    "NewtonMkOptions",
    "NewtonMkSolver",
    "differentiable_step",
    "linearize_step",
    "tangent_step",
]


def __getattr__(name):
    if name == "NewtonMkSolver":
        from diff_vbd.solver.newton_mk.solver import NewtonMkSolver

        return NewtonMkSolver
    if name == "differentiable_step":
        from diff_vbd.solver.newton_mk.gradient import differentiable_step

        return differentiable_step
    if name in ("linearize_step", "tangent_step"):
        from diff_vbd.solver.newton_mk import tangent

        return getattr(tangent, name)
    raise AttributeError(name)
