"""Polishing a quasi-static solve to the exact discrete equilibrium.

The implementation lives in ``diff_vbd.solver.static``, where ``solve_static`` wraps it
with the VBD warm start. It is re-exported here because the convergence studies in this
package are why it exists, and they import it from here.
"""

from diff_vbd.solver.static import (
    PolishedEquilibrium,
    polish_problem,
    polish_to_equilibrium,
    solve_static,
)

__all__ = [
    "PolishedEquilibrium",
    "polish_problem",
    "polish_to_equilibrium",
    "solve_static",
]
