"""The solver interface, and the proof that extracting it changed nothing.

``solver/stepping.py`` was carved out of ``vbd.py`` so a second solver could share the
timestep scaffolding. The golden files in ``tests/golden`` were written by the solver
*before* that move; they are what makes "pure refactor" a tested claim.
"""

import pathlib
import unittest

import jax
import numpy as np

from _meshes import block_on_plane_problem, cantilever_problem
from diff_vbd import initial_state, simulate
from diff_vbd.solver import stepping, vbd

GOLDEN = pathlib.Path(__file__).resolve().parent / "golden"


def setUpModule():
    # See test_potential.setUpModule: the CLI tests can leave the process in float32.
    jax.config.update("jax_enable_x64", True)


class VbdGoldenTests(unittest.TestCase):
    """On the machine that wrote the files (macOS, CPU) the match is exact, bit for
    bit, and that is the evidence the extraction was a pure refactor. The tolerance is
    for everywhere else: Linux on a GPU differs by ~2e-9 on the cantilever, because the
    line search's argmin amplifies last-bit differences in the arithmetic."""

    def _check(self, name, build, **simulate_kwargs):
        golden = np.load(GOLDEN / f"vbd_{name}.npy")
        problem = build()
        _, history = simulate(
            problem,
            initial_state(problem),
            golden.shape[0],
            show_progress=False,
            **simulate_kwargs,
        )
        np.testing.assert_allclose(
            np.asarray(history.position), golden, rtol=0.0, atol=1.0e-7
        )

    def test_cantilever_matches_the_pre_refactor_trajectory(self):
        self._check("cantilever", cantilever_problem)

    def test_contact_matches_the_pre_refactor_trajectory(self):
        self._check("block_on_plane", block_on_plane_problem)

    def test_an_explicit_vbd_solver_is_the_default(self):
        self._check("cantilever", cantilever_problem, solver=vbd.VbdSolver())


class SolverInterfaceTests(unittest.TestCase):
    def test_vbd_names_are_the_stepping_objects(self):
        """``vbd.<name>`` must stay the same object, not a copy: callers and patches
        that reach the scaffolding through ``vbd`` have to hit the real thing."""
        for name in (
            "simulate",
            "redetect_contacts",
            "predict_inertial_target",
            "update_velocity",
            "_audit_step",
        ):
            self.assertIs(getattr(vbd, name), getattr(stepping, name), name)

    def test_simulate_threads_the_carry_through_every_step(self):
        problem = cantilever_problem()
        seen = []

        class Counting:
            def init_carry(self, problem, state):
                return 0

            def step(self, problem, state, carry):
                seen.append(carry)
                result = vbd.VbdSolver().step(problem, state, None)
                return stepping.StepResult(
                    result.problem, result.state, carry + 1, result.min_toi
                )

        simulate(
            problem, initial_state(problem), 3, show_progress=False, solver=Counting()
        )
        self.assertEqual(seen, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
