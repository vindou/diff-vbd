"""Regenerate the VBD golden trajectories. Run from the repo root:

    uv run python tests/golden/make_vbd_golden.py

Only do this deliberately: the files pin the VBD solver's output across refactors of the
stepping code, so regenerating them after a behaviour change erases the evidence.
"""

import pathlib
import sys

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from _meshes import block_on_plane_problem, cantilever_problem  # noqa: E402

from diff_vbd import initial_state, simulate  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
CASES = {"cantilever": (cantilever_problem, 4), "block_on_plane": (block_on_plane_problem, 4)}

if __name__ == "__main__":
    for name, (build, steps) in CASES.items():
        problem = build()
        _, history = simulate(problem, initial_state(problem), steps, show_progress=False)
        np.save(HERE / f"vbd_{name}.npy", np.asarray(history.position))
        print(name, np.asarray(history.position).shape)
