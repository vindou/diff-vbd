#!/usr/bin/env bash
# Build the newton_mk CUDA libraries for this machine's GPU and run the solver's GPU tests.
#
#   tools/newton_mk_gpu_check.sh [extra pytest arguments]
#
# Run it on a machine with an NVIDIA GPU, nvcc matching the installed JAX CUDA plugin, and the
# project's environment (.venv, or PYTHON=...). The CPU test suite skips these tests, so this is the only thing that
# exercises the solver: run it after any change under src/diff_vbd/solver/newton_mk/.
#
# Environment:
#   DIFF_VBD_NEWTON_MK_BUILD   where the libraries go (default: ~/.cache/diff_vbd/newton_mk/<hash>)
#   NVCC                       compiler to use instead of the one the build finds
#   PYTHON                     interpreter to use instead of .venv/bin/python
#   XLA_PYTHON_CLIENT_MEM_FRACTION   share of GPU memory JAX may take (default here: 0.3)
set -euo pipefail
cd "$(dirname "$0")/.."
# The interpreter of the project's environment as it is: nothing is installed or re-synced here
# (the environment needs the cuda and dev extras: uv sync --extra cuda --extra dev).
PY="${PYTHON:-}"
if [ -z "$PY" ]; then if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi; fi
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.3}"
"$PY" -m diff_vbd.solver.newton_mk.build ${NVCC:+--nvcc "$NVCC"}
"$PY" -m pytest tests/test_newton_mk_config.py tests/test_newton_mk.py -m "cuda or not cuda" -q -rs "$@"
