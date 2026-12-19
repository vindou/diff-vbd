#!/bin/bash
# iteration 183: build the blocked tri_pchol (tri_build9), check it against eigh and the single-block kernel
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=4 PYTHONPATH=../src5/src
NVCC=~/nedo-runs/suite/implicit/src/.venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc
if ../src/.venv/bin/python -m diff_vbd.solver.implicit.gpu --nvcc $NVCC --out ~/nedo-runs/suite/implicit/tri_build9 > build9.log 2>&1; then echo BUILD_OK; else echo BUILD_FAIL; tail -20 build8.log; exit 1; fi
export DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build9
rm -f pchol2.jsonl
if timeout 1800 ../src/.venv/bin/python check_pchol2.py > pchol2_blocked.log 2>&1; then echo RUN_OK blocked; else echo RUN_FAIL blocked; fi
if DIFF_VBD_PCHOL_SINGLE=1 timeout 1800 ../src/.venv/bin/python check_pchol2.py > pchol2_single.log 2>&1; then echo RUN_OK single; else echo RUN_FAIL single; fi
echo DONE5
