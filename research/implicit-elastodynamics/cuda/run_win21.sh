#!/bin/bash
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build5 DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_STUDY_STEPS=21
for r in 16 32 64; do
  echo START win21_gy$r $(date +%H:%M)
  if timeout 14400 ../src/.venv/bin/python drop_gpu.py --scene gyroid --res $r --out win21_gy$r.jsonl > win21_gy$r.log 2>&1; then echo RUN_OK win21_gy$r $(date +%H:%M); else echo RUN_FAIL win21_gy$r $(date +%H:%M); fi
done
echo DONE $(date +%H:%M)
