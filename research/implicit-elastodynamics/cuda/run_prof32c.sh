#!/bin/bash
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=8 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build11
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
if XLA_FLAGS=--xla_gpu_enable_command_buffer= DIFF_VBD_PCHOL_PROFILE=1 DIFF_VBD_IMPLICIT_WARM=0 DIFF_VBD_IMPLICIT_TRACE=1 timeout 3600 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res 32 --out prof32c.jsonl > prof32c.log 2>&1; then echo RUN_OK prof32c; else echo RUN_FAIL prof32c; fi
