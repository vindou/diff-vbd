#!/bin/bash
# iteration 185: blocking-sample trace of the h = 1/32 landing (steps 0-6) on the hybrid path (same algorithm as the device path)
until grep -q DONE13 ~/nedo-runs/suite/implicit/cuda/band.out; do sleep 20; done
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=../src5/src
export DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build11
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=7
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
echo "HOST $(date +%H:%M:%S) load $(cut -d " " -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
if DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_IMPLICIT_TRACE_BLOCK=1 timeout 7200 ../src/.venv/bin/python drop_gpu.py --compress 3 --scene gyroid --res 32 --out blk32.jsonl > blk32.log 2>&1; then echo RUN_OK land $(date +%H:%M); else echo RUN_FAIL land $(date +%H:%M); fi
echo DONE14 $(date +%H:%M)
