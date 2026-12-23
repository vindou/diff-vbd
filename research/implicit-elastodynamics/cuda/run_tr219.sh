#!/bin/bash
# iteration 219: per-direction-round trace (DIFF_VBD_IMPLICIT_TRACE_ROUNDS=1, with TRACE_ITER) of the gyroid h = 1/32
# window, steps 0-20; linbox01, tri_build25 defaults; counts pure-add rounds and the factorisations they would avoid
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build25
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
export DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_IMPLICIT_TRACE_ITER=1 DIFF_VBD_IMPLICIT_TRACE_ROUNDS=1
echo "HOST tr219 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
for sc in gyroid bowl; do
  if timeout 3600 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $sc --res 32 --out tr219_$sc.jsonl > tr219_$sc.log 2>&1; then echo RUN_OK tr219_$sc $(date +%H:%M); else echo RUN_FAIL tr219_$sc $(date +%H:%M); fi
done
echo DONE219T $(date +%H:%M)
