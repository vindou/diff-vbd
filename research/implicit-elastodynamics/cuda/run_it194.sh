#!/bin/bash
# iteration 194: per-Newton-iteration trace of the gyroid window (hybrid path, DIFF_VBD_IMPLICIT_DEVICE_STEP=0,
# same direction kernels), to see why post-landing steps take 16-20 Newton iterations; linbox01, tri_build15
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
export DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_IMPLICIT_DEVICE_STEP=0
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(apps)"; }
for r in 32 16; do
  host t194_gy$r
  if PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build15 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res $r --out t194_gy$r.jsonl > t194_gy$r.log 2>&1; then echo RUN_OK t194_gy$r $(date +%H:%M); else echo RUN_FAIL t194_gy$r $(date +%H:%M); fi
done
echo DONE33 $(date +%H:%M)
