#!/bin/bash
# iteration 188: resume overflowed steps from the last iterate (default NEAR_MULT 10), each twice (second warm)
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=../src5/src
export DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build11
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
run() { v=$1; shift
  echo "HOST $v $(date +%H:%M:%S) load $(cut -d " " -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  if env "$@" DIFF_VBD_IMPLICIT_TRACE=1 timeout 7200 ../src/.venv/bin/python drop_gpu.py $ARGS --out c188_$v.jsonl > c188_$v.log 2>&1; then echo RUN_OK $v $(date +%H:%M); else echo RUN_FAIL $v $(date +%H:%M); fi; }
for rep in a b; do
  export ARGS="--device --compress 3 --scene gyroid --res 32"; run gy32$rep DIFF_VBD_STUDY_STEPS=21
  export ARGS="--device --compress 3 --scene gyroid --res 16"; run gy16$rep DIFF_VBD_STUDY_STEPS=21
  export ARGS="--device --compress 3 --scene bowl --res 32"; run bowl32$rep X=1
  export ARGS="--device --compress 3 --scene bowl --res 16"; run bowl16$rep X=1
done
export ARGS="--device --compress 3 --scene gyroid --res 16"; run gy16_noresume DIFF_VBD_STUDY_STEPS=21 DIFF_VBD_IMPLICIT_RESUME=0
export ARGS="--device --compress 3 --scene bowl --res 16"; run bowl16_noresume DIFF_VBD_IMPLICIT_RESUME=0
echo DONE23 $(date +%H:%M)
