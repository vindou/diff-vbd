#!/bin/bash
# iteration 187: intermediate near bands, gyroid 1/32 (steps 0-20) and bowl 32 (60 steps), each twice (second warm)
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=../src5/src
export DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build11
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
run() { v=$1; shift
  echo "HOST $v $(date +%H:%M:%S) load $(cut -d " " -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  if env "$@" DIFF_VBD_IMPLICIT_TRACE=1 timeout 7200 ../src/.venv/bin/python drop_gpu.py $ARGS --out c187_$v.jsonl > c187_$v.log 2>&1; then echo RUN_OK $v $(date +%H:%M); else echo RUN_FAIL $v $(date +%H:%M); fi; }
for band in 10 30 2 100; do
  for rep in a b; do
    export ARGS="--device --compress 3 --scene gyroid --res 32"; run gy32_n${band}$rep DIFF_VBD_STUDY_STEPS=21 DIFF_VBD_IMPLICIT_NEAR_MULT=$band
  done
done
for band in 10 30; do
  for rep in a b; do
    export ARGS="--device --compress 3 --scene bowl --res 32"; run bowl32_n${band}$rep DIFF_VBD_IMPLICIT_NEAR_MULT=$band
  done
done
echo DONE22 $(date +%H:%M)
