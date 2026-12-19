#!/bin/bash
# iteration 186: bisect the device-path illegal address on the bowl (sphere collider)
until grep -q DONE19 ~/nedo-runs/suite/implicit/cuda/it186.out; do sleep 20; done
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=../src5/src
export DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build11
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=8
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
run() { v=$1; shift
  echo "HOST $v $(date +%H:%M:%S) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  if env "$@" DIFF_VBD_IMPLICIT_TRACE=1 timeout 3600 ../src/.venv/bin/python drop_gpu.py $ARGS --out dbg_$v.jsonl > dbg_$v.log 2>&1; then echo RUN_OK $v $(date +%H:%M); else echo RUN_FAIL $v $(date +%H:%M); fi; }
export ARGS="--device --compress 3 --scene bowl --res 4"; run bowl4 X=1
export ARGS="--device --compress 3 --scene bowl --res 16"; run bowl16_single DIFF_VBD_PCHOL_SINGLE=1
export ARGS="--device --compress 3 --scene bowl --res 16"; run bowl16_nopchol DIFF_VBD_IMPLICIT_PCHOL=0
export ARGS="--device --compress 3 --scene bowl --res 16"; run bowl16_sync CUDA_LAUNCH_BLOCKING=1
echo DONE20 $(date +%H:%M)
