#!/bin/bash
# iteration 213: grid-wide panel Cholesky (DIFF_VBD_PCHOL_GPANEL=1) against the one-block panel: device traces of solve
# calls 11-13 (steps 10-12), gyroid h = 1/32, command buffers off; linbox01, tri_build24 (defaults otherwise)
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build24
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
export DIFF_VBD_IMPLICIT_TRACE=1 XLA_FLAGS=--xla_gpu_enable_command_buffer=
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"; }
for e in d g; do
  host p213_$e
  rm -rf p213_$e
  if [ $e = g ]; then X=DIFF_VBD_PCHOL_GPANEL=1; else X=DIFF_VBD_NOOP=1; fi
  if env $X DIFF_VBD_JAX_PROFILE=11,13,p213_$e timeout 3600 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res 32 --out p213_$e.jsonl > p213_$e.log 2>&1; then echo RUN_OK p213_$e $(date +%H:%M); else echo RUN_FAIL p213_$e $(date +%H:%M); fi
done
echo DONE213P $(date +%H:%M)
