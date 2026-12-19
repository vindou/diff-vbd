#!/bin/bash
# iteration 215: where the landing steps (5-7, solve calls 6-8) spend their time with tri_build25 defaults: device trace + per-Newton-iteration trace;
# gyroid h = 1/32, command buffers off; linbox01, tri_build25 (defaults)
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build25
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
export DIFF_VBD_IMPLICIT_TRACE=1 XLA_FLAGS=--xla_gpu_enable_command_buffer=
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"; }
for e in d; do
  host p215_$e
  rm -rf p215_$e
  if [ $e = g ]; then X=DIFF_VBD_PCHOL_GPANEL=1; else X=DIFF_VBD_NOOP=1; fi
  if env $X DIFF_VBD_IMPLICIT_TRACE_ITER=1 DIFF_VBD_JAX_PROFILE=6,8,p215_$e timeout 3600 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res 32 --out p215_$e.jsonl > p215_$e.log 2>&1; then echo RUN_OK p215_$e $(date +%H:%M); else echo RUN_FAIL p215_$e $(date +%H:%M); fi
done
echo DONE215P $(date +%H:%M)
