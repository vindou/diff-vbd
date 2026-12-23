#!/bin/bash
# iteration 231: device traces of step 6 (solve call 7) and steps 14-15 (calls 15-16), V-cycle l against default d;
# gyroid h = 1/32, command buffers off; linbox01, tri_build25
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build25
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
export DIFF_VBD_IMPLICIT_TRACE=1 XLA_FLAGS=--xla_gpu_enable_command_buffer=
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(apps)"; }
for e in l d; do
  for w in 7,7 15,16; do
    name=p231_${e}_${w/,/_}
    host $name; rm -rf $name
    if [ $e = l ]; then X="DIFF_VBD_IMPLICIT_MG=1 DIFF_VBD_IMPLICIT_RESTORE=1 DIFF_VBD_IMPLICIT_MG_LAG=1"; else X=DIFF_VBD_NOOP=1; fi
    if env $X DIFF_VBD_JAX_PROFILE=$w,$name timeout 3600 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res 32 --out $name.jsonl > $name.log 2>&1; then echo RUN_OK $name $(date +%H:%M); else echo RUN_FAIL $name $(date +%H:%M); fi
  done
done
echo DONE231P $(date +%H:%M)
