#!/bin/bash
# iteration 182: warm-started working-set rounds (DIFF_VBD_IMPLICIT_WARM) against cold rounds, compile cache warm
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build7
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
for spec in w1warm32:1:32 w1warm16:1:16 w1_32a:1:32 w0_32a:0:32 w1_32b:1:32 w0_32b:0:32 w1_16a:1:16 w0_16a:0:16; do
  IFS=: read v w r <<< "$spec"
  echo "HOST $v warm $w res $r $(date +%H:%M:%S) load $(cut -d ' ' -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  if DIFF_VBD_IMPLICIT_WARM=$w DIFF_VBD_IMPLICIT_TRACE=1 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res $r --out ww_$v.jsonl > ww_$v.log 2>&1; then echo RUN_OK $v $(date +%H:%M); else echo RUN_FAIL $v $(date +%H:%M); fi
done
echo DONE4 $(date +%H:%M)
