#!/bin/bash
# iteration 185: working-set add band / add rounds sweep, device p = 3, h = 1/32 and 1/16, steps 0-20
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=../src5/src
export DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build11
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
for spec in b8r16:8:16:32 binfr16:1e30:16:32 b2r48:2:48:32 binfr48:1e30:48:32; do
  IFS=: read v band rounds r <<< "$spec"
  echo "HOST $v $(date +%H:%M:%S) load $(cut -d " " -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  if DIFF_VBD_IMPLICIT_ADD_BAND=$band DIFF_VBD_IMPLICIT_ADD_ROUNDS=$rounds DIFF_VBD_IMPLICIT_TRACE=1 timeout 3600 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res $r --out wn_$v.jsonl > wn_$v.log 2>&1; then echo RUN_OK $v $(date +%H:%M); else echo RUN_FAIL $v $(date +%H:%M); fi
done
echo DONE13 $(date +%H:%M)
