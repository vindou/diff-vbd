#!/bin/bash
# iteration 183: tri_build10 (tri_pchol_l), the lib route against eigh, then the device 1/32 and 1/16 window runs
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=4 PYTHONPATH=../src5/src
NVCC=~/nedo-runs/suite/implicit/src/.venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc
export DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build10
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
for spec in bwarm32:32 bwarm16:16 b32a:32 b32b:32 b16a:16 b16b:16; do
  v=${spec%%:*}; r=${spec##*:}
  echo "HOST $v $(date +%H:%M:%S) load $(cut -d " " -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  if DIFF_VBD_IMPLICIT_TRACE=1 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res $r --out wb_$v.jsonl > wb_$v.log 2>&1; then echo RUN_OK $v $(date +%H:%M); else echo RUN_FAIL $v $(date +%H:%M); fi
done
echo DONE7 $(date +%H:%M)
