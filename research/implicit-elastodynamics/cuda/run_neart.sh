#!/bin/bash
# iteration 185: near-band timing pairs, compile cache warm for 100 (second runs warm for 1000), device p = 3, h = 1/32 and 1/16, steps 0-20
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=../src5/src
export DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build11
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
for spec in n100a:100:32 n100b:100:32 n100c16a:100:16 n100c16b:100:16 n1000a:1000:32 n1000b:1000:32 n1000c16a:1000:16 n1000c16b:1000:16; do
  IFS=: read v frac r <<< "$spec"
  echo "HOST $v $(date +%H:%M:%S) load $(cut -d " " -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  if DIFF_VBD_IMPLICIT_NEAR_MULT=$frac timeout 3600 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res $r --out wnt_$v.jsonl > wnt_$v.log 2>&1; then echo RUN_OK $v $(date +%H:%M); else echo RUN_FAIL $v $(date +%H:%M); fi
done
echo DONE18 $(date +%H:%M)
