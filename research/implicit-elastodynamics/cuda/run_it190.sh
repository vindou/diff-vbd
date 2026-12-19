#!/bin/bash
# iteration 190: work counters per device step (DIFF_VBD_IMPLICIT_TRACE): direction rounds, redos, active-set
# factorisations, line-search evaluations; gyroid steps 0-20, trilinear device p = 3, 1/32 then 1/16, each twice
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
export DIFF_VBD_IMPLICIT_TRACE=1
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) gpu_util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)"; }
for r in 32 16; do
  for rep in a b; do
    host c190_gy${r}$rep
    if PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build11 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res $r --out c190_gy${r}$rep.jsonl > c190_gy${r}$rep.log 2>&1; then echo RUN_OK c190_gy${r}$rep $(date +%H:%M); else echo RUN_FAIL c190_gy${r}$rep $(date +%H:%M); fi
  done
done
echo DONE26 $(date +%H:%M)
