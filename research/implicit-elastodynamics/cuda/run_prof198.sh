#!/bin/bash
# iteration 198: where a post-landing step's time goes at h = 1/32 (gyroid, defaults since iterations 196-197: exact Hessian, one assembly; warm cache):
# (1) DIFF_VBD_PCHOL_PROFILE per-call tri_pchol timings over steps 0-20;
# (2) a JAX device trace of solve calls 11-13 (steps 10-12), command buffers off
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build16
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
export DIFF_VBD_IMPLICIT_TRACE=1 XLA_FLAGS=--xla_gpu_enable_command_buffer=
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) gpu_util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)"; }
host p198a
if DIFF_VBD_PCHOL_PROFILE=1 timeout 3600 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res 32 --out p198a.jsonl > p198a.log 2>&1; then echo RUN_OK p198a $(date +%H:%M); else echo RUN_FAIL p198a $(date +%H:%M); fi
host p198b
rm -rf p198b_trace
if DIFF_VBD_JAX_PROFILE=11,13,p198b_trace timeout 3600 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res 32 --out p198b.jsonl > p198b.log 2>&1; then echo RUN_OK p198b $(date +%H:%M); else echo RUN_FAIL p198b $(date +%H:%M); fi
echo DONE198 $(date +%H:%M)
