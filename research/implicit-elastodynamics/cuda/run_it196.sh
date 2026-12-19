#!/bin/bash
# iteration 196: exact elastic Hessian in the Newton products (DIFF_VBD_IMPLICIT_EXACT_HESS=1) against the projected
# default: a traced hybrid run at 1/32, then device runs (warm-up, two interleaved passes) on gyroid 1/32, 1/16, bowl 32
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
export DIFF_VBD_IMPLICIT_TRACE=1
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(apps)"; }
idle() {
  local said=0
  while true; do
    if [ "$(apps)" -eq 0 ] && awk '{exit !($1 < 2.5)}' /proc/loadavg; then return; fi
    [ $said -eq 0 ] && echo "WAIT $1 $(date +%H:%M) load $(cut -d' ' -f1 /proc/loadavg) gpu_apps $(apps)" && said=1
    sleep 30
  done
}
run() {  # name exact scene res steps [extra env]
  idle $1
  host $1
  if env $6 DIFF_VBD_IMPLICIT_EXACT_HESS=$2 DIFF_VBD_STUDY_STEPS=$5 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build15 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $3 --res $4 --out $1.jsonl > $1.log 2>&1; then echo RUN_OK $1 $(date +%H:%M); else echo RUN_FAIL $1 $(date +%H:%M); fi
}
run t196_gy32_exact 1 gyroid 32 21 DIFF_VBD_IMPLICIT_DEVICE_STEP=0
for x in 0 1; do
  run c196_warm_x${x}_gy32 $x gyroid 32 21
  run c196_warm_x${x}_gy16 $x gyroid 16 21
  run c196_warm_x${x}_bowl32 $x bowl 32 60
done
for rep in 1 2; do
  for x in 0 1; do
    run c196_x${x}_gy32_$rep $x gyroid 32 21
    run c196_x${x}_bowl32_$rep $x bowl 32 60
    run c196_x${x}_gy16_$rep $x gyroid 16 21
  done
done
echo DONE35 $(date +%H:%M)
