#!/bin/bash
# iteration 195: inexact-Newton forcing exponent (DIFF_VBD_IMPLICIT_FORCING_POW: 0.5 default, 0.75, 1.0) on the device path;
# gyroid 1/32 and 1/16 (steps 0-20), bowl 32 (60 steps), interleaved, two passes; linbox01 idle-gated, tri_build15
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
run() {  # name pow scene res steps
  idle $1
  host $1
  if DIFF_VBD_IMPLICIT_FORCING_POW=$2 DIFF_VBD_STUDY_STEPS=$5 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build15 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $3 --res $4 --out $1.jsonl > $1.log 2>&1; then echo RUN_OK $1 $(date +%H:%M); else echo RUN_FAIL $1 $(date +%H:%M); fi
}
# warm-up (the forcing expression changed the HLO): one run per case and exponent, discarded
for p in 0.5 0.75 1.0; do
  run c195_warm_p${p}_gy32 $p gyroid 32 21
  run c195_warm_p${p}_gy16 $p gyroid 16 21
  run c195_warm_p${p}_bowl32 $p bowl 32 60
done
for rep in 1 2; do
  for p in 0.5 0.75 1.0; do
    run c195_p${p}_gy32_$rep $p gyroid 32 21
    run c195_p${p}_bowl32_$rep $p bowl 32 60
    run c195_p${p}_gy16_$rep $p gyroid 16 21
  done
done
echo DONE34 $(date +%H:%M)
