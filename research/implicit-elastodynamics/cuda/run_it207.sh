#!/bin/bash
# iteration 207: band 10 (default), band 100, band 100 + DIFF_VBD_IMPLICIT_PRUNE_SLACK=10 (slack points dropped last
# evaluation start the pruning dead); warm-up, two interleaved passes; linbox01, tri_build16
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
run() {  # name scene res steps env...
  idle $1
  host $1
  local name=$1 scene=$2 res=$3 steps=$4; shift 4
  if env "$@" DIFF_VBD_STUDY_STEPS=$steps PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build16 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $scene --res $res --out $name.jsonl > $name.log 2>&1; then echo RUN_OK $name $(date +%H:%M); else echo RUN_FAIL $name $(date +%H:%M); fi
}
setting() {  # x -> env
  case $1 in
    b10) echo DIFF_VBD_IMPLICIT_NEAR_MULT=10 ;;
    b100) echo DIFF_VBD_IMPLICIT_NEAR_MULT=100 ;;
    b100s) echo DIFF_VBD_IMPLICIT_NEAR_MULT=100 DIFF_VBD_IMPLICIT_PRUNE_SLACK=10 ;;
  esac
}
for x in b10 b100 b100s; do
  run c207_warm_${x}_gy32 gyroid 32 21 $(setting $x)
  run c207_warm_${x}_gy16 gyroid 16 21 $(setting $x)
  run c207_warm_${x}_bowl32 bowl 32 60 $(setting $x)
done
for rep in 1 2; do
  for x in b10 b100 b100s; do
    run c207_${x}_gy32_$rep gyroid 32 21 $(setting $x)
    run c207_${x}_bowl32_$rep bowl 32 60 $(setting $x)
    run c207_${x}_gy16_$rep gyroid 16 21 $(setting $x)
  done
done
echo DONE207 $(date +%H:%M)
