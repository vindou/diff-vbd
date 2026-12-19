#!/bin/bash
# iteration 193 on linbox01 (2026-12-19, user: use linbox01 while it stays idle): iterations 192-193 re-timed
# interleaved with one build (tri_build14), newton_mk re-timed on the same host; each run started only on an idle GPU
# (no compute apps, 1-min load < 2.5): v191 = OLDPANEL + FULLPROJ (iteration 191 kernels), v192 = register panel,
# v193 = projected PCG without the redundant inner projection, vboth = both; gyroid 1/32 and 1/16 (steps 0-20), bowl 32
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
export DIFF_VBD_IMPLICIT_TRACE=1
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(apps) gpu_util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)"; }
idle() {
  local said=0
  while true; do
    if [ "$(apps)" -eq 0 ] && awk '{exit !($1 < 2.5)}' /proc/loadavg; then return; fi
    [ $said -eq 0 ] && echo "WAIT $1 $(date +%H:%M) load $(cut -d' ' -f1 /proc/loadavg) gpu_apps $(apps)" && said=1
    sleep 30
  done
}
run() {  # name variant scene res steps
  idle $1
  host $1
  local env=""
  case $2 in
    v191) env="DIFF_VBD_PCHOL_OLDPANEL=1 DIFF_VBD_PCGP_FULLPROJ=1" ;;
    v192) env="DIFF_VBD_PCGP_FULLPROJ=1" ;;
    v193) env="DIFF_VBD_PCHOL_OLDPANEL=1" ;;
    vboth) env="" ;;
  esac
  if env $env DIFF_VBD_STUDY_STEPS=$5 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build14 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $3 --res $4 --out $1.jsonl > $1.log 2>&1; then echo RUN_OK $1 $(date +%H:%M); else echo RUN_FAIL $1 $(date +%H:%M); fi
}
mk() {  # name
  idle $1
  host $1
  if (cd ../p2 && DIFF_VBD_STUDY_STEPS=21 DIFF_VBD_NEWTON_MK_BUILD=$HOME/nedo-runs/suite/implicit/newton_mk_build timeout 7200 $HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python contact_study.py --scene gyroid --kind newton_mk --res 16 24 32 48 64 --out ../cuda/$1.jsonl > ../cuda/$1.log 2>&1); then echo RUN_OK $1 $(date +%H:%M); else echo RUN_FAIL $1 $(date +%H:%M); fi
}
# warm-up: fills this host's compile cache (discarded)
run c193_warm_gy32 vboth gyroid 32 21
run c193_warm_bowl32 vboth bowl 32 60
run c193_warm_gy16 vboth gyroid 16 21
for rep in 1 2; do
  mk c193_mk_$rep
  for v in v191 v192 v193 vboth; do
    run c193_${v}_gy32_$rep $v gyroid 32 21
    run c193_${v}_bowl32_$rep $v bowl 32 60
    run c193_${v}_gy16_$rep $v gyroid 16 21
  done
done
echo DONE32 $(date +%H:%M)
