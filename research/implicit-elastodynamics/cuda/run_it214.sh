#!/bin/bash
# iteration 214: equal-accuracy ratio table after iterations 212-213 (warp projection, grid panel; defaults of tri_build25):
# device 1/32 and 1/16 interleaved with newton_mk 16-64 on the same idle linbox01 GPU; warm-up, three passes; tri_build25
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
  if env $6 DIFF_VBD_STUDY_STEPS=$5 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build25 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $3 --res $4 --out $1.jsonl > $1.log 2>&1; then echo RUN_OK $1 $(date +%H:%M); else echo RUN_FAIL $1 $(date +%H:%M); fi
}
mk() {  # name
  idle $1
  host $1
  if (cd ../p2 && DIFF_VBD_STUDY_STEPS=21 DIFF_VBD_NEWTON_MK_BUILD=$HOME/nedo-runs/suite/implicit/newton_mk_build timeout 7200 $HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python contact_study.py --scene gyroid --kind newton_mk --res 16 24 32 48 64 --out ../cuda/$1.jsonl > ../cuda/$1.log 2>&1); then echo RUN_OK $1 $(date +%H:%M); else echo RUN_FAIL $1 $(date +%H:%M); fi
}
run c214_warm_gy32 - gyroid 32 21
run c214_warm_gy16 - gyroid 16 21
for rep in 1 2 3; do
  run c214_gy32_$rep - gyroid 32 21
  run c214_gy16_$rep - gyroid 16 21
  mk c214_mk_$rep
done
echo DONE214 $(date +%H:%M)
