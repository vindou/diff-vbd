#!/bin/bash
# iteration 190b: warm-started active-set pruning (DIFF_VBD_IMPLICIT_PRUNE_WARM=1) against the default;
# gyroid steps 0-20 at 1/32 and 1/16, bowl res 32 and 16 (60 steps), each twice ("b" with the compile cache warm)
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
export DIFF_VBD_IMPLICIT_TRACE=1
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) gpu_util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)"; }
run() {  # name warm scene res steps
  host $1
  if DIFF_VBD_IMPLICIT_PRUNE_WARM=$2 DIFF_VBD_STUDY_STEPS=$5 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build11 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $3 --res $4 --out $1.jsonl > $1.log 2>&1; then echo RUN_OK $1 $(date +%H:%M); else echo RUN_FAIL $1 $(date +%H:%M); fi
}
for rep in a b; do
  run c190w_gy32$rep 1 gyroid 32 21
  run c190w_gy16$rep 1 gyroid 16 21
  run c190w_bowl32$rep 1 bowl 32 60
  run c190w_bowl16$rep 1 bowl 16 60
done
run c190d_bowl32 0 bowl 32 60
run c190d_bowl16 0 bowl 16 60
echo DONE27 $(date +%H:%M)
