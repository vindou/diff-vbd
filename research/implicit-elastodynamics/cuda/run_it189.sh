#!/bin/bash
# iteration 189: steps 0-20 window, same-session equal-accuracy timings on an idle linbox03 GPU:
# trilinear device p = 3 (iteration 188 code, NEAR_MULT 10, compile cache warm) and newton_mk tets
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) gpu_util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)"; }
for rep in 1 2; do
  for r in 16 32; do
    host tri_${r}_$rep
    if PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build11 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res $r --out w189_tri_${r}_$rep.jsonl > w189_tri_${r}_$rep.log 2>&1; then echo RUN_OK tri_${r}_$rep $(date +%H:%M); else echo RUN_FAIL tri_${r}_$rep $(date +%H:%M); fi
  done
  host mk_$rep
  if (cd ../p2 && timeout 7200 $HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python contact_study.py --scene gyroid --kind newton_mk --res 16 24 32 48 64 --out ../cuda/w189_mk_$rep.jsonl > ../cuda/w189_mk_$rep.log 2>&1); then echo RUN_OK mk_$rep $(date +%H:%M); else echo RUN_FAIL mk_$rep $(date +%H:%M); fi
done
echo DONE25 $(date +%H:%M)
