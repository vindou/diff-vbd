#!/bin/bash
# iteration 233: bench233 (three- vs four-level V-cycle), only once the GPU has had no compute apps for 3 minutes
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache
idle() { quiet=0; said=0; while [ $quiet -lt 180 ]; do n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); if [ "$n" = 0 ]; then quiet=$((quiet+15)); else [ $said = 1 ] || echo WAIT gpu_apps $n $(date +%H:%M); said=1; quiet=0; sleep 45; fi; sleep 15; done; [ $said = 0 ] || echo IDLE $(date +%H:%M); }
rm -f bench233.jsonl
for r in 32 16; do
  idle; echo HOST $r $(date +%H:%M:%S) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build25 timeout 3600 ../src/.venv/bin/python bench233.py $r >> bench233.jsonl 2>bench233_$r.err; then echo BENCH_OK $r; else echo BENCH_FAIL $r; fi
  echo AFTER $r gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
done
echo DONE233B
