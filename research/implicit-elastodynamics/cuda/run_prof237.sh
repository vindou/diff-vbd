#!/bin/bash
# iteration 237, step 4: device traces of F (and d) on gyroid h = 1/32, solve call 7 (step 6, landing) and calls 15-16,
# with per-round traces, to count the kernels a direction round launches; shared GPU (counts only, durations
# indicative); src10 / tri_build31, command buffers off
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DIFF_VBD_STUDY_STEPS=21 PYTHONPATH=../src10/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build31
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache
export DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_IMPLICIT_TRACE_ROUNDS=1 XLA_FLAGS=--xla_gpu_enable_command_buffer=
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
F="DIFF_VBD_IMPLICIT_HELD_GUARD=1 DIFF_VBD_IMPLICIT_MG=1 DIFF_VBD_IMPLICIT_RESTORE=1 DIFF_VBD_IMPLICIT_MG_LAG=1 DIFF_VBD_IMPLICIT_CAPS_AFTER_HOST=1 DIFF_VBD_IMPLICIT_MG_FUSED=1 DIFF_VBD_IMPLICIT_MG_INV32=1 DIFF_VBD_PCGP_GRP=4 DIFF_VBD_IMPLICIT_MG_CCONTACT=1"
for e in F d; do
  for w in 7,7 15,16; do
    name=p237_${e}_${w/,/_}
    echo "HOST $name $(date +%H:%M:%S) gpu_apps $(apps)"; rm -rf $name
    if [ $e = F ]; then X="$F"; else X="DIFF_VBD_IMPLICIT_HELD_GUARD=1 DIFF_VBD_PCGP_GRP=4"; fi
    if env $X DIFF_VBD_JAX_PROFILE=$w,$name timeout 3600 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene gyroid --res 32 --out $name.jsonl > $name.log 2>&1; then echo RUN_OK $name $(date +%H:%M); else echo RUN_FAIL $name $(date +%H:%M); fi
  done
done
echo DONE237P $(date +%H:%M)
