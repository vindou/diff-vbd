#!/bin/bash
# iteration 237: correctness windows of F (fused V-cycle + float32 inverse + 4-lane products + tri_ccontact) on the
# shared GPU (counts, audits, accuracy only); src10 / tri_build31, CUDA graphs off for memory
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
B=~/nedo-runs/suite/implicit/tri_build31
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
F="DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_IMPLICIT_HELD_GUARD=1 DIFF_VBD_IMPLICIT_MG=1 DIFF_VBD_IMPLICIT_RESTORE=1 DIFF_VBD_IMPLICIT_MG_LAG=1 DIFF_VBD_IMPLICIT_CAPS_AFTER_HOST=1 DIFF_VBD_IMPLICIT_MG_FUSED=1 DIFF_VBD_IMPLICIT_MG_INV32=1 DIFF_VBD_PCGP_GRP=4 DIFF_VBD_IMPLICIT_MG_CCONTACT=1"
run() {  # name scene res steps
  echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1 /proc/loadavg) gpu_apps $(apps)"
  if env $F DIFF_VBD_STUDY_STEPS=$4 PYTHONPATH=../src10/src DIFF_VBD_IMPLICIT_CUDA_BUILD=$B timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $2 --res $3 --out $1.jsonl > $1.log 2>&1; then echo "RUN_OK $1 $(date +%H:%M)"; else echo "RUN_FAIL $1 $(date +%H:%M) rc $?"; fi
}
run c237f_F_gy32 gyroid 32 21
run c237f_F_bowl32 bowl 32 60
run c237f_F_gy16 gyroid 16 21
echo DONE237F $(date +%H:%M)
