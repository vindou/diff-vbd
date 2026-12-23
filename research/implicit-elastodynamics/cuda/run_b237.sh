#!/bin/bash
# iteration 237: fused V-cycle variants (bench237; round 1 src7 / tri_build28, round 2 src8 / tri_build29, tags r2_*).
# Correctness on a shared GPU; timings indicative only.
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache
export XLA_FLAGS=--xla_gpu_enable_command_buffer= DIFF_VBD_PCGP_MG_PROF=1
B=~/nedo-runs/suite/implicit/tri_build29
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
bench() {  # tag res steps env...
  local tag=$1 res=$2 st=$3; shift 3
  echo "BENCH $tag $(date +%H:%M:%S) gpu_apps $(apps)"
  if env "$@" PYTHONPATH=../src8/src DIFF_VBD_IMPLICIT_CUDA_BUILD=$B timeout 3600 ../src/.venv/bin/python bench237.py $res $st > b237_$tag.jsonl 2> b237_$tag.err; then echo BENCH_OK $tag; else echo BENCH_FAIL $tag; fi
}
# round 1 (tri_build28, src7): 16_s5i32, 32_base, 32_s5, 32_i32, 32_s5i32, 32_s5i32f3
bench r2_16_s5i32g4 16 5 DIFF_VBD_PCGP_MG_SYNC5=1 DIFF_VBD_IMPLICIT_MG_INV32=1 DIFF_VBD_PCGP_GRP=4
bench r2_32_i32 32 5 DIFF_VBD_IMPLICIT_MG_INV32=1
bench r2_32_i32g4 32 5 DIFF_VBD_IMPLICIT_MG_INV32=1 DIFF_VBD_PCGP_GRP=4
bench r2_32_s5i32 32 5 DIFF_VBD_PCGP_MG_SYNC5=1 DIFF_VBD_IMPLICIT_MG_INV32=1
bench r2_32_s5i32g4 32 5 DIFF_VBD_PCGP_MG_SYNC5=1 DIFF_VBD_IMPLICIT_MG_INV32=1 DIFF_VBD_PCGP_GRP=4
echo DONE237B $(date +%H:%M)
