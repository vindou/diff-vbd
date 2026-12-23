#!/bin/bash
# iteration 237, round 3 (src9 / tri_build30): L2-pinned 4h inverse and the tri_ccontact 2h setup; shared GPU,
# correctness and indicative timings only
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache
export XLA_FLAGS=--xla_gpu_enable_command_buffer= DIFF_VBD_PCGP_MG_PROF=1
B=~/nedo-runs/suite/implicit/tri_build30
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
bench() {  # tag res steps env...
  local tag=$1 res=$2 st=$3; shift 3
  echo "BENCH $tag $(date +%H:%M:%S) gpu_apps $(apps)"
  if env "$@" PYTHONPATH=../src9/src DIFF_VBD_IMPLICIT_CUDA_BUILD=$B timeout 3600 ../src/.venv/bin/python bench237.py $res $st > b237_$tag.jsonl 2> b237_$tag.err; then echo BENCH_OK $tag; else echo BENCH_FAIL $tag; fi
}
bench r3_32_i32g4 32 5,6 DIFF_VBD_IMPLICIT_MG_INV32=1 DIFF_VBD_PCGP_GRP=4 DIFF_VBD_IMPLICIT_MG_CCONTACT=1
bench r3_32_i32g4pin 32 5,6 DIFF_VBD_IMPLICIT_MG_INV32=1 DIFF_VBD_PCGP_GRP=4 DIFF_VBD_IMPLICIT_MG_CCONTACT=1 DIFF_VBD_PCGP_MG_L2PIN=1
bench r3_16_i32g4pin 16 5 DIFF_VBD_IMPLICIT_MG_INV32=1 DIFF_VBD_PCGP_GRP=4 DIFF_VBD_IMPLICIT_MG_CCONTACT=1 DIFF_VBD_PCGP_MG_L2PIN=1
echo DONE237C $(date +%H:%M)
