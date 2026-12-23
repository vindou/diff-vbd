#!/bin/bash
# iteration 236: the fused CUDA V-cycle PCG (tri_pcgp_mg, tri_build26). Correctness only: counts, audits and accuracy
# (load-independent); linbox01 is shared with another user's GPU jobs, so no timing is taken from these runs.
# Second launch: src6 / tri_build27 (switchable fusions, phase timer); CUDA graphs off (the first launch ran out of
# device memory instantiating one while others held 18 GB)
#   f  = k + HELD_GUARD + MG_FUSED (noap PCG, the default);  fa = f + DIFF_VBD_PCGP_FULLAP=1 (H p projected)
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache
B=~/nedo-runs/suite/implicit/tri_build27
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
K="DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_IMPLICIT_HELD_GUARD=1 DIFF_VBD_IMPLICIT_MG=1 DIFF_VBD_IMPLICIT_RESTORE=1 DIFF_VBD_IMPLICIT_MG_LAG=1 DIFF_VBD_IMPLICIT_CAPS_AFTER_HOST=1 DIFF_VBD_IMPLICIT_MG_FUSED=1"
for fz in 0 3; do
  echo "BENCH 32 fuse $fz $(date +%H:%M:%S) gpu_apps $(apps)"
  if DIFF_VBD_PCGP_MG_FUSE=$fz DIFF_VBD_PCGP_MG_PROF=1 PYTHONPATH=../src6/src DIFF_VBD_IMPLICIT_CUDA_BUILD=$B timeout 3600 ../src/.venv/bin/python bench236.py 32 5 > b236_32_f$fz.jsonl 2> b236_32_f$fz.err; then echo BENCH_OK 32 $fz; else echo BENCH_FAIL 32 $fz; fi
done
run() {  # name scene res steps env...
  local name=$1 scene=$2 res=$3 steps=$4; shift 4
  echo "HOST $name $(date +%H:%M:%S) load $(cut -d' ' -f1 /proc/loadavg) gpu_apps $(apps)"
  if env "$@" DIFF_VBD_STUDY_STEPS=$steps PYTHONPATH=../src6/src DIFF_VBD_IMPLICIT_CUDA_BUILD=$B timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $scene --res $res --out $name.jsonl > $name.log 2>&1; then echo "RUN_OK $name $(date +%H:%M)"; else echo "RUN_FAIL $name $(date +%H:%M) rc $?"; fi
}
for x in f fa; do
  E="$K"; [ $x = fa ] && E="$K DIFF_VBD_PCGP_FULLAP=1"
  run c236f_${x}_gy32 gyroid 32 21 $E
  run c236f_${x}_bowl32 bowl 32 60 $E
  run c236f_${x}_gy16 gyroid 16 21 $E
done
echo DONE236F $(date +%H:%M)
