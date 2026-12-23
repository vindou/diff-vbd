#!/bin/bash
# iteration 235: is k's gyroid 1/32 penetration (c234_k_gy32_2: audit min -1.59e-7 at step 8, plane z = 0) a feasibility
# failure of the solver's constraint points or a certification gap between them? diag227.py on k, up to 4 repeats,
# stop at the first penetrating run (u dumped at its first penetrating step); not a timing run; linbox01, tri_build25
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
for rep in 1 2 3 4; do
  said=0; while [ "$(apps)" -ne 0 ]; do [ $said -eq 0 ] && echo "WAIT $rep $(date +%H:%M)"; said=1; sleep 30; done
  name=c235_k_gy32_$rep
  echo "HOST $name $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg)"
  if env DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_IMPLICIT_MG=1 DIFF_VBD_IMPLICIT_RESTORE=1 DIFF_VBD_IMPLICIT_MG_LAG=1 DIFF_VBD_IMPLICIT_CAPS_AFTER_HOST=1 \
     DIAG227_OUT=$name DIFF_VBD_STUDY_STEPS=21 PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build25 \
     timeout 7200 ../src/.venv/bin/python diag227.py --device --compress 3 --scene gyroid --res 32 --out $name.jsonl > $name.log 2>&1; then
    pen=$(python3 -c "import json;print(json.loads(open('$name.jsonl').read().splitlines()[-1])['penetrating'])")
    echo "RUN_OK $name $(date +%H:%M) pen $pen"
    [ "$pen" != "0" ] && { echo "DONE235 penetrating $name"; exit 0; }
  else echo "RUN_FAIL $name $(date +%H:%M)"; fi
done
echo "DONE235 none"
