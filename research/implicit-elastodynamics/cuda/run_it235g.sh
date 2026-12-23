#!/bin/bash
# iteration 235: HELD_GUARD (held pairs with a^T d < 0 cap the step at half their gap): audits and the held-pair
# trace on gyroid 1/32 (k x4, d x1), bowl 1/32 (k, d) and gyroid 1/16 (k); not timing runs; linbox01, tri_build25
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
K="DIFF_VBD_IMPLICIT_MG=1 DIFF_VBD_IMPLICIT_RESTORE=1 DIFF_VBD_IMPLICIT_MG_LAG=1 DIFF_VBD_IMPLICIT_CAPS_AFTER_HOST=1"
for job in k:gyroid:32:21:1 k:gyroid:32:21:2 k:gyroid:32:21:3 k:gyroid:32:21:4 d:gyroid:32:21:1 k:bowl:32:60:1 d:bowl:32:60:1 k:gyroid:16:21:1; do
  IFS=: read x scene res steps rep <<< "$job"
  said=0; while [ "$(apps)" -ne 0 ]; do [ $said -eq 0 ] && echo "WAIT $job $(date +%H:%M)"; said=1; sleep 30; done
  tag=$([ $scene = gyroid ] && echo gy$res || echo bowl$res); name=c235g_${x}_${tag}_$rep; [ $x = k ] && E=$K || E=""
  echo "HOST $name $(date +%H:%M:%S)"
  if env $E DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_IMPLICIT_TRACE_HELD=1 DIFF_VBD_IMPLICIT_HELD_GUARD=1 DIAG227_OUT=$name DIFF_VBD_STUDY_STEPS=$steps PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build25 timeout 7200 ../src/.venv/bin/python diag227.py --device --compress 3 --scene $scene --res $res --out $name.jsonl > $name.log 2>&1; then
    echo "RUN_OK $name $(date +%H:%M) pen $(python3 -c "import json;print(json.loads(open('$name.jsonl').read().splitlines()[-1])['penetrating'])")"
  else echo "RUN_FAIL $name $(date +%H:%M)"; fi
done
echo DONE235g
