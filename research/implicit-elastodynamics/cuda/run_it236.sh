#!/bin/bash
# iteration 236: the cost of HELD_GUARD (iteration 235): d, d + guard (g), k + guard (h); whole-run contamination checks as in 234
# apps at any sample or a mean foreign CPU load above 0.5 cores is rejected (kept as *_rejN) and repeated, up to
# 4 attempts; starts only after 2 minutes with no GPU apps and 1-min load < 2.0 (the guard decides); linbox01, tri_build25
cd ~/nedo-runs/suite/implicit/cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=~/nedo-runs/suite/implicit/jax_cache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; }
idle() {
  local said=0 quiet=0
  while [ $quiet -lt 120 ]; do
    if [ "$(apps)" -eq 0 ] && awk '{exit !($1 < 2.0)}' /proc/loadavg; then quiet=$((quiet+10)); else
      [ $said -eq 0 ] && echo "WAIT $1 $(date +%H:%M) load $(cut -d' ' -f1 /proc/loadavg) gpu_apps $(apps)"; said=1; quiet=0; fi
    sleep 10
  done
}
run() {  # name scene res steps env...
  local name=$1 scene=$2 res=$3 steps=$4; shift 4
  [ -f $name.guard.json ] && [ -f $name.jsonl ] && { echo "SKIP $name (done)"; return; }
  for att in 1 2 3 4; do
    idle $name
    echo "HOST $name $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(apps) attempt $att"
    env "$@" DIFF_VBD_STUDY_STEPS=$steps PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build25 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $scene --res $res --out $name.jsonl > $name.log 2>&1 &
    local pid=$!
    python3 guard.py $pid $name.guard.json &
    local gpid=$!
    wait $pid; local rc=$?
    wait $gpid
    local verdict
    verdict=$(python3 -c "import json;g=json.load(open('$name.guard.json'));print('clean' if g['foreign_gpu_samples']==0 and g['foreign_cores_mean']<=0.5 else 'dirty', g['foreign_cores_mean'], g['foreign_gpu_samples'])")
    if [ $rc -ne 0 ]; then echo "RUN_FAIL $name $(date +%H:%M) rc $rc guard $verdict"; return; fi
    case $verdict in
      clean*) echo "RUN_OK $name $(date +%H:%M) guard $verdict"; return ;;
      *) echo "REJECT $name $(date +%H:%M) attempt $att guard $verdict"
         for f in $name.jsonl $name.log $name.guard.json; do mv $f ${f%%.*}_rej$att.${f#*.}; done ;;
    esac
  done
  echo "RUN_GAVEUP $name $(date +%H:%M)"
}
warm() {  # name scene res steps env...: fills the JIT cache only, so no guard and no retry
  local name=$1 scene=$2 res=$3 steps=$4; shift 4
  [ -f $name.jsonl ] && { echo "SKIP $name (done)"; return; }
  idle $name
  echo "HOST $name $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(apps) warm"
  if env "$@" DIFF_VBD_STUDY_STEPS=$steps PYTHONPATH=../src5/src DIFF_VBD_IMPLICIT_CUDA_BUILD=~/nedo-runs/suite/implicit/tri_build25 timeout 7200 ../src/.venv/bin/python drop_gpu.py --device --compress 3 --scene $scene --res $res --out $name.jsonl > $name.log 2>&1; then echo "RUN_OK $name $(date +%H:%M) warm"; else echo "RUN_FAIL $name $(date +%H:%M) warm"; fi
}
setting() {  # x -> env
  case $1 in
    d) echo DIFF_VBD_IMPLICIT_TRACE=1 ;;
    g) echo DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_IMPLICIT_HELD_GUARD=1 ;;
    h) echo DIFF_VBD_IMPLICIT_TRACE=1 DIFF_VBD_IMPLICIT_HELD_GUARD=1 DIFF_VBD_IMPLICIT_MG=1 DIFF_VBD_IMPLICIT_RESTORE=1 DIFF_VBD_IMPLICIT_MG_LAG=1 DIFF_VBD_IMPLICIT_CAPS_AFTER_HOST=1 ;;
  esac
}
for x in d g h; do
  warm c236_warm_${x}_gy32 gyroid 32 21 $(setting $x)
  warm c236_warm_${x}_gy16 gyroid 16 21 $(setting $x)
  warm c236_warm_${x}_bowl32 bowl 32 60 $(setting $x)
done
for rep in 1 2; do
  for x in d g h; do
    run c236_${x}_gy32_$rep gyroid 32 21 $(setting $x)
    run c236_${x}_bowl32_$rep bowl 32 60 $(setting $x)
    run c236_${x}_gy16_$rep gyroid 16 21 $(setting $x)
  done
done
echo DONE236 $(date +%H:%M)
