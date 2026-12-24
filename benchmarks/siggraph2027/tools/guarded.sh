#!/usr/bin/env bash
# Run one timing command on an idle machine and keep it only if the machine stayed idle throughout.
#
#   guarded.sh OUT_DIR NAME command [args...]
#
# Before each attempt: wait until no GPU compute app is running and the 1-minute load is below
# IDLE_LOAD (default 1.5), for at most WAIT_S seconds (default 6 h). During the attempt guard.py
# samples foreign CPU and GPU use every second. The attempt is kept when no sample saw a foreign GPU
# app and foreign CPU averaged at most MAX_CORES (default 0.5); otherwise its output moves to
# NAME.spoiled-K and the attempt repeats, up to TRIES (default 4). GPU temperature and clocks are
# recorded before and after. Last line of OUT_DIR/NAME.status: KEPT, GAVE_UP, NO_IDLE_WINDOW or FAILED.
set -u
OUT=$1; NAME=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
status() { echo "$(date -Is) $*" | tee -a "$OUT/$NAME.status"; }
gpu() { nvidia-smi --query-gpu=temperature.gpu,clocks.current.graphics,clocks.current.memory,power.draw,utilization.gpu,memory.used --format=csv,noheader; }
for try in $(seq 1 "${TRIES:-4}"); do
  waited=0
  while :; do
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    load=$(cut -d' ' -f1 /proc/loadavg)
    if [ "$apps" -eq 0 ] && awk -v l="$load" -v m="${IDLE_LOAD:-1.5}" 'BEGIN{exit !(l<m)}'; then break; fi
    if [ "$waited" -ge "${WAIT_S:-21600}" ]; then status "NO_IDLE_WINDOW apps=$apps load=$load"; exit 3; fi
    sleep 30; waited=$((waited + 30))
  done
  status "ATTEMPT $try waited=${waited}s gpu_before=$(gpu)"
  "$@" > "$OUT/$NAME.log" 2>&1 &
  pid=$!
  python3 "$HERE/guard.py" "$pid" "$OUT/$NAME.guard.json" &
  gpid=$!
  wait "$pid"; code=$?
  wait "$gpid"
  status "EXIT $code gpu_after=$(gpu) guard=$(cat "$OUT/$NAME.guard.json")"
  if [ "$code" -ne 0 ]; then status "FAILED exit=$code"; exit 1; fi
  if python3 - "$OUT/$NAME.guard.json" "${MAX_CORES:-0.5}" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))
sys.exit(0 if g["foreign_gpu_samples"] == 0 and g["foreign_cores_mean"] <= float(sys.argv[2]) else 1)
PY
  then status "KEPT attempt=$try"; exit 0; fi
  for f in "$OUT/$NAME".log "$OUT/$NAME".guard.json "$OUT/$NAME".json; do [ -e "$f" ] && mv "$f" "$f.spoiled-$try"; done
  status "SPOILED attempt=$try"
done
status "GAVE_UP"; exit 2
