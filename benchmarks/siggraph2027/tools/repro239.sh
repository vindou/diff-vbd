#!/usr/bin/env bash
# Iteration 239: re-take the December 13 validation table (research/results/owed2/val.json, taken on
# linbox02) on linbox01 at commit 0322411, with the December script, one guarded run per scene.
# A scene whose run was kept is skipped on a re-launch; pkg2 without --resume overwrites its output.
SHA=0322411
R=$HOME/nedo-runs/sig27
O=$R/results/it239-val
mkdir -p "$O"
cd "$R/src-$SHA" || exit 1
export DIFF_VBD_NEWTON_MK_BUILD=$R/build-$SHA XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 PYTHONPATH=$R/rs
ALL="drop1k drop3k drop8k drop27k drop64k bar5k bar37k bar_a2 bar_a4 bar_a16 bar_a8k12 stack3 stack10 pile20 bowl drop17k bar_a3 bar_a12 bar_a8k20 stack5n8 pile8n6"
for s in $ALL bar280k; do
  steps=20; [ "$s" = bar280k ] && steps=10
  if [ -e "$O/$s.json" ] && tail -1 "$O/$s.status" 2>/dev/null | grep -q KEPT; then continue; fi
  WAIT_S=43200 "$R/tools/guarded.sh" "$O" "$s" .venv/bin/python -m research.suite.owed2.pkg2 sweep \
    --scenes "$s" --configs tuned coarse_cells=0 default --steps "$steps" --repeats 3 --out "$O/$s.json"
  echo "$(date -Is) SCENE $s exit=$? $(tail -1 "$O/$s.status")" >> "$O/queue.log"
done
echo "$(date -Is) QUEUE_DONE" >> "$O/queue.log"
