# drop8k and drop64k contact constants; starts once the gyroid h = 1/32 run has finished (one GPU job at a time)
while ! grep -q GYROID32_DONE gy32.log; do sleep 30; done
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
for n in 20 40; do
  $U drop_study.py --table-n $n --kind newton_mk --res 4 8 16 32 64 --out drop_n$n.jsonl
  $U drop_study.py --table-n $n --kind trilinear --res 4 8 16 32 --out drop_n$n.jsonl
  echo DROP_N${n}_DONE
done
