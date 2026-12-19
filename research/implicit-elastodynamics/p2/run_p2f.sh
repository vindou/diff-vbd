# drop8k / drop64k with the linearised-crossing working set (iteration 161)
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
$U drop_study.py --table-n 20 --kind trilinear --res 4 8 16 32 --out drop_n20_tri.jsonl
echo DROP_N20_TRI_DONE
$U drop_study.py --table-n 40 --kind newton_mk --res 4 8 16 32 64 --out drop_n40_mk.jsonl
$U drop_study.py --table-n 40 --kind trilinear --res 4 8 16 32 --out drop_n40_tri.jsonl
echo DROP_N40_DONE
