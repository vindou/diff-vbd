# linbox03 calibration: both solvers on drop8k, against the linbox02 rows (iteration 161/162)
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
$U drop_study.py --table-n 20 --kind newton_mk --res 4 8 16 --out l3_n20_mk.jsonl; echo L3_MK_DONE
$U drop_study.py --table-n 20 --kind trilinear --res 4 8 --out l3_n20_tri.jsonl; echo L3_TRI_DONE
