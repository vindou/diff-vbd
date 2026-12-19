# iteration 165: min-norm solves from the projector factors; equivalence checks, then gyroid h = 1/32 (traced) and drop64k res 32
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
$U drop_study.py --table-n 20 --kind trilinear --res 8 16 --out pv_n20_tri.jsonl; echo PV_N20_DONE
$U contact_study.py --scene bowl --kind trilinear --res 8 16 --out pv_bowl_tri.jsonl; echo PV_BOWL_DONE
$U contact_study.py --scene gyroid --kind trilinear --res 8 16 --out pv_gyroid_tri.jsonl; echo PV_GY_DONE
DIFF_VBD_IMPLICIT_TRACE=1 $U contact_study.py --scene gyroid --kind trilinear --res 32 --out pv_gyroid_tri32.jsonl > gy32_pv_trace.log 2>&1; echo PV_GY32_DONE
$U drop_study.py --table-n 40 --kind trilinear --res 32 --out pv_drop_n40_tri32.jsonl; echo PV_N40_32_DONE
