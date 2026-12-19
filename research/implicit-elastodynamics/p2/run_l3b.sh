# rest of the linbox03 P2 queue after the viz overlap: gyroid h = 1/32 (traced, to diagnose its slow landing), drop64k res 32
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
DIFF_VBD_IMPLICIT_TRACE=1 $U contact_study.py --scene gyroid --kind trilinear --res 32 --out l3_gyroid_tri32_trace.jsonl > gy32_trace.log 2>&1; echo L_GY32_DONE
$U drop_study.py --table-n 40 --kind trilinear --res 32 --out l3_drop_n40_tri.jsonl; echo L_N40_32_DONE
