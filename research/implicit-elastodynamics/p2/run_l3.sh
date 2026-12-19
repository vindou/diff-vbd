# P2 on linbox03 (iteration 164 code: band rule + pruned least-squares multipliers); both solvers, same host.
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
$U drop_study.py --table-n 10 --kind newton_mk --res 4 8 16 32 64 --out l3_drop_n10_mk.jsonl; echo L_N10MK_DONE
$U drop_study.py --table-n 10 --kind trilinear --res 4 8 16 32 --out l3_drop_n10_tri.jsonl; echo L_N10TRI_DONE
$U drop_study.py --table-n 20 --kind newton_mk --res 4 8 16 32 64 --out l3_drop_n20_mk.jsonl; echo L_N20MK_DONE
$U drop_study.py --table-n 20 --kind trilinear --res 4 8 16 32 --out l3_drop_n20_tri.jsonl; echo L_N20TRI_DONE
$U contact_study.py --scene bowl --kind newton_mk --res 4 8 16 32 64 --out l3_bowl_mk.jsonl; echo L_BOWLMK_DONE
$U contact_study.py --scene bowl --kind trilinear --res 4 8 16 32 --out l3_bowl_tri.jsonl; echo L_BOWLTRI_DONE
$U drop_study.py --table-n 40 --kind newton_mk --res 4 8 16 32 64 --out l3_drop_n40_mk.jsonl; echo L_N40MK_DONE
$U drop_study.py --table-n 40 --kind trilinear --res 4 8 16 --out l3_drop_n40_tri.jsonl; echo L_N40TRI_DONE
$U contact_study.py --scene gyroid --kind newton_mk --res 16 24 32 48 64 --out l3_gyroid_mk.jsonl; echo L_GYMK_DONE
$U contact_study.py --scene gyroid --kind trilinear --res 8 16 32 --out l3_gyroid_tri.jsonl; echo L_GYTRI_DONE
$U drop_study.py --table-n 40 --kind trilinear --res 32 --out l3_drop_n40_tri.jsonl; echo L_ALL_DONE
