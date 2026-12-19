# every trilinear P2 run with the final solver (iteration 161); newton_mk rows unchanged.
# drop64k res 32 last: tens of thousands of held constraints, possibly many hours.
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
$U drop_study.py --table-n 20 --kind trilinear --res 4 8 16 32 --out g_drop_n20_tri.jsonl; echo G_N20_DONE
$U drop_study.py --table-n 40 --kind trilinear --res 4 8 16 --out g_drop_n40_tri.jsonl; echo G_N40_DONE
$U drop_study.py --table-n 10 --kind trilinear --res 4 8 16 32 --out g_drop_n10_tri.jsonl; echo G_N10_DONE
$U contact_study.py --scene bowl --kind trilinear --res 4 8 16 32 --out g_bowl_tri.jsonl; echo G_BOWL_DONE
$U contact_study.py --scene gyroid --kind trilinear --res 8 16 32 --out g_gyroid_tri.jsonl; echo G_GYROID_DONE
$U drop_study.py --table-n 40 --kind trilinear --res 32 --out g_drop_n40_tri.jsonl; echo G_N40_32_DONE
