U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
$U contact_study.py --scene bowl --kind trilinear --res 4 8 16 32 --out bowl_tri_v2.jsonl
echo BOWL_V2_DONE
$U drop_study.py --kind trilinear --res 4 8 16 32 --out drop_guards.jsonl
echo DROP_GUARDS_DONE
$U contact_study.py --scene gyroid --kind trilinear --res 8 --out gyroid_drop_tri.jsonl
echo GYROID8_DONE
