U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
$U contact_study.py --scene gyroid --kind trilinear --res 16 --out gyroid_drop_tri.jsonl
echo GYROID16_DONE
