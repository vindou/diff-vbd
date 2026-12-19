# (c) gyroid reference: newton_mk res 96 on the P1 fTetWild mesh (linbox03), same scene as t4_gyroid_mk.
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
echo "HOST start $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
$U contact_study.py --scene gyroid --kind newton_mk --res 96 --out gy96_mk.jsonl
echo "GY96_DONE $?"
