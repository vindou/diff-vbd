# P2 re-timing on linbox03 (iteration 166 code: pseudo-inverse solves + capped bounded fallback); both solvers, same host.
# Before each row: GPU processes and load average, so rows that overlapped other users can be identified.
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
host() { echo "HOST $1 $(date +%H:%M:%S) load $(cut -d' ' -f1-3 /proc/loadavg) gpu_apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) others $(ps -eo user,pcpu --no-headers | awk '$1!="chang940" && $2>50' | wc -l)"; }
row() { tag=$1; shift; host $tag; $U "$@"; echo "T_${tag}_DONE $?"; host end_$tag; }
row N10MK drop_study.py --table-n 10 --kind newton_mk --res 4 8 16 32 64 --out t4_drop_n10_mk.jsonl
row N10TRI drop_study.py --table-n 10 --kind trilinear --res 4 8 16 32 --out t4_drop_n10_tri.jsonl
row N20MK drop_study.py --table-n 20 --kind newton_mk --res 4 8 16 32 64 --out t4_drop_n20_mk.jsonl
row N20TRI drop_study.py --table-n 20 --kind trilinear --res 4 8 16 32 --out t4_drop_n20_tri.jsonl
row BOWLMK contact_study.py --scene bowl --kind newton_mk --res 4 8 16 32 64 --out t4_bowl_mk.jsonl
row BOWLTRI contact_study.py --scene bowl --kind trilinear --res 4 8 16 32 --out t4_bowl_tri.jsonl
row N40MK drop_study.py --table-n 40 --kind newton_mk --res 4 8 16 32 64 --out t4_drop_n40_mk.jsonl
row N40TRI drop_study.py --table-n 40 --kind trilinear --res 4 8 16 --out t4_drop_n40_tri.jsonl
row GYMK contact_study.py --scene gyroid --kind newton_mk --res 16 24 32 48 64 --out t4_gyroid_mk.jsonl
row GYTRI contact_study.py --scene gyroid --kind trilinear --res 8 16 --out t4_gyroid_tri.jsonl
row N40TRI32 drop_study.py --table-n 40 --kind trilinear --res 32 --out t4_drop_n40_tri32.jsonl
row GYTRI32 contact_study.py --scene gyroid --kind trilinear --res 32 --out t4_gyroid_tri32.jsonl
echo T4_ALL_DONE
