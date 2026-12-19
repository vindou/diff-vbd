# iteration 167: equivalence of the capped bounded fallback on the rows it can touch; not timing runs (another user active)
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build XLA_PYTHON_CLIENT_PREALLOCATE=false
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
DIFF_VBD_IMPLICIT_TRACE=1 $U drop_study.py --table-n 20 --kind trilinear --res 8 16 32 --out cq_n20_tri.jsonl > cq_n20_trace.log 2>&1; echo "CQ_N20_END $?"
DIFF_VBD_IMPLICIT_TRACE=1 $U contact_study.py --scene bowl --kind trilinear --res 8 16 --out cq_bowl_tri.jsonl > cq_bowl_trace.log 2>&1; echo "CQ_BOWL_END $?"
DIFF_VBD_IMPLICIT_TRACE=1 $U drop_study.py --table-n 40 --kind trilinear --res 4 8 16 --out cq_n40_tri.jsonl > cq_n40_trace.log 2>&1; echo "CQ_N40_END $?"
echo CQ_ALL_DONE
