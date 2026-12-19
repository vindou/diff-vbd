# traced rerun of drop64k trilinear res 32 (step 18 did not converge in run_pinv.sh); not a timing run
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build XLA_PYTHON_CLIENT_PREALLOCATE=false
DIFF_VBD_IMPLICIT_TRACE=1 $HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python drop_study.py --table-n 40 --kind trilinear --res 32 --out tr_drop_n40_tri32.jsonl > n40r32_trace.log 2>&1; echo "N40R32_TRACE_END $?" >> n40r32_trace.log
