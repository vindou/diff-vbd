# iteration 166: _active_set without the large bounded fallback (clipped above BOUNDED_MAX); not timing runs
export DIFF_VBD_NEWTON_MK_BUILD=~/nedo-runs/suite/implicit/newton_mk_build XLA_PYTHON_CLIENT_PREALLOCATE=false
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
(cd ../src && JAX_PLATFORMS=cpu $HOME/.local/bin/uv run --locked --extra cuda --extra dev python -m pytest -q -x tests/test_implicit.py 2>&1 | tail -3) > clip_tests.log; echo CLIP_TESTS_DONE
DIFF_VBD_IMPLICIT_TRACE=1 $U drop_study.py --table-n 40 --kind trilinear --res 32 --out cl_drop_n40_tri32.jsonl > n40r32_clip_trace.log 2>&1; echo "CLIP_N40R32_END $?"
