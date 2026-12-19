# pruned least-squares multipliers (iteration 164): quick equivalence, then the drop8k res 32 landing
U="$HOME/.local/bin/uv run --project $HOME/nedo-runs/suite/implicit/src --locked --extra cuda python"
$U drop_study.py --table-n 20 --kind trilinear --res 4 8 16 --out pr_n20_tri.jsonl; echo PR_N20_DONE
$U contact_study.py --scene bowl --kind trilinear --res 8 16 --out pr_bowl_tri.jsonl; echo PR_BOWL_DONE
DIFF_VBD_IMPLICIT_TRACE=1 $U drop_study.py --table-n 20 --kind trilinear --res 32 --out pr_n20r32.jsonl; echo PR_R32_DONE
