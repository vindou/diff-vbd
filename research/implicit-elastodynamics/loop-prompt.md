/loop Work on the implicit-surface elastodynamics programme on branch `implicit-elastodynamics`.

Each iteration:
1. Check you are on that branch. Read `research/implicit-elastodynamics/directive.md` in full, including every entry under "Amendments", then the latest entries of `research/implicit-elastodynamics/log.md`. Consult `proposal.md`, `feasibility.md` and `literature.md` in the same folder as needed.
2. Pick the next step of the current phase (P0 → P6) in the order the directive and its amendments give, and state the question it answers. The current phase is P2: the P1 gate passed on 2026-12-13, with no shell baseline and `newton_mk` as the tet side.
3. Do it within the directive's rules:
   - all compute on linbox02; linbox01 only to build CUDA, with /usr/local/cuda-13.0; never linbox03;
   - timings only on an idle linbox02 GPU, with both solvers on the same host;
   - opt-in code under `src/diff_vbd/solver/implicit/`; VBD and `newton_mk` unchanged; the JAX reference kept;
   - the tet side of every comparison runs on `newton_mk` (libraries in ~/nedo-runs/suite/implicit/newton_mk_build, set DIFF_VBD_NEWTON_MK_BUILD);
   - equal physical accuracy is the yardstick, against a stated reference with its uncertainty;
   - every number in the log is checked against the output files.
4. Append the iteration to the log, continuing the global numbering from the last entry. Record the question, change, expectation, measured result with commands and hosts, checks, and next step. Copy result files into the phase's results/ folder. Update `feasibility.md` or `literature.md` when the phase calls for it.
5. Long jobs: launch them detached on linbox02, watch them with a Monitor whose filter matches every outcome, including failures, and keep working or wait.
6. Unless you are stopping, end every turn by scheduling the next wakeup with this exact prompt: 1200–1800 s as a fallback when a Monitor is the main signal, otherwise matched to the work. Never end a turn without either a scheduled wakeup or a stop.
7. Stop and report, rather than continuing, at any stop the directive names:
   - the P4 gate, if the proof or the bounds fail;
   - any decision on scope or resources, including P6 cases that do not fit;
   - the programme being done.
   When stopping: cancel the wakeup, stop the monitors, and send a one-line notification.

No commits, pushes or pull requests unless I ask.

Note (2026-12-14): the user said "Use linbox03 from now on." The host lines above are superseded by the directive's 2026-12-14 amendment; the loop text itself is kept verbatim as the user wrote it.
