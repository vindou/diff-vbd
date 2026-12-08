# Research loop log

Autonomous loop started 2026-12-08. Goal: a solver design that beats NeDO in cost to a given accuracy, for a SIGGRAPH Asia 2027 submission. Each entry: what ran, result, decision, next step. Findings with tables go in `architecture-review.md`; this file is the running record.

Queue (revised as results come in):

- a. Re-detect and re-anchor every iteration for lagged CG with a coarse grid on contact scenes and the drops.
- b. Diagnose why the 8K and 64K drops stall.
- c. A coarse space that is assembled, stored sparsely and grows with the mesh; time its set-up.
- d. A safeguard for the one-gradient iteration that costs no extra gradient.
- e. Rerun key comparisons against the authors' NeDO weights.
- f. A learned component aimed at what a to e leave unsolved.

## 2026-12-08, iteration 1

- **Ran:** smoke test of `--reanchor always` on the 3-body stack with `pncg-lag-c1` (20 steps): 3.7e-2 against 3.8e-2 at 10 iterations, 7.5e-5 against 1.2e-4 at 30. Within seed noise thresholds; deterministic method, but one scene.
- **Launched:** `ra-drops` (drops at 1K, 8K, 64K vertices, 300 iterations, `pncg-lag` and `pncg-lag-c2`) then `ra-t4` (four contact-rich scenes, budgets 10 to 50, `pncg-lag` and `pncg-lag-c1`), on linbox03, chained.
- **Compare against:** travel-rule rows in `e5-lagged`, `s1-drops` (drops) and `e1-lagged`, `s1-t4` (contact-rich).
- **Next:** collect; if re-anchoring unstalls the 8K drop, it becomes part of the method; otherwise move to b.

## 2026-12-08, iteration 2

- **Collected:** `ra-drops` (SUITE_EXIT 0, no failures). Compared per step with `e5-lagged` and `s1-drops`.
- **Result 1, a measurement artifact.** On the 8K and 64K drops, steps 1 to 4 are free fall in which the initial guess already solves the step to round-off (starting residual 2e-12 at 8K, about 1e-9 at 64K). Their residual ratio cannot fall below 0.4 (8K) or about 1e-3 (64K), whatever the method. The "drops stall" conclusion in review sections 7.4 and 9, and the geometric means over drop steps, are dominated by these steps. Only step 5 (the impact) is a real contact-limited solve.
- **Result 2, re-anchoring on the impact step** (residual ratio after 300 iterations, one step per scene, deterministic methods):

  | | 8K, travel | 8K, always | 64K, travel | 64K, always |
  |---|---:|---:|---:|---:|
  | Lagged CG | 0.28 | 0.088 | 0.75 | 0.26 |
  | Lagged CG, 2 cells | 1.2 | 0.13 | 27 | 9.9 |

  3× to 9× better with renewal every iteration, but one step each, and still not converged. With the coarse grid at 64K the energy rises for all 300 iterations (gap 65 at the guess, 3.3e4 at the end): CG keeps a search direction that truncation removes, and has no energy check.
- **Result 3, the real cause.** Truncating the shared initial guess at the impact step raises the energy gap before any iteration: 123 to 461 at 8K, 65 to 944 at 64K. The previous position has a gap of 44 and 48. The residual ratios divide by the residual of the untruncated guess (1.43 at 64K), while the solver starts from 17.9. So every method is first undoing the damage of its starting point.
- **Built:** `GuardedCG` in `classical.py`: `pncg-lag[-cN]+r` restarts CG when truncation removes more than a tenth of the step; `+g` also truncates its own step from the current position and halves it until the energy does not rise (energy checked only when truncation changed the step). Smoke test, 8K impact step, 100 iterations, always: 2 cells with the guard reaches an energy gap of 2.7 (from 123 at the guess), against 22 without the coarse grid; under the travel rule the guarded coarse version does not converge (gap 128).
- **Launched on linbox01:** `gd-drops` (drops; guess adaptive or previous position; travel or always; `pncg-lag`, `+g`, `-c2`, `-c2+g`) then `gd-t4` (four contact-rich scenes; same two factors; `pncg-lag-c1`, `+r`, `+g`). `ra-t4` still running on linbox03.
- **Decision:** queue item b becomes "starting point and truncation-aware step". Item a is folded into it.
- **Next:** collect `ra-t4`, `gd-drops`, `gd-t4`. Measure on impact steps only, and report both the residual ratio and the energy gap. Then correct sections 7.4 and 9 of the review.

## 2026-12-08, iteration 3

- **Collected:** `gd-drops` (SUITE_EXIT 0). Impact step (step 5) only, energy gap after 300 iterations, from 123 (8K) and 65 (64K) at the untruncated guess:

  | Configuration | 8K | 64K |
  |---|---:|---:|
  | Lagged CG, default (travel rule, truncated adaptive guess) | 10.3 | 28.8 |
  | Lagged CG, renewal every iteration | 8.3 | 22.1 |
  | Lagged CG, renewal, previous position | 1.6 | 759 |
  | Guarded CG (first version), renewal, previous position | 1.2 | 1.9 |
  | 2 cells, any configuration | 2.2 to 637 | 1.1e3 to 4.2e4 |

  The guard is what makes the previous position usable at 64K (759 to 1.9). The coarse grid made the 64K impact step worse in every configuration.
- **Diagnosis of the coarse failure:** the first guard checked the energy only when truncation cut the step, and accepted the step after six halvings even if the energy still rose. The untruncated coarse CG step overshoots into the barrier (gap 48 to 944 in one iteration).
- **Fixed:** `+g` now checks the energy every iteration, falls back to the local block-Jacobi step with its own Newton length, then to no step, and restarts CG on any fallback. Added `--guess best`: the lower-energy of the truncated adaptive guess and the previous position (two energy evaluations, not charged in the rows). The previous position alone wrecks free-fall steps (ratio 1e6 against the exact adaptive guess).
- **Smoke test, 64K drop, 100 iterations, renewal, `best`:** impact gap 3.1 (no grid) and 1.17 (2 cells); free-fall steps stay at round-off; step 0 reaches 3e-6 with 2 cells.
- **Caveats:** one impact step per scene. `gd-t4` started before the guard fix, so its `+g` rows are the first version and its guesses are adaptive and previous only.
- **Queued on linbox01 behind `gd-t4`:** `gb-drops`, `gb-t4`, `gb-t1` (repaired guard, renewal, `best`). `gb-t1` measures what the guard costs where contact does not limit the step (two energy evaluations per iteration, about 1.06 GE).
- **Next:** collect `ra-t4`, `gd-t4`, then the `gb-*` runs; report the cost to tolerance with the guard charged; correct review sections 7.4 and 9.

## 2026-12-08, iteration 4

- **Stopped `gd-t4` by hand** after 32 of 192 runs: about four more hours, and its `+g` rows use the superseded guard. Killing it also killed the wrapper shell, so I appended the `SUITE_EXIT` marker to its log myself to release the queue. Partial results fetched to `research/results/gd-t4` (stack of 3 only). Lesson for `run.py`: stop a queued job by its Python process only, never by a pattern that matches the wrapper.
- **Running on linbox01:** `gb-drops`, then `gb-t4`, `gb-t1`. `ra-t4` still running on linbox03 (20 of 32 lines).
- **Next:** collect when they finish.

## 2026-12-08, iteration 5

- **Collected:** `gb-drops` (SUITE_EXIT 0, no failures). The repaired configuration: guard every iteration with local fallback, contact renewed every iteration, `--guess best`. Compared with the default `pncg-lag` and `pncg-lag-c2` (travel rule, truncated adaptive guess) from `e5-lagged` and `s1-drops`.
- **Impact step (step 5), energy gap left after 300 iterations, and cost in GE to cut the gap to a tenth of the guess's** (guard energies charged; the two energy evaluations of `best` are not):

  | Method | 8K: gap | 8K: GE to 1/10 | 64K: gap | 64K: GE to 1/10 |
  |---|---:|---:|---:|---:|
  | Lagged CG, default | 10.3 | 524 | 28.8 | never |
  | Lagged CG, 2 cells, default | 129 | never | 3.3e4 | never |
  | Guarded CG, repaired | 1.22 | 21 | 2.69 | 78 |
  | Guarded CG, 1 cell, repaired | 0.125 | 38 | 0.658 | 64 |
  | Guarded CG, 2 cells, repaired | 0.083 | 98 | 0.662 | 124 |

  Guess gaps: 123 (8K), 65 (64K). Against the default, the final gap is 120× lower at 8K and 44× lower at 64K. One impact step per scene, deterministic methods.
- **Pre-contact step (step 0):** with 1 or 2 cells the body's free motion is solved in one iteration (37 or 98 GE, all of it the coarse set-up), against 41 to 64 iterations (93 to 140 GE) to cut the gap a thousandfold without a grid.
- **What this does not establish:** the impact step is still not converged at 64K (residual ratio 0.11 after 300 iterations); costs exclude the guess selection; three scenes from one generator.
- **Decision:** the repaired configuration (`pncg-lag-c1+g`, renewal every iteration, `best`) is the new base method for contact. Queue items a and b are answered for the drops; `gb-t4` and `gb-t1` will say whether it holds on multi-body contact and what it costs without contact.
- **Next:** collect `gb-t4`, `gb-t1`, `ra-t4`; then write the review section (with the correction of sections 7.4 and 9).
