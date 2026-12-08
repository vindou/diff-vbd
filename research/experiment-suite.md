# Experiment suite: choosing the research direction

A two-week suite, run on the linbox hosts, that decides which direction from `nedo-shortcomings.md` to take to a SIGGRAPH 2027 submission. Section and item numbers such as "3.2" or "4, item 8" refer to that document.

Sections 1 to 13 are the design as written before anything ran. The Status section records what has been built and measured since, the decisions taken from it, and the stage 2 selection.

## Status (2026-12-07)

Stage 0 infrastructure (I1 to I4) is built in `research/suite/` and has run on the hosts; see `research/suite/README.md` for how to use it. No solver code was changed.

- **Verified:** the trace driver reproduces the production NeDO solver to 1e-10 relative on the 11 valid T1 scenes; all 53 scenes build, including the optional ones at 280K and 512K vertices; references for T1 exist on linbox01.
- **Done:** the calibration (C1, C2); results below.
- **Done:** stage 1 (E1 to E7, O1 to O7). See "Stage 1 build" for what each experiment is and what was left out, and "Stage 1 results" for the numbers.
- **Decided:** D1 to D4, and the stage 2 variants. See "Decisions from stage 1" and "Stage 2 selection".
- **Running (launched 2026-12-07):** the five priority-1 trainings on linbox01 (`run.py train`, outputs under `~/nedo-runs/suite/stage2/`) and the coarse-grid oracle on linbox03 (`run.py chain o3-coarse`).
- **Not built yet:** the priority-2 and priority-3 variants, which need changes to `train.py` and `build_features`.

Findings so far that affect the plan:

- One of the twelve evaluation scenes, `drop_on_sphere-1`, starts inside its collider. The current solver refuses such a start, so the suite excludes the scene and T1 has eleven scenes. The README's twelve-scene numbers predate that check.
- The four existing runs are not two clean seed pairs. The two Muon runs differ only in seed. The two Adam runs differ in seed *and* learning rate (1e-4 for seed 0, 3e-4 for seed 1). C2 therefore gets its seed noise from the Muon pair, and one more Adam run at 3e-4 is needed for a seed pair of the shipped configuration.
- Residual ratio and energy gap can disagree. In the smoke test NeDO and VBD were equal by residual ratio at 5 iterations and 15× apart by energy gap, and NeDO raised the gradient norm on a step while lowering the energy on every iteration. Both metrics are recorded for that reason.

### Calibration results (C1, C2)

Setup: VBD and four NeDO runs at five checkpoints each, 11 T1 scenes, 20 timesteps per scene, every method started from the same recorded state. Full tables are in `research/results/calibration/summary.md`. "Ratio" is the gradient RMS after the solve over the gradient RMS at the shared initial guess, as a geometric mean over scenes.

| Iterations | VBD | Adam 3e-4, seed 1 | Adam 1e-4, seed 0 | Muon, seed 0 | Muon, seed 1 |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.176 | 0.083 | 0.099 | 0.127 | 0.143 |
| 10 | 0.035 | 0.0073 | 0.0087 | 0.018 | 0.018 |
| 20 | 0.0068 | 2.5e-4 | 2.4e-4 | 9.1e-4 | 7.5e-4 |
| 30 | 0.0016 | 8.8e-6 | 7.7e-6 | 7.5e-5 | 4.7e-5 |

NeDO columns are the 500K-step checkpoints.

- **C1, screening length: 250K steps.** At 250K the Adam runs beat the Muon runs at every budget, as they do at 500K. At 150K the ordering breaks (Adam seed 0 is worse there than at 100K, and worse than both Muon runs at 10 iterations). Training is not monotone, so a single early checkpoint can mislead. Runs still improve after 250K (1.7× at 10 iterations for Adam 3e-4), so finalists train to 500K.
- **C2, seed noise.** The Muon pair differs by 1.03× to 1.2× up to 20 iterations and 1.6× at 30 iterations at 500K; by up to 1.7× at 250K; and by 2× at 100K. Working thresholds: a variant must win by more than 1.5× at 10 iterations or fewer, and more than 2× at 20 or more. This rests on one seed pair.
- **Optimizer matters more than anything in the paper's ablation.** Adam beats the paper's Muon setting by 2.3× at 10 iterations and about 7× at 30.
- **NeDO against VBD from identical states.** The best NeDO run beats VBD by 2.1× at 5 iterations, 4.8× at 10, 28× at 20 and 177× at 30. The paper's configuration beats VBD by only 1.2× to 1.4× at 5 iterations, which is inside seed noise. VBD wins on the two near-free-fall scenes at 5 and 10 iterations (it solves them almost exactly; NeDO needs 30 iterations to match) and on the stiff cantilever at 5 iterations.
- **Caveat on the VBD comparison.** VBD starts each step from its own initial guess, not the one NeDO uses, and it ends above the shared guess's residual on four scenes at 5 iterations (100× above on `pulled_bar-0`). Why needs checking before the classical-baseline experiment (E1).
- **Why NeDO iterations raise the energy.** 1% to 5% of iterations do. In over 99% of those the proposed and applied updates both point downhill, so the step was too long. Truncation caused none. On in-distribution scenes a descent-direction guarantee alone would therefore change nothing; step length is the failure. Whether direction failures appear out of distribution is for T3.

Changes made because of this run:

- **Baseline.** Ratios and energy gaps now divide by values at the shared initial guess, not at the previous position. The previous position violates moving boundary conditions, so its energy sat below the step's minimum on the pulled-bar scenes and the energy gap was undefined there. Ratios between methods are unchanged by this; absolute values are.
- **References on contact scenes were not converged; fixed.** Ten scenes (every drop scene of T2 and T3, `T3-long-rest`, and all of T4) had steps where the Newton solver stopped with a residual above where it started. The cause and the fix are in the next section.

### The reference failure, and what it says about the residual

The cause was not the Newton solver. On a hard impact the cubic penalty is too soft to stop a vertex inside the contact distance: its stiffness is set from the mass of one vertex, and at impact the bottom layer has to stop the whole column above it. Those vertices travel until the truncation floor stops them and then rest on it. From then on the timestep is a constrained minimisation, and the gradient of the incremental potential cannot vanish at the resting vertices, for any solver. The reference solver kept pushing them into the floor; truncation scaled each such vertex's whole displacement to zero; and the residual stalled.

Three changes:

- **Residual.** The suite's residual now leaves out contact reactions: the normal gradient component at a vertex resting on an analytic collider whose descent direction points into it, and the whole gradient of a vertex blocked by a mesh pair. It goes to zero at the solution a truncated solver can reach. The plain gradient RMS is still recorded.
- **Reference solver.** It is now a projected Newton method on the same definition: it removes those components from the gradient and the Hessian-vector products, clips each step to the room the truncation grants, and re-anchors the truncation every iteration. On the scenes tested it reaches 1e-8 or better on every step, except Poisson's ratio 0.499 where rounding limits it to about 1e-6.
- **Baseline.** As above, ratios divide by the value at the shared initial guess.

Two consequences for the research directions:

- This is direct evidence for shortcoming 2.7 (contact is handled outside the learned part). On impact steps the network is fed a gradient that contains contact reactions it can never remove, and its one-scale-per-body correction shrinks the step of the whole body when a few vertices are truncated. O7 and E2 on T4 measure how much this costs.
- The calibration numbers above use the plain residual. On T1 the difference is small, but stage 1 numbers use the contact-aware one and are not directly comparable on contact scenes.

### Stage 1 build

Stage 1 runs as two chains, `stage1-linbox01` and `stage1-linbox03` (see `research/suite/README.md`).

| Design item | Experiment | Built as |
|---|---|---|
| E1 | `e1-t1`, `e1-t3` | Block Jacobi, Barzilai-Borwein on the Jacobi direction, nonlinear CG with and without Jacobi preconditioning, L-BFGS (memory 3 and 10, with and without), Anderson (3), Chebyshev Jacobi at three spectral radii, VBD with and without Chebyshev, Newton-CG. Same states, same truncation, costs charged in GE |
| E2 | `e2-anatomy` | Shipped checkpoint on all tiers with a line scan each iteration; counts split by budget, tier and iteration index |
| E3 | `e3-safe` | Free rollouts, budgets {3, 5, 10, 20} × time steps {1/30, 1/60, 1/120, 1/300}, 100 steps, on seven generated scenes; NeDO, VBD, preconditioned CG and L-BFGS |
| E4 | `e4-safeguard`, `e4-free` | Energy check every 1, 2 or 4 iterations, falling back to a halved update or a Jacobi step |
| E5 | `e5-scaling` | T2 ladders to 64K vertices, budget 300, stop at 5e-5; fitted exponent |
| E6 | `e2-anatomy`, `e6-drift` | The T3 sweeps as per-scene tables; scale drift over 500 steps |
| E7 | `e7-profile` | Time per component at 8K, 37K and 64K vertices; network at widths 96, 48, 32 |
| O1 | `oracles` | Exact minimisation over one step length per body |
| O2 | `oracles` | Exact minimisation over the per-body span of gradient, Jacobi step, neighbour mean, and both histories; with and without NeDO's update |
| O3 | `oracles` | NeDO's update plus exact minimisation over each body's 12 affine modes |
| O4 | `o4-guess` | Five predictors and three oracle guesses |
| O5 | `o5-meanflow` | True average velocity of the preconditioned gradient flow at strides 1 to 64, fitted by the best k-ring-local linear map |
| O6 | `oracles` | NeDO direction with Jacobi length, and the reverse |
| O7 | `o7-anchor` | Accumulated truncation against truncating only the current update, on T1 and T4 |

Left out: the tiny coefficient network of O2 (it is a training run), eigenmode subspaces in O3, the curvature-exponent fit in O6, the gradient-projection variant of O7, and a check for intersections after each solve. E3 uses generated scenes because a T1 scene's time step cannot be changed after it is drawn. VBD has no per-iteration rows, so it is missing from the tolerance and scaling tables.

### Stage 1 results

**E7, cost profile** (64K vertices, JAX on GPU, as multiples of one gradient): energy 0.53, Hessian-vector product 1.06, network at width 96 4.8 (width 48: 1.9, width 32: 1.3), one block-Jacobi pass 8.5, truncation 0.17. These are testbed timings, not CUDA costs. In the paper's CUDA profile the network costs about 1.9 gradients.

**E1 on T1, kill test** (`research/results/e1-t1/summary.md`). Residual ratio, geometric mean over the nine scenes that are not free fall, with cost per timestep in GE (testbed weights) in brackets:

| Iterations | NeDO | Preconditioned CG | Preconditioned L-BFGS (10) | Barzilai-Borwein | Plain CG | VBD |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.13 (29) | 0.13 (53) | 0.11 (53) | 0.15 (47) | 0.28 (10) | 1.8 (42) |
| 10 | 0.017 (58) | 0.022 (105) | 0.021 (106) | 0.045 (95) | 0.096 (21) | 0.60 (85) |
| 20 | 7.5e-4 (116) | 7.3e-4 (211) | 8.3e-4 (214) | 2.6e-3 (189) | 0.013 (41) | 0.084 (169) |
| 30 | 4.0e-5 (174) | 2.4e-5 (316) | 4.7e-5 (325) | 2.3e-4 (284) | 1.8e-3 (62) | 0.014 (254) |
| 50 | 5.9e-7 (291) | 1.2e-7 (526) | 6.4e-7 (557) | 1.2e-6 (473) | 4.2e-5 (103) | 2.4e-3 (423) |

- **Per iteration, NeDO is block-Jacobi-preconditioned nonlinear CG.** The two agree to within 1.7× at every budget, which is inside seed noise. This confirms the reading in section 1 of the shortcomings document with data. NeDO gets there without assembling or solving any Hessian block.
- **Whether NeDO wins at equal cost depends entirely on what the network costs.** At testbed weights (network 4.8 gradients) plain CG at 50 iterations reaches 4.2e-5 for 103 GE while NeDO needs about 170 GE for the same. At the paper's CUDA ratio (network about 1.9 gradients, so NeDO and plain CG cost about the same per iteration) NeDO is 6× to 45× ahead of plain CG from 10 iterations on. Against preconditioned CG the question is what a block pass costs next to a network pass. The cost side of the method (width, aggregation) is therefore as important as the convergence side.
- **NeDO does not exploit easy problems.** On the two free-fall scenes every Jacobi-based method is exact in one iteration (1e-13) and NeDO is at 2e-4 after 10. With those two scenes included, preconditioned CG leads NeDO by 12× at 10 iterations in the geometric mean.
- **Newton-CG is the cheapest method in GE.** Median cost to 1e-4 over the time steps each method solved: Newton-CG 59 GE (2 iterations, every step solved), plain CG 54 (58% of steps), NeDO 145 (73%), preconditioned CG 158 (73%). On the T2 ladder: Newton-CG 641 GE, NeDO 1,120, preconditioned CG 1,870. The design treated Newton-CG as a per-iteration reference only. Caveats: it is the projected reference solver, which knows the resting contacts; detections are not charged; the methods solved different shares of steps.
- **No method failed** on T1. The VBD column carries the caveat from the calibration: VBD starts from its own initial guess.
- The log has XLA "RET_CHECK" messages when compiling the pair-contact scenes. They did not stop or fail any run; their cause is not known.

**E1 on T3, out of distribution** (25 scenes, standard material, 825 to 1,000 vertices; steps the guess already solves are left out). Every first-order method is slow here, NeDO included:

| Iterations | NeDO | Preconditioned CG | Preconditioned L-BFGS (10) | Anderson | Plain CG | Newton-CG |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.29 | 0.34 | 0.24 | 0.15 | 0.41 | 4e-11 |
| 30 | 0.065 | 0.14 | 0.11 | 0.069 | 0.21 | 1e-11 |

NeDO's residual at 10 iterations is 40× worse than on T1 (0.29 against 0.0072), and it degrades in step with preconditioned CG. The limit is the method class (linear convergence, about 0.9 per iteration on these stiffer problems), not generalisation of the network. Plain Jacobi and Chebyshev Jacobi diverge on T3.

**E2, anatomy of energy-raising iterations** (all tiers, 67,600 iterations). 2% to 4% of iterations raise the energy on every tier. Almost all are step-length failures (the update descends and is too long); wrong directions are 0.2% or less beyond the first five iterations, and truncation 0.7% at most. The line scan says the step is off by 2× or more in either direction on about a third of the first five iterations (11% too long, 21% too short) and about 10% to 15% later. Residual ratios by tier at 10 iterations: T1 0.0073, T2 0.36, T3 0.29, T4 0.42.

**Steps the guess already solves.** In free fall the initial guess is the solution. Every classical method leaves it alone (residual put back: 1e-9). NeDO at 10 iterations puts back 1% of the residual the guess had removed, 30× in the worst case, and in the 500-step free-fall rollout it puts back all of it on every step. NeDO's update length comes from a scale carried over from earlier iterations and a direction normalised by the gradient's RMS, so it does not shrink when the gradient is already tiny. The collector now reports these steps in their own table.

**Oracles on T1** (nine scenes that are not free fall; residual ratio, then energy gap over all scenes):

| | 5 iterations | 10 iterations | 20 iterations |
|---|---|---|---|
| NeDO | 0.13, 7e-3 | 0.017, 6e-5 | 7.4e-4, 7e-8 |
| O1: exact step length per body | 0.14, 7e-3 | 0.015, 6e-5 | 6.0e-4, 2e-8 |
| O2: best update in the quasi-Newton span | 0.061, 8e-5 | 0.013, 1e-6 | 1.9e-3, 3e-8 |
| O2 with NeDO's update added to the span | 0.059, 7e-5 | 0.010, 7e-7 | 1.6e-3, 2e-8 |
| O3: NeDO plus exact affine correction | 0.27, 1e-2 | 0.014, 4e-5 | 4.2e-4, 8e-9 |
| O6: NeDO direction, Jacobi length | 0.28 | 0.21 | 0.19 |
| O6: Jacobi direction, NeDO length | 0.33 | 0.12 | 0.022 |

- **O1:** a perfect scale per body buys 1.1× to 1.2×. Scale prediction is not the bottleneck on these scenes.
- **O2:** the best combination of gradient, Jacobi step and history removes 60× to 90× more energy than NeDO at 5 and 10 iterations, and 2× in residual at 5. Adding NeDO's own update to the span changes little. At 20 iterations the greedy combination is behind in residual. The headroom is at small budgets.
- **O3:** a per-body affine correction buys at most 1.8×, and hurts at 5 iterations. These meshes have under 1,100 vertices, so this says nothing yet about a coarse correction at scale.
- **O6:** swapping either the length or the direction for the Jacobi one is much worse. The network's direction and length are tuned to each other.

**O4, initial guess** (same scenes, residual ratio):

| Guess | 5 iterations | 10 iterations | 20 iterations |
|---|---:|---:|---:|
| Adaptive (production) | 0.13 | 0.017 | 7.5e-4 |
| Constant acceleration | 0.070 | 0.010 | 4.8e-4 |
| Inertial | 0.41 | 0.051 | 2.2e-3 |
| Oracle, 30% of the error left | 0.038 | 5.1e-3 | 2.2e-4 |
| Oracle, 10% left | 0.013 | 1.7e-3 | 7.7e-5 |

The final residual is proportional to the initial error at every budget: starting 10× closer ends 10× closer, which is worth about seven NeDO iterations. A constant-acceleration predictor, which costs nothing, already gives 1.6× to 1.9×. Of everything measured, the initial guess is the largest lever at small budgets.

**E4, safeguard** (same-state, T1): an energy check with a halving or Jacobi fallback changes the residual by under 10% at up to 20 iterations and costs 5% to 20% more GE. At 30 iterations the every-iteration halving check is 1.9× worse. It does not hurt the rate, and on these scenes it has nothing to fix. The free-rollout half is in the safe-range table below.

**O5, mean-flow bound** (T1). Share of a timestep's energy gap closed by one stride:

| Stride | Exact flow | Best 0-ring map | 1-ring | 2-ring | 4-ring |
|---:|---:|---:|---:|---:|---:|
| 1 (one Jacobi step) | 0.50 | 0.48 | 0.50 | 0.50 | 0.50 |
| 4 | 0.89 | 0.61 | 0.83 | 0.88 | 0.89 |
| 16 | 0.99 | 0.56 | 0.83 | 0.92 | 0.98 |
| 64 | 1.00 | 0.53 | 0.81 | 0.90 | 0.99 |

A map that reads one ring, as NeDO's network does, can represent a stride of about 4 well and closes 83% of the gap in one pass; beyond that it saturates. Four rings reach 98%. A one-step solve needs more rings, as section 3.4 of the shortcomings document argued; a 1-ring stride of 4 is the realistic target. These are linear fits on meshes under 1,100 vertices.

**O7, truncation anchor.** Truncating only the current update instead of the accumulated displacement changes nothing on T1 and at most 10% on T4, for NeDO and for preconditioned CG. On T4 both are slow (NeDO 0.42 at 10 iterations, 0.056 at 30; preconditioned CG 0.41 and 0.19).

**E6, drift.** On the 500-step cantilever NeDO's scale falls 7× and its residual ratio at 10 iterations goes from 0.31 early to 0.90 late. Whether that is drift of the carried state or the motion settling is not separated yet.

**E5, scaling** (T2 ladders, standard material, 300-iteration budget, `research/results/e5-scaling/summary.md`). Median iterations to a residual ratio of 1e-2 on the twisted bar:

| Vertices | NeDO | Preconditioned CG | Preconditioned L-BFGS (10) | Anderson | Newton-CG |
|---:|---:|---:|---:|---:|---:|
| 825 | 51 | 69 | 74 | 72 | 1 |
| 5,265 | 92 | 134 | 151 | 114 | 1.5 |
| 37,281 | 203 | 264 | 289 | 150 | 2 |
| Exponent | 0.36 | 0.35 | 0.36 | 0.19 | 0.18 |

NeDO's iteration count grows as vertices^0.36, the same as preconditioned CG and close to the 1/3 expected of a Krylov method in 3D. It needs about 1.3× fewer iterations than preconditioned CG at every size. At 37K vertices that is 200 iterations for two digits, and on the cantilever and drop ladders no first-order method reaches 1e-2 within 300 iterations at the largest size. Mesh dependence is confirmed, and at production sizes it dominates everything else measured here.

**E3 and E4, safe range in free rollouts** (seven generated scenes, 100 steps; a rollout is unsafe if any timestep ends with more energy than its initial guess). Unsafe scenes out of seven:

| | Budget | 1/30 s | 1/60 s | 1/120 s | 1/300 s |
|---|---:|---:|---:|---:|---:|
| NeDO | 3 | 5 | 4 | 2 | 1 |
| NeDO | 5 | 2 | 0 | 0 | 0 |
| NeDO | 10 | 2 | 0 | 0 | 0 |
| NeDO | 20 | 2 | 1 | 0 | 2 |
| NeDO with halving check | 3 | 4 | 0 | | |
| NeDO with halving check | 5 | 3 | 0 | | |
| Preconditioned CG | 5 | 4 | 2 | 0 | 1 |
| Preconditioned L-BFGS (10) | 5 | 3 | 1 | 0 | 0 |

No rollout of NeDO or the classical methods went non-finite. At 1/60 s NeDO's smallest safe budget is 5 iterations, and the every-iteration energy check brings it to 3. At 1/30 s nothing is safe on every scene and the check does not help. NeDO is at least as safe as the classical methods at the same budget. The criterion is strict: one energy-raising timestep in 100 marks a rollout unsafe.

**Not trusted yet:**

- VBD on T2 to T4. It ends timesteps the guess already solves with the full residual of the previous position, which it did not do on T1. That points at how the suite drives VBD on generated scenes, not at VBD.
- VBD in the free rollouts is unsafe on nearly every scene and fails on `T4-stack3` at 1/30 s with a contact-incidence overflow; same caveat as above.
- T2 at 5 iterations: the geometric mean (17) is dominated by one scene's steps that are 1e8 worse than the guess; not diagnosed.

**References:** all regenerated references are at 2e-6 or better. `T3-long-rest` reports 0.93 on late steps, but that is the ratio of two rounding-level numbers: the body is at rest, so the residual it starts from is already at the floor. The reference report now guards against this. Residual ratios on that scene's late steps are noise for every solver; read its energy columns instead.

### Results after stage 1 (2026-12-08)

- **Lagged preconditioned CG dominates our NeDO without contact** (`e1-lagged`). Building the block-Jacobi inverse once per time step loses nothing in convergence and costs about 2.06 GE per iteration. On T1: 7.7e-4 at 10 iterations for 29 GE against NeDO's 0.0072 for 58 GE; median cost to 1e-4 is 39 GE against 145. This supersedes D1's table below: the classical base to beat is lagged CG, and the network would need to cost under about 0.6 gradients to tie.
- **Under contact NeDO has a per-iteration edge.** On T4 at 30 iterations NeDO reaches 0.054 and lagged CG 0.18. At equal testbed cost lagged CG is still slightly ahead; at the paper's CUDA network cost NeDO is ahead by about 2×.
- **Coarse-grid oracle** (`o3-coarse-bars`, `o3-coarse-drops`). At 37K vertices the twisted bar needs 203 iterations to 1e-2 with NeDO alone and 52, 29 and 21 with a 4-, 8- and 16-cell grid; the cantilever goes from over 300 to 82, 41 and 27. The growth exponent falls from 0.36 to 0.13-0.21 at 16 cells. On the drop ladder the gain is small (contact-limited). The first run of this oracle was invalid: fed the corrected step as update history, the shipped network raised the energy by orders of magnitude; the wrapper now tells the network only its own part was applied. The stage 1 affine oracle (O3) had the same feedback and is being rerun (`o3-affine`).
- **The authors' implementation differs from ours** (history 1, local frames, a projection layer, bounded outputs). See `architecture-review.md`, which also holds the literature review and the candidate architectures.
- **Trainings:** the five priority-1 runs were stopped at 265K to 285K steps; their 250K checkpoints are being screened (`v1-screen`). The width result no longer decides D1.

- **Width screen** (`v1-screen`, 250K checkpoints, residual ratio on T1 at 10 and 30 iterations). Width 96, two seeds: 0.013 and 0.010; 2.1e-5 and 1.3e-5. Width 48: 0.015 and 0.013; 3.6e-5 and 2.3e-5, inside seed noise, and also inside it on T4. Width 32: 0.016 and 0.024; 5.0e-5 and 1.4e-4, which fails the screen at 20 iterations and beyond and on T4. Width 48 is free (network 4.8 to 1.9 gradients); width 32 is not.
- **Lagged CG at scale** (`e5-lagged`, `e1-t3-lagged`). Its iteration counts equal the per-iteration rebuild on every T2 and T3 scene. Median cost to 1e-2 on the T2 ladder: lagged CG 285 GE, Newton-CG 398, NeDO 503. On T3 NeDO is ahead per iteration (0.065 against 0.14 at 30 iterations) and costs 2.5× more per iteration at testbed weights.
- **Affine oracle rerun** (`o3-affine`). With the history fix the gain is 1.2× at 10 iterations and 1.9× at 20, and it is still worse at 5. The stage 1 conclusion for O3 stands.

### Steps 1 and 2 after the architecture review (2026-12-08)

Full tables, method descriptions and limits are in `architecture-review.md`, sections 7 and 8. Experiments are in `manifest.py` under the names given.

**Step 1: lagged CG or lagged Barzilai-Borwein with a coarse-grid correction built once per time step, no training** (`s1-bars`, `s1-drops`, `s1-t3`, `s1-small`, `s1-t4`; methods `pncg-lag-cN`, `bb-lag-cN`).

- T2 bars at 37,281 vertices, to a residual ratio of 1e-2: NeDO over 300 iterations (cantilever) and 203 (twist); lagged CG with 8 cells 58 and 32 iterations, 243 and 189 GE with the coarse set-up charged at one Hessian-vector product per coarse unknown, 129 and 75 GE without it.
- Not mesh-independent: with a fixed grid, iterations grow with exponent about 0.34.
- T3: lagged CG with 4 cells reaches 4.0e-4 at 30 iterations for 153 GE; NeDO 0.066 for 174 GE.
- T1: lagged BB with no coarse grid reaches 5.6e-6 at 30 iterations for 38 GE; NeDO 8.3e-6 for 174 GE.
- T4: with 24 coarse unknowns a body, lagged CG reaches 3.9e-3 at 30 iterations; NeDO 0.068; lagged CG alone 0.19. NeDO's edge on these scenes was whole-body motion.
- T2 drops at 8,000 and 64,000 vertices: no gain. Those steps are limited by contact.
- Lagged BB with a coarse grid went non-finite on two scenes (T3 drop at Poisson ratio 0.499, T2 drop at 64,000 vertices). Lagged CG did not.

**Step 2: learned coefficients on that iteration, trained through whole solves** (`reference-tr`, `lc-train`, `lc-train-c2`, `lc-eval`, `lc-eval-c2`, `lc-eval-t3t4`, `lc-eval-t4`, `lc-eval-c2-t4`; methods `lc:LABEL=PARAMS`, `lc-cN:LABEL=PARAMS`; new tier TR for training scenes).

- Without a coarse grid: no gain over lagged BB beyond seed noise, and worse beyond the trained budgets.
- With a 2-cell grid, on T1: 1.9× to 3.6× better than lagged BB on the same grid, and level with lagged CG per iteration at 5 and 10 iterations for half the cost per iteration. On T3: 1.4× to 1.9×. On T4: no reliable gain.
- One seed, 4,000 steps, about 15 minutes of training each.

**Flow-matching gate, no training** (`fg-bars`, `fg-contact`; command `flowgate`). Failed: at 37,281 vertices a map reading k rings can take a stride of about k Jacobi steps, not the 4 per ring that O5 found on small meshes; the gradient flow is slower than lagged CG; and under contact one truncated stride cannot follow many small truncated steps. V7 stays untrained. Side finding: re-detecting the contact set and re-anchoring the truncation every unit of flow time is worth 2× to 7× in residual on the stacks and up to 1.75× on the drops. Review section 9.

**What changes in the decisions below.** D1's base to beat is now lagged CG or BB with a coarse space, not lagged CG alone. The stage 2 trainings of NeDO variants (width, history) no longer address the largest measured gap. The next experiments are a coarse space that is assembled instead of probed and that scales with the mesh, the same comparison against the authors' weights, and the contact-limited drops.

### Decisions from stage 1

The rules are in section 10. "Seed noise" is the C2 threshold: 1.5× at 10 iterations or fewer, 2× at 20 or more.

**D1, learned edge: marginal, and it depends on network cost.** The rule asks for r, the GE to 1e-4 of the best classical one-gradient method over NeDO's. Per iteration NeDO ties preconditioned CG, so r is set by cost weights alone:

| Comparison on T1 | r |
|---|---:|
| Plain CG over NeDO, testbed weights (network 4.8 gradients) | 0.6 |
| Plain CG over NeDO, network at the paper's CUDA ratio (1.9) | 1.2 |
| Plain CG over NeDO at width 32 (1.3), if the rate holds | 1.5 |
| Preconditioned CG over NeDO, testbed weights (block pass 8.5) | 1.8 |

Every value is below 2. By the rule, the paper must rest on a much cheaper network (V1, V2). The r-below-1 branch applies at testbed weights: plain CG and Newton-CG are the bases a learned method has to beat. T2 gives the same picture: NeDO needs 1.3× fewer iterations than preconditioned CG, inside seed noise.

**D2, cause of bad steps: step length.** Wrong directions are 0.2% of iterations or less and truncation 0.7% at most. V4 (convex potential) is not trained and the O7 truncation variants are not pursued. The rule's remedy is the safeguard and step control. The safeguard is adopted as a wrapper. Step control is not: an exact step length per body gains only 1.1× to 1.2× (O1).

**D3, ranking of the speed levers.**

1. **Time step.** NeDO is safe at 5 iterations and 1/60 s on all seven scenes, which is five times fewer solves and detections per frame than the paper's 1/300 s. 1/30 s is unsafe for every method.
2. **Cost per iteration.** Width 32 cuts an iteration from 5.8 to 2.3 GE at testbed weights, 2.5×, if accuracy holds.
3. **Iterations at a small budget.** A better initial guess gives 1.6× to 1.9× in residual for free and up to 10× with a perfect predictor; the quasi-Newton span gives 2× in residual at 5 iterations; the energy check moves the smallest safe budget from 5 to 3.
4. **Iterations at scale.** Unranked, and potentially the largest: about 200 iterations for two digits at 37K vertices. No oracle has bounded a coarse correction at that size.

**D4, entry to stage 2.** Applying "the oracle improves GE to 1e-4 by 1.5×, or removes failures", and each variant's own condition in section 8:

| Variant | Condition | Met? | Decision |
|---|---|---|---|
| V0 baseline seed | C2 calls for it | Yes: the Adam pair differs in learning rate | Train |
| V1 smaller networks | Always | Yes, and D1 depends on it | Train |
| V2 coefficient network | O2 recovers most of NeDO's gain | Yes at 5 and 10 iterations (2× and 1.3× better residual, 60× to 90× in energy); no at 20 (2.6× behind). It does not improve GE to 1e-4 | Train, as a small-budget and cost variant |
| V3 curvature input | O6 shows a gain in some regime | No: both swaps are worse at every budget | Not trained; the Jacobi step goes into V2's basis |
| V4 convex potential | E2 blames direction | No | Not trained |
| V5 training changes | Budgets below 10 unsafe or slow for reasons other than direction | Yes: 3 iterations unsafe at 1/60 s; early steps mis-scaled | Train the input half (index and budget); defer the unrolled loss |
| V6 robust normalization | Failures on contrast or contact scenes | Partly: none on contrast; the put-back failure on already-solved steps | Fallback if V2 does not fix put-back |
| V7 stride network | O5 shows a useful stride | Yes, stride 4 with one ring | Deferred: similar headroom to V2, larger change to training, linear bound on small meshes only |
| V8 acceleration around VBD | Classical ahead when easy, NeDO ahead when stiff | First half yes; second half marginal (2.2× on T3 at 30 iterations, a tie on T1) | Not trained; covered by V2 with the Jacobi step |
| V9 subspace correction | O3 shows a large gain on T2 | Not tested on T2 | Run the oracle first |

Not in the design's table: the initial guess. O4 makes it the largest lever at small budgets, so the constant-acceleration predictor is added as a no-training switch on every variant, and a learned predictor is a candidate once it has been checked in free rollouts with contact.

### Stage 2 selection

All runs use the shipped optimizer setting (Adam, 3e-4), the screening length of 250K steps (about 2 hours on linbox01 when free) and seeds 0 and 1, except V0.

| Priority | Run | Change | Code needed | Runs | Advances if |
|---:|---|---|---|---:|---|
| 1 | V0 | Shipped configuration, seed 0, 500K steps | None | 1 | Always |
| 1 | V1-w48, V1-w32 | Latent width 48 and 32 | None (`--width`) | 4 | Within seed noise of width 96 at 5 to 30 iterations on T1 and T3 |
| 2 | V1b-w48-x1 | Width 48, aggregation block at 1× | Network option | 2 | Same |
| 2 | V2a | Per-vertex weights over gradient, neighbor mean and both histories; invariant inputs | Network factory and feature builder | 2 | Within seed noise of width 96 at 5 and 10 iterations with at least 5× fewer multiply-adds |
| 2 | V2b | V2a with the block-Jacobi step in the basis | Same | 2 | More than 1.5× better than width 96 at 5 and 10 iterations, and residual put back under 1e-6 on already-solved steps |
| 3 | V5a | Iteration index and budget as inputs | Feature builder | 2 | More than 1.5× better at 5 iterations, or safe at 3 iterations and 1/60 s without the check |

That is 13 runs. The five priority-1 runs need no code change.

As launched, every run uses the 500K-step cosine schedule of the shipped run and is screened at its 250K checkpoint. The learning rate decays over the whole run, so a run of 250K steps would end fully annealed and would not compare with the calibration's 250K checkpoints. A run that fails the screen is stopped at 250K; one that passes continues to 500K at no extra setup. The trainings run from the suite's own copy of the working tree, which may differ from the tree the shipped checkpoint was trained from; V0 doubles as the check on that.

Evaluated on every checkpoint with no training: the constant-acceleration guess, the halving energy check, the E3 safe-range map at 1/60 s and 1/30 s, and the E7 cost of the network.

One more oracle runs alongside on linbox03 (`o3-coarse-bars`, `o3-coarse-drops`): NeDO's update followed by one exact Newton step over the trilinear modes of a coarse grid, on the T2 ladder (the at-scale half of O3). The grid has 4, 8 or 16 cells along a bar (60, 108 or 459 modes) and 2 or 4 along a block (81 or 375 modes). Same budget and stopping rule as `e5-scaling`, which supplies the uncorrected baseline. It decides V9 and whether the scaling gap can be closed without a hierarchy in the network.

The two or three finalists for stage 3 are expected to be the best V1 or V2 network, with the guess and the check, and a coarse correction if the oracle supports one.

## 1. What the suite must decide

| ID | Decision | Settled by |
|---|---|---|
| D1 | Does a learned solver have an edge over the best classical one-gradient method? If not, the premise fails. | E1 |
| D2 | Why does NeDO take bad steps: direction, step length, or truncation? This picks the fix. | E2, E4, O7 |
| D3 | Where is the speed headroom: fewer steps per frame, fewer iterations, or cheaper iterations? | E3, E5, E7, oracles |
| D4 | Which two or three architectural changes are worth training at full length? | Oracles, then stage 2 |
| D5 | Is the combined method strong enough to freeze and port to CUDA? | Stage 3 scorecard |

The suite ends with a one-page decision memo answering D1 to D5.

## 2. Design principles

- **Gates before training.** Stage 1 needs no training and can end the project's premise (D1) or redirect it (D2). It runs first.
- **Headroom before architecture.** For each proposal there is an oracle experiment that bounds what it could gain if it worked perfectly. A proposal with little headroom is not trained.
- **Same-state comparison.** The current evaluation lets each solver roll its own trajectory, so from the second step on the solvers are solving different problems (`evaluate.py` says so). The suite records one reference trajectory per scene and evaluates every solver from the same recorded states. Rollouts are used only for stability questions.
- **Hardware-independent costs.** Methods are compared in gradient-evaluation equivalents and multiply-adds, not JAX wall time (5.2). Wall time is recorded but used only for the cost model.
- **Noise is measured first.** The paper's ablation differences are within apparent seed noise. No variant is declared better unless its gain exceeds the seed spread measured in C2.
- **Every run is reproducible from its directory:** configuration, git commit, seed, host, and raw per-iteration rows.

## 3. Resources and constraints

State of the hosts when checked on 2026-12-06. All three GPUs are shared with other users, so this will change.

| Host | GPU at time of check | Disk free | Notes |
|---|---|---|---|
| linbox01 | 100% utilization, 13.4 of 24.6 GB used by another user's job | 175 GB (90% full) | Fast host; 45 training steps per second when free |
| linbox02 | 50% utilization, 1 GB used | 37 GB (98% full) | Not usable for results until disk is freed |
| linbox03 | 5% utilization, 22.7 of 24.6 GB in use | 802 GB | About 10× slower per device call (host latency) |

Consequences for the design:

- Plan for about one concurrent job on linbox01 and one on linbox03, not six. Every launch starts with a preflight check of GPU memory and disk.
- linbox03's latency penalizes jobs made of many small device calls (training) and matters less for jobs made of few large ones. It takes reference solutions, large-mesh scaling runs and oracle computations. Training goes to linbox01.
- Two JAX processes share a GPU only with `XLA_PYTHON_CLIENT_MEM_FRACTION=0.45`, and only when the other user's job leaves room.
- Nothing compute-heavy runs on the local Mac.

Existing assets that the suite reuses:

- Four completed 500,000-step trainings: Adam and the paper's optimizer (Muon), seeds 0 and 1, with a checkpoint every 10,000 steps (`~/nedo-runs` on linbox01 and linbox03).
- The shipped checkpoint `assets/nedo/nedo.eqx`.
- VBD with optional Chebyshev acceleration and line search, as a baseline.

## 4. Benchmark scenes

One fixed, versioned set, generated once from seeds and stored. Four tiers.

**T1, in distribution.** The twelve held-out scenes the current evaluation uses (two of each kind: cantilever, pulled bar, twisted bar, drop on plane, drop on sphere, stacked bodies).

**T2, scale ladder.** Cantilever, twisted bar and drop on plane at about 1K, 8K, 64K and, if memory allows, 500K vertices, at fixed physical size and material. These scenes need no mesh-to-mesh pair detection (the plane is an analytic collider), so host-side detection does not limit their size.

**T3, out of distribution.** One factor changed at a time from a T1 scene:

- Poisson's ratio 0.45, 0.49, 0.499;
- time step 1/30 s;
- stiffness contrast 100× and 10,000× between segments; density contrast 100×;
- graded meshes (element size varying 10× along the body) and an unstructured mesh (`examples/beam.msh`);
- the same scene under ten random rigid rotations, and under a change of length and mass units;
- rollouts of 500 steps, including a body in free fall and a body at rest.

**T4, contact-rich.** Stacks of 3 and 10 bodies, a body dropped into a spherical container, and a pile of 20 small bodies. Sized so host-side detection still completes in reasonable time; the upper limit is found in stage 0.

**Reference data per scene.** A float64 trajectory solved to a relative residual of 1e-10 with Newton-CG (falling back to VBD run to tolerance), saved with the per-step minimum energy. All same-state experiments start from these states, and energy gaps are measured against these minima.

## 5. Metrics and cost accounting

### 5.1 Per-iteration trace

Every solver in the suite writes one row per iteration:

- RMS gradient before and after the update, and energy above the reference minimum;
- inner product of the gradient with the proposed update and with the applied update, globally, plus the fraction of vertices where each is non-negative;
- the energy-minimizing step length along the proposed update divided by the step taken (a five-point line minimization);
- truncation: fraction of vertices truncated, smallest factor;
- NeDO's scale per body;
- counts of gradient, energy, Hessian-vector and Hessian-block evaluations.

### 5.2 Cost units

- **Gradient-evaluation equivalent (GE).** One gradient of the incremental potential is 1 GE. The cost of an energy evaluation, a Hessian-vector product, and a per-vertex Hessian-block assembly with its 3×3 solves are each measured once as a ratio to a gradient (E7) and then charged at that ratio.
- **Network cost.** Multiply-adds per vertex per iteration, computed from the architecture, and the number of passes over the mesh.
- **Projected frame cost.** steps per frame × (iterations × per-iteration cost + detections × detection cost), with component costs from the paper's profile until CUDA numbers exist.

### 5.3 Summary metrics

- GE to reach relative residuals of 1e-2, 1e-4 and 1e-6 from a recorded state (geometric mean over states, bootstrap interval over scenes).
- Fraction of remaining energy removed per iteration.
- Smallest safe budget: the smallest iteration count at which no step of a 200-step rollout increases the residual or fails.
- Largest stable time step at a budget of 10.
- Failure rate on T3.

## 6. Stage 0: infrastructure and calibration (days 1 to 2)

| ID | Item | Output |
|---|---|---|
| I1 | Benchmark generator and reference trajectories (section 4) | Scene files and reference data on linbox03 |
| I2 | Trace driver: one iteration loop built from `propose_update`, `dat.truncate_displacement` and `variational_energy`, so no change to `solver.py` is needed | Rows as in 5.1 |
| I3 | Job runner: manifest of runs, preflight check, rsync of the working tree, detached launch, results under `~/nedo-runs/suite/<experiment>/<run>/` | One command per experiment |
| I4 | Collector: rsync results back, build tables and plots | `research/results/` |
| C1 | Training-length calibration: evaluate the existing checkpoints at 50K, 100K, 150K, 250K and 500K steps for all four existing runs | The shortest training length whose ranking of runs matches the final ranking; this becomes the screening length |
| C2 | Seed noise: the spread between seeds 0 and 1 of the existing Adam and Muon runs on every summary metric; one more baseline seed if the two disagree widely | The smallest effect the suite can detect |
| C3 | Size limits: largest T2 and T4 scenes that fit in 10 GB of GPU memory and finish in reasonable time | Final scene sizes |

C1 and C2 need no new training.

## 7. Stage 1: gates and headroom, no training (days 2 to 6)

### 7.1 Gates

**E1. Kill test: classical baselines.** On T1, T2 and T3, from the same recorded states, with the same truncation:

- preconditioned gradient descent with a Barzilai-Borwein step (one gradient per iteration, the closest classical analogue of NeDO);
- nonlinear CG (Polak-Ribière with restart), with and without a block-Jacobi preconditioner;
- L-BFGS with memory 3 (matching NeDO's history) and 10, with a block-Jacobi initial matrix;
- Anderson acceleration (memory 3) on block-Jacobi steps;
- Chebyshev-accelerated block Jacobi;
- VBD with and without Chebyshev acceleration;
- Newton-CG as the per-iteration reference.

Line searches are charged in GE. Output: residual against GE for every method, and GE to tolerance.

**E2. Descent anatomy of the shipped checkpoint.** On all tiers, at budgets 5, 10, 20 and 30, classify every iteration that increases the energy:

- *wrong direction*: the proposed update has a non-negative inner product with the gradient;
- *wrong length*: the direction descends but the step is more than twice the energy-minimizing length;
- *truncation*: the proposed update descends and the applied one does not.

Break the counts down by iteration index, time step, stiffness-to-inertia ratio and scene kind.

**E3. Safe operating range.** Rollouts of 200 steps on T1 and T4 over budgets {2, 3, 5, 8, 10, 20, 30} × time steps {1/30, 1/60, 1/120, 1/300}, for NeDO, VBD and the best two methods from E1. Output: a failure map and the cheapest safe setting per 60 Hz frame for each solver, in GE.

**E4. Safeguard as a wrapper.** The shipped checkpoint with an energy check and a fallback, with no retraining. Variants: fallback to a block-Jacobi step or to a halved scale; check every 1, 2 or 4 iterations. Output: change in the smallest safe budget, overhead in GE, and whether the asymptotic rate suffers as the paper's line-search experiment suggests.

**E5. Scaling.** Iterations to 1e-4 against vertex count on the T2 ladder and against stiffness-to-inertia ratio, for NeDO and the E1 methods. Fit the exponent. Output: whether NeDO scales like CG, and how large the gap to a mesh-independent method is at 64K vertices.

**E6. Structural probes.** Direct tests on the network, cheap:

- equivariance error: rotate the input features and compare with the rotated output;
- unit covariance: rescale lengths, masses and energies in a scene and compare trajectories;
- hidden-state drift: the scale per body over the 500-step rollouts;
- the T3 one-factor sweeps (Poisson's ratio, contrast, graded meshes).

**E7. Cost profile.** At 64K vertices on the GPU, time each component separately: gradient, energy, Hessian-vector product, Hessian-block assembly and solve, network at widths 96 and 32, truncation. Output: the GE ratios of 5.2 and an indicative breakdown.

### 7.2 Oracles: how much each proposal could gain

Each oracle uses information a real solver would not have. It gives an upper bound, cheaply.

| ID | Proposal bounded | Oracle |
|---|---|---|
| O1 | Better scale prediction; step control (3.5) | Exact line search per body along NeDO's direction |
| O2 | Quasi-Newton coefficients (4, item 8) | Best per-body mixing of the basis {gradient, gradient history, update history, neighbor mean, block-Jacobi direction}, fitted to the Newton step in the Hessian norm. Then a tiny network on rotation-invariant inputs, trained by regression on recorded states (minutes), predicting per-vertex weights |
| O3 | Global correction and coarse level (4, items 10 and 5) | Add an exact minimization over a small subspace each iteration: per-body affine modes, then the lowest 8 and 32 eigenmodes |
| O4 | Learned initial guess (4, item 11) | Start a fraction of the way to the reference solution (1, 0.3, 0.1 of the initial error), and with constant-velocity and constant-acceleration predictors |
| O5 | MeanFlow stride (3.4) | Integrate the preconditioned gradient flow finely to get the true average velocity at several strides; fit it with a regressor restricted to a 1-, 2- or 4-ring neighborhood. The stride at which the fit degrades is the largest a local network can represent |
| O6 | Curvature input (4, item 1) | Replace the length of each vertex's NeDO update with the block-Jacobi length, keeping its direction, and the reverse. Also fit the paper's curvature exponent per iteration and per stiffness regime to see where the network fails to infer curvature |
| O7 | Contact-aware input and truncation (4, item 9; 6.5) | Under identical proposals compare three variants: truncating the accumulated displacement (current), truncating only the current update, and removing gradient components that point into active planes. Count stalls, and check every result for intersections |

Output of each oracle: the change in fraction of remaining energy removed per iteration and in GE to 1e-4, against the unmodified checkpoint.

## 8. Stage 2: trained variants (days 6 to 12)

Which variants are trained is decided by stage 1 (section 10). The decision is recorded under "Stage 2 selection" in the Status section; the table below is the original design. Each is trained at the screening length from C1 with two seeds, then evaluated with the same traces and summary metrics as the baseline.

| ID | Variant | Trained if |
|---|---|---|
| V0 | Baseline, one extra seed if C2 calls for it | Always |
| V1 | Smaller networks: width 32 and 48, aggregation expansion 1× and 2× | Always; this is the cost side of the result |
| V2 | Quasi-Newton coefficient network on invariant inputs | O2 recovers most of NeDO's per-iteration gain |
| V3 | Curvature input: block-Jacobi direction as an input, and a diagonal-only version | O6 shows a gain in some regime |
| V4 | Convex per-vertex potential (3.2), with and without an external momentum term with restart | E2 attributes bad steps to direction |
| V5 | Training changes: unrolled loss over 2 and 4 iterations; iteration index and budget as inputs | E3 shows budgets below 10 are unsafe or slow for reasons other than direction |
| V6 | Robust normalization: direction plus log-magnitude | E6 or E2 shows failures on high-contrast or contact scenes |
| V7 | Stride-conditioned network with the average-velocity target (3.4) | O5 shows a useful stride of several iterations |
| V8 | Learned acceleration around block-Jacobi or VBD steps (4, item 2) | E1 shows classical methods ahead in the easy regime and NeDO ahead in the stiff one |
| V9 | Subspace correction added to the best network | O3 shows a large gain on T2 |

Changes that need no training (safeguard, truncation variant, subspace correction as an add-on) are evaluated on every trained variant at no extra training cost.

## 9. Stage 3: finalists (days 12 to 14)

- Combine the two or three best changes into one method. Train it at full length with three seeds, together with a full-length baseline with three seeds (two already exist).
- Evaluate on all four tiers with every summary metric, the E3 operating-range map and the E5 scaling fit.
- Compute the projected frame cost against NeDO for the T2 and T4 scenes.
- Record three candidate demonstration scenes where the baseline fails or needs a large budget and the new method does not.
- Write the decision memo.

## 10. Decision rules

The thresholds are proposals, to be adjusted once C2 gives the noise level.

**D1, from E1.** Let r be the GE to 1e-4 of the best classical one-gradient method divided by NeDO's, as a geometric mean over T1 and T2.

- r of 2 or more: the learned edge is real. Continue as planned.
- r between 1 and 2: the edge is marginal. The paper must rest on a much cheaper network (V1, V2) or on the hybrid (V8).
- r below 1: a classical method wins. The learned solver is kept only where an oracle shows headroom over that method, and the classical method becomes the base that learning accelerates.

**D2, from E2.** The category holding the majority of energy-increasing steps decides: direction leads to V4; length leads to the safeguard and step control; truncation leads to the O7 variants.

**D3, from E3, E5 and E7.** Rank the three levers by projected frame-cost reduction: larger time step, smaller safe budget, cheaper iteration. The paper's speed claim is built on the largest.

**D4, stage 2 entry and exit.** A proposal is trained only if its oracle improves GE to 1e-4 by at least 1.5×, or removes failures. A trained variant advances only if it beats the baseline by more than twice the seed spread on at least one summary metric without losing on another by the same margin.

**D5, from stage 3.** Freeze the method and start the CUDA port if the combined method shows at least a 3× lower projected frame cost than NeDO at equal accuracy, or runs safely at a setting where NeDO fails, on T2 and T4. Otherwise retarget to SIGGRAPH Asia 2027.

**Scorecard for the memo.** Each surviving direction is scored on: projected speedup; smallest safe budget and largest time step; failure rate on T3; effect size against seed noise; cost to implement in CUDA; and risk of being published first by the original authors.

## 11. Schedule and compute

| Days | Stage | linbox01 | linbox03 |
|---|---|---|---|
| 1 to 2 | Stage 0 | C1, C2 evaluations | I1 reference trajectories, C3 |
| 2 to 6 | Stage 1 | E1 to E4, E6, O1, O2, O6, O7 | E5, E7, O3, O4, O5 |
| 6 to 12 | Stage 2 | Training, one or two at a time | Evaluation of finished variants |
| 12 to 14 | Stage 3 | Full-length finalists | Full evaluation |

Estimated compute, assuming a screening length of 150,000 steps (about 1.2 hours when the GPU is free):

- Stage 1: about 30 to 40 GPU-hours, mostly reference solutions and the large T2 scenes.
- Stage 2: up to 10 variants × 2 seeds, about 25 GPU-hours of training plus evaluation, if all are triggered. Stage 1 should remove about half.
- Stage 3: about 4 full-length trainings, 16 GPU-hours.

The binding constraint is GPU sharing with other users, not the total. If linbox01 stays occupied, stage 2 stretches; the first response is to cut the screening length further if C1 allows it.

## 12. Code layout and changes to existing code

New code under `research/suite/`, separate from the solver package:

- `scenes.py`: benchmark generator and reference trajectories;
- `trace.py`: the iteration driver and per-iteration rows;
- `baselines.py`: the classical solvers of E1, behind the same `Solver` interface as VBD and NeDO;
- `oracles.py`: O1 to O7;
- `variants/`: networks and feature builders for V1 to V9;
- `run.py`, `collect.py`, `manifest.yaml`: job runner, collector, list of runs.

Changes needed in code the other agent owns, to be coordinated with it:

- `train.py`: accept a network factory and a feature builder by name, so a variant trains with the existing loop. Variants V5 and V7 also need a different loss and are larger changes.
- `build_features` in `solver.py`: allow an alternative feature builder to be passed in (needed for V3, V6).
- No change is needed for stage 1.

## 13. Out of scope, and risks

- **Cloth.** The package has no shell elements. The suite measures volumetric bodies only. Whether the submission needs cloth is a separate decision that this suite does not inform.
- **Absolute timings.** JAX numbers are indicative. The comparison against the paper's timings waits for the CUDA implementation.
- **Fidelity of the baseline.** The reimplementation has 105,028 parameters against the paper's 113,574. If time allows, one run with the alternative layer-normalization placement checks whether the difference matters.
- **Oracles can mislead.** A large oracle gain shows headroom, not that a network can reach it. This is why D4 requires a trained confirmation.
- **Two weeks is tight.** If stage 0 slips past day 3, drop T4 from stage 1 and O4, O5 and V7 first; they inform the least urgent decisions.
