# Architecture review: what could Pareto-dominate NeDO

Written 2026-12-08 from five literature-review agents, the official NeDO pull request for NVIDIA Newton, and the suite's measurements. Sections 7 to 9 were added the same day and report experiments run after the review: a training-free coarse correction (step 1), learned coefficients on top of it (step 2), and a no-training gate for flow matching. Companion to `nedo-shortcomings.md` and `experiment-suite.md`.

Status of the claims:

- **Measurements** are from `research/suite/` on our reimplementation, which differs from the authors' network (section 2).
- **Literature claims** come from agent summaries. The six papers the recommendation rests on were checked against their arXiv abstract pages (section 10); everything else is unchecked, and several entries were read at abstract level only.
- **Cost estimates for proposed designs** are estimates, in gradient-evaluation equivalents (GE; one gradient of the incremental potential is 1 GE).

## 1. The bar moved: a classical method already dominates our NeDO

Preconditioned nonlinear CG that builds its block-Jacobi preconditioner once per time step (`pncg-lag`), on the eleven in-distribution scenes (`research/results/e1-lagged/summary.md`):

| Iterations | NeDO (ours) | Cost, GE | Lagged preconditioned CG | Cost, GE |
|---:|---:|---:|---:|---:|
| 5 | 0.082 | 29 | 0.021 | 19 |
| 10 | 0.0072 | 58 | 7.7e-4 | 29 |
| 20 | 2.5e-4 | 116 | 1.4e-5 | 50 |
| 30 | 8.3e-6 | 174 | 7.9e-7 | 70 |

- Reusing the preconditioner costs nothing in convergence: the per-iteration rebuild reaches 6.2e-4 at 10 iterations and 6.4e-7 at 30.
- Median cost to a residual ratio of 1e-4: lagged CG 39 GE, Newton-CG 59, plain CG 105, NeDO 145. Lagged CG and NeDO solve the same share of time steps (72% and 73%).
- Lagged CG costs about 2.06 GE per iteration (a gradient and a Hessian-vector product) plus 8.5 once. A NeDO iteration would have to cost under about 1.6 GE in total to tie, so the network would have to cost under about 0.6 gradients. Width 32 costs 1.3.
- These eleven scenes include two free-fall scenes, where Jacobi-based methods are exact in one iteration. On the other nine, NeDO and preconditioned CG are level per iteration, and the cost gap alone decides.
- Limits: meshes under 1,100 vertices, testbed cost weights, our reimplementation.

**Contact-rich scenes are the exception.** On the four contact-rich scenes NeDO converges faster per iteration than either form of preconditioned CG, by more than seed noise:

| Iterations | NeDO (ours) | Cost, GE | Lagged preconditioned CG | Cost, GE |
|---:|---:|---:|---:|---:|
| 10 | 0.41 | 58 | 0.42 | 29 |
| 20 | 0.13 | 116 | 0.29 | 50 |
| 30 | 0.054 | 174 | 0.18 | 70 |
| 50 | | | 0.088 | 112 |

At equal cost with testbed weights lagged CG is still slightly ahead (0.088 at 112 GE against 0.13 at 116). With the network at the paper's CUDA ratio of 1.9 gradients, NeDO's 30 iterations cost about 87 GE and it is ahead by about 2×. So the learned update has a real edge under contact, where CG's exact step length along a truncated direction is the wrong length, and none without it.

**The coarse correction, measured** (`research/results/o3-coarse-bars/summary.md`). NeDO followed by one exact Newton step on a coarse grid; median iterations to a residual ratio of 1e-2 and 1e-4 at 37,281 vertices:

| | Twisted bar, 1e-2 | Twisted bar, 1e-4 | Cantilever, 1e-2 | Cantilever, 1e-4 |
|---|---:|---:|---:|---:|
| NeDO alone | 203 | over 300 | over 300 | over 300 |
| 4 cells (60 modes) | 52 | 138 | 82 | 184 |
| 8 cells (108 modes) | 29 | 66 | 41 | 79 |
| 16 cells (459 modes) | 21 | 39 | 27 | 48 |

- The growth exponent with mesh size falls from 0.36 to 0.13-0.21 with 16 cells, on a grid that is not refined with the mesh.
- On the drop ladder the gain is small: at 64K vertices the residual after 300 iterations goes from 0.58 to about 0.015, and at 8K vertices it does not improve. Those time steps are limited by contact, not by smooth error.
- The oracle pays one Hessian-vector product per mode per iteration. The numbers bound what an affordable coarse correction could reach.

This method is published: PNCG (Shen, Cai, Bi, Lv, 2024, https://arxiv.org/abs/2405.08001) is Jacobi-preconditioned nonlinear CG on GPU at a reported 0.25 to 1.2 ms per iteration. NeDO's paper does not compare against it.

## 2. Our NeDO is not the authors' NeDO

The authors' implementation (https://github.com/newton-physics/newton-neural/pull/8, opened 2026-12-08, not merged) differs from ours:

| | Official | Ours |
|---|---|---|
| History | 1 step (9 inputs) | 3 steps (21 inputs) |
| Frame | Per-particle local frame, refitted each iteration | World frame |
| Input limits | All inputs soft-clipped to ±10 | Update history only |
| Block | Residual: projection of the neighbour mean, then a 4× MLP of the vertex's own state, then a final norm | A 4× MLP of the neighbour mean |
| Output | tanh-bounded direction; bounded scale change | Unbounded direction |
| Parameters | 113,380 counted from the code | 105,028 |

The official weights are public. Evaluating them in the suite is the first job: it decides whether sections 1 and 3 hold for the real network.

## 3. What the literature says

**The competitors a reviewer will expect.**

- JGS2 (Lan et al., 2025, https://arxiv.org/abs/2506.06494): a Jacobi-type GPU method that "converges nearly quadratically as Newton's method", using a precomputed correction. Agent-reported: 38 iterations against Newton's 34 on one scene, 1 to 67 minutes of precomputation per asset, rate degrades under barriers. A training-free follow-up (JGS2-GQ, 2026) was seen as an abstract only.
- PNCG, above, and a multilevel-preconditioned variant (MAS-PNCG, arXiv 2604.19892, abstract only).
- VBD with Chebyshev; Newton-PCG with multilevel additive Schwarz (GIPC, StiffGIPC); a Galerkin multigrid for unstructured meshes (Lu et al., TOG 2025, abstract only).

**The open niche.** Every method with near-mesh-independent convergence pays with per-asset precomputation, an assembled Hessian and hierarchy, or fixed topology. Every cheap method is one-ring and mesh-dependent. Nothing found is gradient-only, precomputation-free and multilevel. No learned multilevel solver for nonlinear contact elastodynamics was found, and no learned warm start for it either. Both negatives rest on a handful of searches.

**On learned update rules.**

- History alone cannot beat preconditioned CG on a quadratic; CG is optimal over the Krylov space. A rate gain has to come from a better operator (preconditioner, coarse space), from the start (initial guess), or from cost.
- Greedy one-step training is provably suboptimal for a fixed budget: optimal step schedules take steps that raise the objective (Altschuler and Parrilo; Grimmer), and short-horizon training picks steps that are too small (Wu et al. 2018). Learned step schedules trained by unrolling K steps beat tuned constants with ten training instances (Sambharya and Stellato, https://arxiv.org/abs/2411.15717).
- Structure beats black boxes: forms that vanish at a minimiser and initialise as a classical method (Liu et al. 2023; Castera and Ochs, https://arxiv.org/abs/2405.18222, learned BFGS) are stable and generalise; raw-update networks stall.
- Normalising the network's output is more robust than normalising its input (Harrison et al. 2022). NeDO does the opposite, which is the source of its full-sized step at zero gradient.
- Any rotation-equivariant vector function is a sum of the input vectors weighted by functions of their inner products (Villar et al. 2021). A coefficient network is therefore exactly equivariant and needs only dot products and a tiny scalar MLP.

**On preconditioners.** Learned incomplete factorisations match classical ones in iterations and win only on setup. The transferable result is a learned sparse approximate inverse built once per solve (Yang et al., NeurIPS 2025, https://arxiv.org/abs/2510.27517; agent-reported: two sparse products per iteration, tested on a Neo-Hookean beam). It is a one-ring smoother and does not fix mesh scaling.

**On multilevel methods.** The closest learned analogue pairs a block smoother with a multilevel graph correction and reports far fewer iterations than algebraic multigrid on small 3D elasticity problems; its single-level variant fails in 3D (Liu et al., https://arxiv.org/abs/2511.21491, agent-reported numbers). The coarse Hessian does not need one Hessian-vector product per mode as our oracle uses: for local interpolation it is a sum of per-element blocks and can be assembled in one pass and reused.

**On the initial guess.** A predictor trained alone does not help; one trained through the solver steps that follow it does (Sambharya et al., JMLR 2024). Flow-map methods (MeanFlow, shortcut models) need only the instantaneous velocity, which we have in closed form; nobody has applied them to a solver's relaxation dynamics.

## 4. Candidate designs, ranked

All four start from lagged preconditioned CG, not from NeDO, because that is the method to beat.

**A. Learned coefficients on a preconditioned, two-level iteration.**

- Once per time step: block-Jacobi inverse; a coarse Hessian assembled element by element on a coarse grid and factorised.
- Per iteration: one gradient; a basis of the Jacobi step, the coarse correction, the neighbour mean, the last updates and gradient differences; a tiny network maps the basis's inner products, the iteration index and the budget to mixing coefficients, initialised to the CG values.
- What is learned replaces what CG pays for: the Hessian-vector product for the step length. Target cost about 1.1 GE per iteration against 2.06.
- Training: unrolled over the whole budget (5, 10, 20), energy loss, no converged solutions.
- Why first: it is cheaper than the classical method by construction if it holds CG's rate, equivariant, shrinks with the gradient, and includes the coarse correction the oracle says is worth several-fold.

**B. Predictor trained through the corrector.** One larger network per time step (several rings or a coarse level) corrects the constant-acceleration guess; trained on the energy after the K corrector steps. Our oracle: 10× closer start ends 10× closer.

**C. Learned local preconditioner, once per time step.** Replace the block-Jacobi inverse with a learned sparse approximate inverse. The only local option that changes the rate. Cost about two sparse products per iteration.

**D. Budget-indexed schedule, no network.** A table of step and momentum per iteration and budget for block-Jacobi descent. Zero network cost. This is the floor any network in A must beat.

Set aside: narrowing NeDO (cannot reach 0.6 gradients), learned incomplete factorisations, a per-iteration graph U-Net (best published convergence, on structured scalar problems only, network dominates cost), stride-conditioned flow maps (no precedent; revisit after A).

## 5. Why each could fail

- **A:** the coefficients collapse onto CG and the only gain is the saved Hessian-vector product; a reused coarse Hessian goes stale under rotation or changing contact; truncation clips the coarse step in contact-rich scenes; reviewers read it as classical two-level plus a small network, so it must beat JGS2 and Galerkin multigrid, not only NeDO.
- **B:** the predictor lands in penetration; inputs drift over long rollouts.
- **C:** stays a local smoother; setup may not pay when few iterations are run.
- **D:** overfits one budget, stiffness or time step.
- **All:** unrolled training through stiff energies can explode; contact changes the active set between iterations.

## 6. Next experiments, none needing training

1. Official NeDO weights in the suite.
2. Lagged preconditioned CG on the mesh-size ladder and the out-of-distribution tier. Done: `research/experiment-suite.md`, results after stage 1.
3. Lagged CG plus the coarse correction, built once per step. Done: section 7.
4. Design D fitted by direct optimisation of the table on recorded states.

## 7. Step 1 measured: lagged CG with a coarse correction built once per time step

No training. Code: `research/suite/coarse.py` and `LaggedCG`, `LaggedBB` in `research/suite/classical.py`. Results: `research/results/s1-bars`, `s1-drops`, `s1-t3`, `s1-small`, `s1-t4`.

**The method.** At the first iteration of a time step, build two things and keep them for the whole step:

- the block-Jacobi inverse (one 3×3 block per vertex), as in `pncg-lag`;
- a coarse Hessian on a regular grid of trilinear hat functions over each body's rest bounding box, and its pseudo-inverse.

Each iteration's search direction is the sum of the block-Jacobi step and the coarse-grid Newton step for the current gradient (an additive two-level preconditioner). Two drivers use it:

- `pncg-lag-cN`: nonlinear CG, one gradient and one Hessian-vector product per iteration (about 2.06 GE);
- `bb-lag-cN`: Barzilai-Borwein step length, one gradient per iteration (1 GE), no safeguard.

`N` is the number of grid cells along the body's longest side. Bars get 60, 108 and 459 coarse unknowns for 4, 8 and 16 cells.

**Cost accounting.** The coarse Hessian is built with one Hessian-vector product per coarse unknown and charged that way (1.06 GE each). This is pessimistic: assembling it from element Hessians would cost about one Hessian assembly. Tables give the charged cost and, in brackets, the cost without the coarse set-up. The real cost lies between the two. Applying the coarse inverse (a dense matrix-vector product) is not charged.

### 7.1 Mesh-size ladder (bars, 825 to 37,281 vertices)

Median iterations and cost to reach a residual ratio of 1e-2, at 37,281 vertices, 300 iterations allowed:

| Method | Cantilever, iterations | Cost, GE | Twisted bar, iterations | Cost, GE |
|---|---:|---:|---:|---:|
| NeDO (ours) | over 300 | over 1,450 | 203 | about 980 |
| Lagged CG | over 300 | over 630 | 264 | 553 |
| Lagged CG, 4 cells | 130 | 339 (276) | 77 | 231 (168) |
| Lagged CG, 8 cells | 58 | 243 (129) | 32 | 189 (75) |
| Lagged CG, 16 cells | 30 | 558 (71) | 18 | 533 (46) |
| Lagged BB, 8 cells | 108 | 231 (118) | 40 | 164 (51) |
| Lagged BB, 16 cells | 46 | 542 (57) | 20 | 516 (30) |

To 1e-4 at the same size: lagged CG with 8 cells takes 134 iterations and 401 (286) GE on the cantilever and 99 iterations and 327 (213) GE on the twisted bar. NeDO and plain lagged CG do not get there in 300 iterations.

- The coarse correction turns a problem neither NeDO nor lagged CG solves in 300 iterations into one solved in 30 to 60.
- Against NeDO on the twisted bar the cost falls from about 980 GE to 189 (75): 5× with the pessimistic set-up charge, 13× without it.
- **It is not mesh-independent.** With the grid fixed, iterations to 1e-2 still grow with mesh size: 16, 30, 58 for 8 cells on the cantilever at 825, 5,265 and 37,281 vertices (exponent 0.34), and 8, 16, 30 for 16 cells (0.35). That is the one-third power theory predicts for a one-level smoother over a fixed coarse grid. The coarse grid buys a constant factor of 5 to 10 in iterations, not a flat curve.
- The oracle in section 1 (NeDO plus an exact coarse step, rebuilt every iteration) had exponents of 0.13 to 0.21. The gap between the two says what rebuilding the coarse Hessian inside the step, or a multiplicative instead of additive combination, is worth. Not yet separated.
- The Barzilai-Borwein driver needs about 1.5× to 2× the iterations of CG at half the cost per iteration, so the two are level in cost to 1e-2. To 1e-4 it is less reliable: with 8 cells it fails on the 37,281-vertex cantilever where CG succeeds.

### 7.2 Out-of-distribution tier (24 scenes, 216 to 1,000 vertices)

Geometric-mean residual ratio and median cost per time step:

| Method | 10 iterations | Cost, GE | 30 iterations | Cost, GE |
|---|---:|---:|---:|---:|
| NeDO (ours) | 0.64 | 58 | 0.066 | 174 |
| Lagged CG | 0.30 | 29 | 0.13 | 70 |
| Lagged BB | 0.28 | 18 | 0.078 | 38 |
| Lagged CG, 4 cells | 0.024 | 112 | 4.0e-4 | 153 |
| Lagged BB, 4 cells | 0.033 | 101 | 1.4e-3 | 121 |

- Lagged CG with 4 cells at 30 iterations reaches a residual 160× lower than NeDO at 30 iterations, for less cost (153 against 174 GE). At 10 iterations it is already below NeDO at 30.
- This tier was where NeDO still led lagged CG per iteration. The lead was low-frequency error, which the coarse grid removes.
- Lagged BB with 4 cells produced non-finite positions on the drop at Poisson ratio 0.499 (excluded from its row). The CG driver did not. An unsafeguarded BB step is not robust near incompressibility with contact.
- Caveat: these meshes are small, so 4 cells is 60 to 375 coarse unknowns against 650 to 3,000 degrees of freedom.

### 7.3 In-distribution tier (11 scenes, under 1,100 vertices)

| Method | 10 iterations | Cost, GE | 30 iterations | Cost, GE |
|---|---:|---:|---:|---:|
| NeDO (ours) | 7.2e-3 | 58 | 8.3e-6 | 174 |
| Lagged CG | 7.7e-4 | 29 | 7.9e-7 | 70 |
| Lagged BB | 1.9e-3 | 18 | 5.6e-6 | 38 |
| Lagged CG, 2 cells | 5.9e-4 | 67 | 4.2e-8 | 109 |
| Lagged BB, 2 cells | 2.5e-3 | 57 | 3.1e-7 | 77 |

- Lagged BB without a coarse grid, one gradient per iteration, matches NeDO's residual at 30 iterations (5.6e-6 against 8.3e-6) for 38 GE against 174. It is the cheapest method measured that keeps up with NeDO on these scenes.
- On meshes this small the coarse grid does not pay under the pessimistic charge at 10 iterations, and pays from about 20.

### 7.4 Drop ladder (1,000 to 64,000 vertices): no gain where contact limits the step

Residual ratio after 300 iterations:

| Vertices | Lagged CG | 2 cells | 4 cells |
|---:|---:|---:|---:|
| 1,000 | 3.3e-5 | 2.5e-5 | 2.2e-5 |
| 8,000 | 0.084 | 0.110 | 0.104 |
| 64,000 | 3.0e-3 | 2.6e-3 | 2.4e-3 |

- At 1,000 vertices the coarse grid cuts iterations to 1e-4 from 95 to 27 (2 cells) and 16 (4 cells).
- At 8,000 and 64,000 vertices it changes nothing. This agrees with the oracle: those time steps are limited by contact (truncation and a stale contact set), not by smooth error.
- Lagged BB with 4 cells went non-finite at 64,000 vertices.

### 7.5 Contact-rich tier

Four scenes (stacks of 3 and 10 bodies, a pile of 20, a bowl), 375 to 1,280 vertices. One grid per body: 1 cell is the 8 corners of the body's bounding box (24 unknowns a body, which contain its rigid and affine motions); 2 cells is 81 unknowns a body. Geometric-mean residual ratio and median cost per time step (NeDO from `e2-anatomy`):

| Method | 10 iterations | Cost, GE | 20 iterations | Cost, GE | 30 iterations | Cost, GE |
|---|---:|---:|---:|---:|---:|---:|
| NeDO (ours) | 0.44 | 58 | 0.14 | 116 | 0.068 | 174 |
| Lagged CG | 0.41 | 29 | 0.30 | 50 | 0.19 | 70 |
| Lagged CG, 1 cell | 0.11 | 195 (29) | 0.020 | 215 (50) | 3.9e-3 | 236 (70) |
| Lagged BB, 1 cell | 0.17 | 184 (18) | 0.052 | 194 (28) | 0.016 | 204 (38) |
| Lagged CG, 2 cells | 0.063 | 588 (29) | 6.8e-3 | 609 (50) | 7.9e-4 | 630 (70) |

- **NeDO's edge under contact was whole-body motion, not contact handling.** Eight corner nodes a body turn lagged CG from 2.8× worse than NeDO at 30 iterations into 17× better. At 30 iterations per scene: stack of 3, 1.2e-4 against NeDO's 0.055; stack of 10, 0.010 against 0.062; pile of 20, 0.0094 against 0.048; bowl, 0.020 against 0.13.
- In a stack or pile, the error after a few iterations is mostly each body's rigid and affine motion against its neighbours. A local method moves that one ring of vertices per iteration; the corner grid moves it at once.
- Cost is where this is not settled. The set-up here is one Hessian-vector product per coarse unknown (up to 480 for the pile), which is why the charged cost is 195 to 236 GE. Without the set-up the 1-cell rows cost what lagged CG costs. An assembled 24×24 block per body, plus coupling between bodies in contact, is a small fraction of a Hessian assembly; it has not been built.
- The single-body drops of section 7.4 are a different regime: one body, error not in its whole-body modes, no gain.

### 7.6 What step 1 establishes

1. A training-free method with a preconditioner built once per time step beats our NeDO at every mesh size and tier measured where smooth error dominates, by 5× to 13× in cost on the largest bars and by two orders of magnitude in residual on the out-of-distribution tier.
2. A fixed coarse grid does not give mesh independence. The grid must grow with the mesh, or the method must be multilevel.
3. The per-iteration edge NeDO showed on contact-rich scenes (section 1) is gone once each body has a 24-unknown coarse space: it came from whole-body motion in multi-body scenes. What is left untouched is the single large body whose step is limited by truncation and a stale contact set (the drop ladder at 8,000 and 64,000 vertices). No method measured here, learned or classical, converges there.
4. The coarse set-up cost decides small meshes. It needs a real assembly and a real timing before any claim on cost.

**Not trusted yet.** Testbed cost weights (JAX, 64K vertices). The coarse set-up charge. Dense storage of the prolongation, which ran out of memory on the 20-body pile with 2 cells a body when the job had 28% of a GPU. The stacked and piled bodies are small (64 to 125 vertices each), so even 24 unknowns a body is 6% to 12% of the degrees of freedom; on the bowl scene (512 vertices, one grid) it is under 2%. Our NeDO, not the authors'. No wall-clock numbers.

## 8. Step 2 measured: learned coefficients, trained through the whole solve

Code: `research/suite/learned.py`, `research/suite/train_lc.py`. Results: `research/results/lc-train`, `lc-train-c2` (parameters and logs), `lc-eval`, `lc-eval-c2`, `lc-eval-t3t4`, `lc-eval-t4`, `lc-eval-c2-t4`.

**The method.** Each iteration takes one gradient and forms the update, per body, as

    update = -a · (lagged block-Jacobi step) - b · (coarse-grid Newton step) + c · (previous applied update)

- `a`, `b`, `c` are three scalars per body from an MLP of 1,539 parameters (11 inputs, two hidden layers of 32).
- The inputs are dimensionless: ratios of inner products of the gradient, the two steps and the previous update; how much of the last update survived contact truncation; the iteration index; the budget.
- No network runs per vertex. The update is a combination of vectors that rotate with the scene, so it is rotation-equivariant, and it shrinks with the gradient.
- With the output layer at zero the rule is `bb-lag` (Barzilai-Borwein length on both parts) with a little momentum, so training starts from a classical method.
- `lc` has no coarse part; `lc-c2` uses a 2-cell grid per body.

**Training.**

- Loss: the log of the energy gap left after a whole solve of K iterations, plus a tenth of its mean along the way. The gradient is taken through all K iterations, with contact truncation in the loop.
- K is drawn from 5, 10, 20 per sample, and the rule is told K.
- Data: 18 scenes from the training generator (new tier TR, seed 4242, 270 to 1,152 vertices), 20 recorded time steps each, starting from the shared initial guess.
- 4,000 Adam steps of batch 4. One seed. 12 minutes (`lc`) and 16 minutes (`lc-c2`) on a shared GPU.
- Frozen inside an unrolled solve: the contact candidate set, the truncation anchor, the preconditioner. The inputs to the MLP carry no gradient.
- `lc-c2` training skipped 78 of 16,000 samples whose loss or gradient was not finite.

**Cost.** One gradient per iteration (1 GE) for `lc`, `lc-c2` and the Barzilai-Borwein baselines, against 2.06 GE for lagged CG. Set-up is the same for all methods on the same grid. The MLP, the inner products and the coarse apply are not charged.

### 8.1 Results

Residual ratio, geometric mean over scenes. "Gain" is the baseline's ratio over the learned rule's; above 1 the learned rule is better. Seed noise for trained networks in this suite was 1.5× at 10 iterations or fewer and 2× at 20 or more; these rules have one seed, so smaller gains are not findings.

**Without a coarse grid (`lc` against `bb-lag`, the rule it starts from):**

| Tier | 5 iterations | 10 | 20 | 30 (not trained) |
|---|---:|---:|---:|---:|
| In-distribution (11 scenes) | 0.028 against 0.032 (1.1×) | 1.9e-3 against 1.9e-3 (1.0×) | 6.1e-5 against 4.4e-5 (0.7×) | 1.4e-5 against 5.6e-6 (0.4×) |
| Out-of-distribution (24) | 0.27 against 0.33 (1.2×) | 0.15 against 0.27 (1.8×) | 0.16 against 0.10 (0.6×) | 0.12 against 0.080 (0.7×) |
| Contact-rich (4) | | 0.30 against 0.32 (1.1×) | 0.41 against 0.25 (0.6×) | 0.28 against 0.21 (0.8×) |

- No gain that survives the noise threshold except out-of-distribution at 10 iterations, and it is worse at 20 and 30.
- On one basis vector plus momentum, there is nothing for the coefficients to find that the secant length does not already give.

**With the 2-cell coarse grid (`lc-c2` against `bb-lag-c2` and against lagged CG on the same grid):**

| Tier | Method | 5 iterations | 10 | 20 | 30 (not trained) |
|---|---|---:|---:|---:|---:|
| In-distribution (11) | Lagged BB, 2 cells | 0.034 | 2.5e-3 | 1.2e-5 | 3.1e-7 |
| | Learned, 2 cells | 0.018 (1.9×) | 6.9e-4 (3.6×) | 3.7e-6 (3.2×) | 1.9e-7 (1.7×) |
| | Lagged CG, 2 cells | 0.017 | 5.9e-4 | 2.1e-6 | 4.2e-8 |
| Out-of-distribution (24) | Lagged BB, 2 cells | 0.14 | 0.061 | 0.024 | 9.2e-3 |
| | Learned, 2 cells | 0.14 (1.0×) | 0.042 (1.4×) | 0.013 (1.9×) | 6.2e-3 (1.5×) |
| | Lagged CG, 2 cells | 0.15 | 0.058 | 0.016 | 5.6e-3 |
| Contact-rich (3, no pile) | Lagged BB, 2 cells | | 0.13 | 0.029 | 4.2e-3 |
| | Learned, 2 cells | | 0.16 (0.8×) | 0.017 (1.7×) | 2.6e-3 (1.6×) |
| | Lagged CG, 2 cells | | 0.059 | 4.9e-3 | 4.4e-4 |

- **In distribution the learned rule is 2× to 3.6× better than the rule it starts from, above noise, and matches lagged CG per iteration at 5 and 10 iterations for half the cost per iteration.** At equal cost (67 GE: 20 learned iterations against 10 of CG) it reaches 3.7e-6 against 5.9e-4.
- Most of that equal-cost gap is not learned. Lagged BB on the same grid at the same cost reaches 1.2e-5. Dropping the Hessian-vector product is worth about 50×; learning adds about 3×.
- Out of distribution the gain over lagged BB is 1.4× to 1.9×, at the noise threshold, and the learned rule is level with lagged CG per iteration at half the cost.
- Under contact there is no reliable gain, and lagged CG is 3.5× to 6× ahead per iteration at 20 and 30. On the 10-body stack, which has more bodies than any training scene, the learned rule is worse than lagged BB at 10, 30 and 50 iterations.
- Robustness is inherited from the unsafeguarded BB rule: non-finite positions on the drop at Poisson ratio 0.499, as for `bb-lag-c2`. Lagged CG does not fail there.
- The pile of 20 is left out of the contact-rich rows (its 2-cell set-up did not fit on the first host) and was run separately in `lc-eval-t3t4`. There the learned rule is worse than the rule it starts from at every budget: 0.28, 0.092 and 0.035 at 10, 20 and 30 iterations against 0.14, 0.044 and 0.014 for lagged BB and 0.077, 0.019 and 0.0045 for lagged CG. Like the 10-body stack, it has more bodies than any training scene.

### 8.2 What step 2 establishes

1. **Learning the coefficients pays only when there is something to mix.** With one direction and momentum, the secant length is already near what training finds. With two directions (local and coarse), training finds a mix worth 2× to 3.6× in distribution.
2. **The gain is small next to the structural ones.** Lagging the preconditioner, dropping the Hessian-vector product and adding a coarse space are each worth more than the learned part, and none needs training.
3. **It did not learn contact.** The loss had truncation in the loop and the rule sees how much of its last update survived, but the contact-rich results are no better than the starting rule. Whatever NeDO does per vertex under contact, three scalars a body do not capture it.
4. **It does not extrapolate past its trained budgets** without a coarse grid (0.4× at 30 iterations in distribution).

**What weakens these conclusions.** One seed. Fifteen minutes of training, no search over width, features, loss or learning rate. Budgets of 5, 10 and 20 only. Training scenes from the same generator as the in-distribution tier. Contact set and anchor frozen inside the unrolled solve, while the evaluated solve re-detects. So this is weak evidence that scalar coefficients buy little, not a bound on what a learned component can do.

### 8.3 Where this leaves the search for a design that dominates NeDO

Measured so far, cheapest first, on our NeDO and testbed weights:

| Component | Trained | What it bought |
|---|---|---|
| Preconditioner built once per time step | no | Lagged CG at 2.06 GE an iteration instead of 10.5; no loss in convergence |
| Secant step length instead of a Hessian-vector product | no | 1 GE an iteration; matches NeDO's residual in distribution at a fifth of the cost |
| Coarse space, 24 to 459 unknowns a body | no | 5× to 13× cost on 37K-vertex bars; 17× residual on contact-rich scenes; 160× out of distribution |
| Learned mixing coefficients | yes, 1,539 parameters | 2× to 3.6× in distribution with a coarse space; none without; none under contact |
| NeDO's per-vertex network | yes, 105K parameters | Nothing the rows above do not also give, on the scenes measured |

The open problems, in order of what the measurements say is worth most:

1. **A coarse space that is cheap to build and scales.** The fixed grid is not mesh-independent, its set-up was charged at up to 480 Hessian-vector products, and its dense storage does not scale. This is the precomputation-free multilevel niche of section 3, and it is where the largest measured gains are.
2. **Steps limited by contact on one large body** (drop ladder at 8,000 and 64,000 vertices). Nothing converges there, learned or classical. A learned component has no competitor here, but also no evidence yet.
3. **Robustness of one-gradient iterations.** The secant rule and the learned rule both diverge near incompressibility with contact. A safeguard that costs no extra gradient would make the 1 GE iteration usable.
4. **The authors' network.** Every NeDO number here is our reimplementation (section 2). The comparison should be rerun against the official weights before any of it is claimed.

## 9. Flow-matching gate: failed, no stride network trained

The idea (`nedo-shortcomings.md`, 3.4): teach a network the flow map of a descent flow, the average velocity over a stride, so that one call replaces several iterations (MeanFlow). Stage 1 bounded this on small smooth scenes (`o5-meanflow`): a map reading one ring could take a stride of about 4. This gate reran the bound where it now matters. Code: `probes.flowgate`, command `cli flowgate`. Results: `research/results/fg-bars`, `fg-contact`; tables from `research/suite/adhoc_flowgate.py`.

**What was measured.** From recorded states, integrate the lagged block-Jacobi gradient flow finely to a stride T (T = 1 is one Jacobi step). Then ask two things:

- what the flow itself reaches at T, since a network taught this flow cannot do better than it;
- whether the stride can be written as a linear map that reads k rings of the preconditioned gradient (the best fit in the matching Krylov span), and what that fitted stride reaches when applied as one update.

Three flows: smooth (no truncation); frozen (every small step truncated, contact set and anchor from the step's start); live (contact set re-detected and anchor moved once per unit of T). Optionally one coarse-grid Newton step is taken first, so only the error the grid leaves is in play. All numbers are residual ratios against the starting state of the flow, medians over 3 to 5 recorded states.

**Bars at 37,281 vertices, smooth flow:**

| | Flow at T=4 | Fit, 1 ring | Fit, 4 rings | Flow at T=16 | Fit, 4 rings | Flow at T=64 |
|---|---:|---:|---:|---:|---:|---:|
| Cantilever | 0.65 | 0.75 | 0.65 | 0.50 | 0.85 | 0.35 |
| Cantilever, after an 8-cell coarse step | 0.46 | 0.64 | 0.46 | 0.22 | 0.59 | 0.079 |
| Twisted bar | 0.52 | 0.67 | 0.52 | 0.32 | 0.67 | 0.14 |
| Twisted bar, after an 8-cell coarse step | 0.45 | 0.66 | 0.45 | 0.22 | 0.54 | 0.063 |

- **At scale the usable stride is about the number of rings read.** Four rings follow the flow to T=4 and not to T=16; one ring follows it to about T=2. Fitted strides beyond that raise the residual above its starting value. The small-mesh bound (stride 4 from one ring) does not carry over, with or without the coarse step.
- **The flow is a slow teacher.** Sixty-four Jacobi steps' worth of flow leaves a residual of 0.06 to 0.08 even after the coarse step. Lagged CG on the same grid reaches 0.01 in 32 to 58 iterations (section 7.1).
- So a k-ring network buys about k Jacobi steps a call. A lagged Jacobi step costs about 1 GE and lagged BB and CG do better than Jacobi per GE, so the network would have to cost well under k GE. Ours costs 1.3 to 4.8.

**Contact scenes, truncated flow, after a 1-cell coarse step (live / frozen):**

| Scene | Flow at T=4 | Fit, 1 ring, T=4 | Fit, 4 rings, T=4 | Flow at T=16 | Flow at T=64 |
|---|---:|---:|---:|---:|---:|
| Stack of 3 | 0.16 / 0.44 | 0.70 | 0.73 | 0.087 / 0.33 | 0.041 / 0.27 |
| Stack of 10 | 0.20 / 0.40 | 0.67 | 0.67 | 0.099 / 0.26 | 0.078 / 0.19 |
| Pile of 20 | 0.15 / 0.22 | 0.54 | 0.32 | 0.094 / 0.094 | 0.046 / 0.046 |
| Bowl | 0.17 / 0.17 | 0.30 | 0.29 | 0.11 / 0.11 | 0.087 / 0.087 |
| Drop, 8,000 vertices | 0.22 / 0.35 | 0.75 | 0.71 | 0.11 / 0.18 | 0.099 / 0.11 |
| Drop, 64,000 vertices | 0.28 / 0.38 | 0.75 | 0.63 | 0.12 / 0.21 | 0.062 / 0.10 |

(Fits are for the live flow.)

- **One truncated stride cannot follow many small truncated steps.** At T=4 the flow has cut the residual to 0.15 to 0.28; the fitted stride, truncated once as a solver would apply it, leaves 0.3 to 0.75. More rings do not fix it. The truncation bound caps how far any single update moves a vertex near contact, whatever produced the update.
- **The truncated flow stalls.** From T=16 to T=64 the residual falls by 2× or less on most scenes and ends at 0.04 to 0.1. A network taught this flow inherits the stall.
- **Side finding: re-detecting and re-anchoring matters.** The live flow is ahead of the frozen one by 2× to 7× on the stacks and by up to 1.75× on the drops; on the pile and the bowl the two are equal. A stale contact set and anchor are a real part of why contact-limited steps stall. This is evidence for open problem 2 of section 8.3, independent of flow matching.
- Without the coarse step, the drop at 8,000 vertices does not move at all (0.63 at T=64, live or frozen).

**Verdict.** The gate fails on all three counts it was set to test: the stride does not survive at scale, it does not survive the coarse step, and it does not survive truncation. No stride network was trained.

**What this does not rule out.**

- The fit is linear and blind to contact. A nonlinear network that reads the contact state could represent more, but its output is still truncated once per call.
- A different teacher. The Newton flow, or a straight path from the initial guess to the solution, would be a fast teacher, but neither is local: that is the initial-guess predictor of section 3, not a stride network.
- Small meshes, where the stage 1 bound still stands.

## 10. Verification

Checked against arXiv abstract pages (title, authors, headline claim): JGS2 2506.06494; PNCG 2405.08001; Yang et al. 2510.27517; Liu et al. 2511.21491; Sambharya and Stellato 2411.15717; Castera and Ochs 2405.18222. Not supported by the abstracts themselves, so still agent-reported: that Yang et al.'s preconditioner is positive definite by construction and its loss unsupervised; that Liu et al. used block-Jacobi and compared against algebraic multigrid; that Castera and Ochs initialise exactly at BFGS; PNCG's venue; JGS2's speedup over VBD specifically.

Not checked at all: every other citation and number in section 3, including all iteration counts and timings quoted from papers.
