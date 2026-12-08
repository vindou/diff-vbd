# NeDO: shortcomings and research directions

Notes on *Neural Deformable Optimizer* (Zhou, Zhou, Cao, Macklin, Chen; `nedo.pdf` in the repo root), written while a NeDO solver is being implemented alongside VBD in this repository.

**Goal and working mode.** The goal is a faster solver: less wall time to a given accuracy, in line with the lab's focus on real-time performance through algorithm design and hardware acceleration together. The work has two phases. This JAX codebase is the testbed for choosing the method. The chosen method is then implemented in CUDA, which is where the absolute speed comes from. Sections 7 and 8 are organized around that split.

Status of the claims below:

- **Shortcomings (section 2)** are drawn from the paper's own text, tables and ablations. The figures were not inspected, only the extracted text.
- **Directions (sections 3 and 4)** are proposals. None has been trained here. Stage 1 of the experiment suite bounded most of them with oracles that need no training; section 9 gives the result for each. The short derivations are standard convex analysis, but whether the constructions train well and stay fast is open.
- **Reproduction (section 6)** reads the in-repo implementation against sections 2 to 4: its measured results as reported in the README (6.1 to 6.4), and the code itself (6.5).
- **Speed plan and submission plan (sections 7 and 8)** are judgment, not measurement, and were written before stage 1. The runtime shares and timings quoted there are the paper's. Operation counts are derived from the architecture; cost estimates for the proposals are rough. Where stage 1 changes them, section 9 says so.
- **Stage 1 measurements (section 9)** are from `research/suite/` on the linbox hosts, 2026-12-07: same-state comparisons against classical solvers, oracles for the proposals, a cost profile and free rollouts. Section 9 supersedes sections 5, 6.4, 8.2 and 8.3 where they disagree. Full tables are in `experiment-suite.md` and `research/results/`.

## 1. What NeDO is

NeDO is a 114K-parameter graph network that replaces the update rule of an implicit Euler solver. Each iteration it reads the per-vertex gradient of the incremental potential $G$, plus the last three gradients and applied updates, and outputs a displacement $\Delta x_i = s \cdot d_i$: a per-vertex direction $d_i$ and one global scale $s$ per object. It is trained without a teacher; the loss is $G(x + \Delta x)$ after a single step.

The paper's own analysis (its section 5) finds that the network learned three things:

- a per-vertex step length of roughly 1/curvature, which acts as a Jacobi preconditioner;
- momentum with the convergence rate of conjugate gradient;
- a global scale close to the exact line-search minimum.

So NeDO is best read as an amortized Jacobi-preconditioned nonlinear CG. This follows from the loss: for a quadratic, the greedy one-step optimum over the span of the gradient and the previous update is exactly a CG step. The gain over classical methods is a constant factor (one gradient evaluation per iteration, no Hessian, no line search), not a better asymptotic rate.

## 2. Shortcomings

### 2.1 No descent or convergence guarantee

Nothing in the architecture or the loss forces an update to reduce the energy, or even to be a descent direction. Evidence in the paper:

- The residual increases over the first iterations of a time step (noted with Fig. 30).
- Breakdancing at 5 iterations locks and then produces NaNs (Table 1, Fig. 21).
- Several benign-looking variants diverge in training: a per-node scale, a per-node scale with up to 32-ring context, RMS normalization of the displacement, and no history (Tables 2 and 5).
- Adding a line search makes the residual stagnate after about 25 iterations, ending roughly 3× worse than without it (Fig. 30). A plausible cause is that the updates are not reliably descent directions, so backtracking has nothing useful to find; the paper does not investigate.

Section 3 treats this in depth.

*Measured (9.2):* 2% to 4% of iterations raise the energy, and almost all of them are steps that descend and are too long. Wrong directions are 0.2% or less.

### 2.2 At best linear convergence, with a floor

All gradient inputs are divided by the RMS of the current gradient, so the features stay O(1) however close the iterate is to the solution. The step can only shrink through the scalar scale, which changes by a learned multiplicative factor per iteration. The reported curves stop near 1e-4 relative residual. Inference in FP16 would add to this.

### 2.3 Convergence still depends on mesh resolution

One-ring message passing plus momentum gives Krylov-like scaling, not multigrid scaling. On the 501K-vertex beam, NeDO is still 12% too long at 10 iterations (VBD: 160%). Widening the context to 3 or 5 rings did not help in the ablation, probably because a one-step loss does not reward long-range information.

### 2.4 One scale per object, and outlier-sensitive normalization

A single scalar scale per object means a stiff local event, such as one contact, throttles the step everywhere. Global RMS normalization lets a few high-gradient contact vertices shrink the input features of every other vertex. Per-node gradient normalization lowered the mean gradient norm but doubled the median (Table 5), which is consistent with this.

### 2.5 Not rotation-equivariant, and mesh-statistics dependent

Raw 3-vectors enter an MLP. Training data is upright human motion under one gravity direction, and rotated frames are never tested. Neighbor aggregation is an unweighted mean, and nodal gradients scale with element size, so graded meshes change the input statistics.

### 2.6 Hidden solver state

The scale and the history carry over between time steps. The step is therefore not a function of position and velocity alone, which matters for restarts, for reproducibility, and for differentiating through the solver.

### 2.7 Contact is handled outside the learned part

- Penetration-freedom comes entirely from Divide-and-Truncate (DAT), which needs a penetration-free starting state and can lock the cloth.
- The network never sees truncation during training; the authors list this as future work.
- When truncation blocks a prescribed body motion, the body departs from its animation.
- The contact stiffness and radius are hand-tuned per scene (Table 4).
- Collision detection is 53.5% of runtime and the network 15.8% (Fig. 32), so further solver speedups have limited effect on total time.

### 2.8 The evaluation is favorable to the method

- The time step is 1/300 s, where the inertia term keeps the system well conditioned. Behavior at 1/60 or 1/30 s is not shown.
- Training materials are soft (membrane parameters 5–50). Stiffer values appear only in qualitative results.
- Stiffness and mass ratios are tested up to 100×.
- The most direct baseline is missing at scale: matrix-free Jacobi-preconditioned nonlinear CG, or Chebyshev-accelerated VBD. PCG appears only on a 1,024-vertex sheet with condition number 709.
- Ablation differences look like seed noise: latent width 128 is worse than both 96 and 192.
- Near-incompressible volumetric materials, the hard case for local primal solvers, are not tested.

## 3. Descent by construction

*Measured (9.2, 9.3):* the shipped network's updates are descent directions in over 99.8% of iterations, so the construction of 3.2 would change almost nothing it does. Its bad steps are step-length errors. This section stands as analysis; it is no longer part of the recommended method.

### 3.1 What is missing, precisely

There are two separate properties:

1. **Descent direction:** $\langle \Delta x, g \rangle < 0$ whenever $g \neq 0$.
2. **Sufficient decrease:** the step length is such that $G$ actually goes down by a controlled amount.

Property 1 can be built into the network. Property 2 depends on the curvature of $G$, which the network does not know, so it needs either a step-length control or a bound. The value of having property 1 by construction is that step-length control then provably works: backtracking terminates, and the standard global convergence argument to a stationary point applies. Without property 1, a safeguard can only reject steps.

### 3.2 Input-convex networks: the update as the gradient of a convex potential

Let $\varphi(g)$ be a differentiable convex function minimized at $g = 0$, and set

$$\Delta x = -s \, \nabla \varphi(g).$$

Convexity gives $\langle \nabla\varphi(g), g \rangle \ge \varphi(g) - \varphi(0) \ge 0$, so the update is never an ascent direction. Adding a small quadratic, $\varphi = \psi + \tfrac{\varepsilon}{2}\|g\|^2$, gives $\langle \nabla\varphi(g), g\rangle \ge \varepsilon \|g\|^2$, which is the angle condition that line-search convergence proofs require. The Jacobian $\nabla^2\varphi$ is symmetric positive definite, so this is a learned nonlinear preconditioner.

An input-convex neural network (Amos et al.) parametrizes $\psi$: non-negative hidden-to-hidden weights and convex non-decreasing activations. The update is obtained by one reverse-mode pass, which is one `jax.grad` call here.

This is the same structure materials modeling uses for dissipative evolution. In the generalized-standard-materials framework, the rate is the gradient of a convex dual dissipation potential evaluated at the driving force, and convexity with a minimum at zero is what guarantees non-negative dissipation. The driving force is $-g$, the rate is $\Delta x$, and the second law is the descent condition. Input-convex networks are already used there to learn such potentials, so that literature transfers directly. Note the difference from the more common use of input-convex networks for polyconvex strain energies: here the energy $G$ is given, and convexity is imposed on the solver's map, not on the material.

Design points specific to NeDO:

- **Conditioning on history.** Make $\psi$ convex in the current gradient only, with the history and neighbor features entering as non-convex conditioning (a partially input-convex network). To keep the minimum at zero for every context $c$, subtract the linear term: $\varphi(g; c) = \psi(g; c) - \langle \nabla\psi(0; c), g\rangle + \tfrac{\varepsilon}{2}\|g\|^2$. The history then shapes the metric, which is how a secant or quasi-Newton method uses it.
- **Per-vertex potentials for truncation.** A global potential gives descent only in the sum over vertices. If each vertex has its own potential $\varphi_i(g_i; c_i)$, then every vertex's displacement is a descent direction for that vertex, and the property survives any truncation that rescales per-vertex displacements. This is the case right after a collision detection but not in general; see 6.5.
- **Equivariance at the same time.** A convex non-decreasing function of terms like $\|\sum_j w_{ij} g_j\|^2$ is both convex and rotation-invariant, so its gradient is rotation-equivariant. This addresses 2.5 with the same construction.
- **Normalization is harmless.** Dividing $g$ by a positive scalar and multiplying by a positive scale preserves the sign of $\langle \Delta x, g\rangle$.

What it costs:

- **Momentum.** A CG direction satisfies the descent condition globally, not per vertex, and the ablation shows the previous displacement matters (final-to-initial gradient ratio 0.198 without it against 0.046). A strict per-vertex constraint removes this. Two ways to recover it: add a momentum term outside the convex part with the usual nonlinear-CG restart test, or carry a velocity state and guarantee decrease of a Lyapunov function $G + \tfrac12\|v\|^2$ instead of $G$ itself.
- **Expressiveness.** The paper measures that 28% of a NeDO update lies outside the span of the Jacobi direction and the previous update. Some of that may not be representable under the constraint.
- **Compute.** The reverse pass roughly doubles the network cost, which is 15.8% of runtime in the paper's profile.

### 3.3 Flow matching: the solve as a transport

Treat the iteration index as a continuous time $\tau$ and the solver as a velocity field $v_\theta$ that transports the initial guess to the minimizer. Three observations:

**The current loss is already a flow-matching loss, to second order.** Expanding the energy around the current iterate,

$$G(x + v) \approx G(x) + \tfrac12 \|v - v_N\|_H^2 - \tfrac12 \|v_N\|_H^2, \qquad v_N = -H^{-1} g,$$

so minimizing the post-step energy is regression of $v_\theta$ onto the Newton step in the Hessian norm. The Newton flow $\dot x = -H^{-1}g$ is the natural target: along it the gradient decays as $g(\tau) = e^{-\tau} g(0)$, a straight line in gradient space. Straight paths are what flow matching and rectified flow seek, because they integrate accurately in few steps.

**A teacher-free matching loss exists.** Matching the Newton velocity does not require solving for it:

$$\mathcal{L} = \mathbb{E}\,\big\| H(x)\, v_\theta + g(x) \big\|_W^2,$$

which needs only Hessian-vector products (a `jax.jvp` of the gradient), and only at training time. With $W = H^{-1}$ this reduces to the quadratic model of NeDO's loss. Other weights change which stiffness bands the network prioritizes. Standard conditional flow matching with straight paths from the initial guess to the solution would instead require converged solutions as training data, giving up the unsupervised property.

**What the reparametrization adds beyond the current loss:**

- *A time variable.* Conditioning on progress, or on the remaining iteration budget, lets the network plan a K-step solve instead of acting greedily. The paper trains with budgets of 10–30 but the network is not told the budget.
- *Few-step distillation.* Reflow or consistency-style training could compress a converged many-step trajectory into a few steps.
- *A homotopy in the problem instead of the state.* Deform the problem from an easy one to the real one, for example by growing the time step from 0, where the minimizer is the inertial prediction, to $h$. The exact minimizer then traces a path whose velocity satisfies a linear system that can be matched with the same Hessian-vector-product loss. This is a predictor-corrector continuation method with a learned predictor.

Limits:

- Flow matching by itself gives no descent guarantee. Integration error accumulates, so corrector steps or a safeguard are still needed.
- The Newton target is undefined where the Hessian is indefinite, which happens with buckling cloth. A projected or Gauss-Newton Hessian is needed for the target. The energy loss does not have this problem.
- The map from initial guess to solution is deterministic, so this is closer to regression on an ODE than to generative flow matching. The distribution is over problems and states, and the on-policy instance pool already samples it.

### 3.4 MeanFlow: learning the average velocity over a stride

MeanFlow (Geng et al., 2025) learns the average velocity over a time interval instead of the instantaneous one, so a single network call jumps across the interval. Applied here, the network would learn the flow map of a descent flow instead of one step of it.

**Setup.** Take the preconditioned gradient flow $\dot x = v(x) = -P\,g(x)$, with $P$ a cheap preconditioner such as VBD's inverse vertex blocks. The flow is autonomous, so the average velocity depends only on the state and the stride $\Delta$:

$$u(x, \Delta) = \frac{1}{\Delta}\int_0^{\Delta} v(x(s))\,ds, \qquad x(\Delta) = x + \Delta\, u(x, \Delta).$$

The semigroup property of the flow gives the training identity

$$u(x, \Delta) = v(x) + \Delta\,\big(\partial_x u \cdot v(x) - \partial_\Delta u\big),$$

which is the autonomous form of the MeanFlow identity. The right-hand side needs only $v$ at the current point and one Jacobian-vector product of the network with tangent $(v, -1)$. As in MeanFlow, it is used as a stop-gradient regression target.

**Why this target suits the problem:**

- *Teacher-free and Hessian-free.* No converged solutions and no linear solves. If the network reads gradients, the Jacobian-vector product passes through $x \mapsto g(x)$ and costs about one Hessian-vector product, at training time only.
- *Well defined for non-convex energies.* The gradient flow goes to a local minimum even where the Hessian is indefinite, unlike the Newton target of 3.3.
- *The stride is the budget.* A solve with K calls uses $\Delta = T/K$. Conditioning on $\Delta$ gives the budget-awareness that 3.3 asks for, from one network.
- *The true flow map always decreases the energy,* so an energy-decrease check on the learned jump is a meaningful test of approximation error, not only a safeguard.
- *Compatible with the convex parametrization.* For a quadratic energy, the exact average velocity is $u = -\tfrac{1}{\Delta}\,(I - e^{-PH\Delta})\,H^{-1} g$, a symmetric positive definite linear map of $g$ (in the metric of $P$). So in that regime the target itself has the form of 3.2, and the constraint costs nothing. Momentum is not needed, because the acceleration comes from the stride and not from the iteration.

**The obstacle to a literal one-step solve is locality.** The quadratic formula shows what one jump does: it fully resolves modes with $\lambda\Delta \gg 1$ and leaves modes with $\lambda\Delta \ll 1$ almost untouched. As $\Delta \to \infty$ the jump becomes the Newton step $-H^{-1}g$, which couples every vertex to every other. A network with a one-ring receptive field cannot represent that, whatever the loss. The paper's own single-pass ablation points the same way: predicting the time step in one pass leaves a gradient ratio of 0.634 against 0.046 with iteration (Table 2).

The realistic reading is therefore a learned large-stride smoother, not a one-step solver:

- Stiff modes are mostly local and high-frequency, so a local network can represent the average velocity up to a moderate stride. The receptive field sets the largest useful $\Delta$.
- Soft global modes need either several calls or a coarse level. This pairs naturally with the hierarchy in section 4: each level gets a stride matched to the modes it can see.
- A true one-step solve would need a global receptive field (a hierarchy or attention over the mesh), which gives up the small size and mesh-independence that make NeDO attractive.

**Other limits:**

- Contact caps the stride. DAT bounds each displacement conservatively between collision detections, so a long jump is truncated regardless of how accurate it is.
- The learned jump does not inherit the flow's energy decrease. The check above, or the step control of 3.5, is still required.
- The stop-gradient target bootstraps from the network's own derivative. Whether that trains stably on on-policy solver states, with an active set that changes along the path, is untested.

### 3.5 Combining the ideas

The first two ideas address different halves of the problem and fit together:

- The input-convex parametrization makes the velocity field dissipative: in continuous time, $\dot G = -\langle g, \nabla\varphi(g)\rangle \le 0$ along the flow, so the energy is a Lyapunov function by construction.
- The flow-matching objective trains that field toward the Newton flow, so the paths are straight and few steps suffice.
- The remaining gap is discretization: a dissipative continuous flow can still overshoot with a finite step. Options are a backtracking safeguard (now guaranteed to terminate), a learned scale with a rejection test, or a step bound from a cheap curvature estimate such as VBD's 3×3 vertex Hessian blocks.

MeanFlow slots into the same picture as an alternative training target: the convex parametrization still supplies dissipation, the stride replaces momentum as the source of speed, and the same discretization gap remains.

### 3.6 Open questions

- What is the largest stride a one-ring network can represent accurately, and how does it grow with a coarse level?

- Does the per-vertex descent constraint lose the momentum benefit in practice, and does the Lyapunov variant recover it?
- Does descent by construction remove the line-search stagnation of Fig. 30?
- Per-vertex descent is not preserved by DAT truncation in general (6.5). Does truncating the current update instead of the accumulated displacement keep the penetration-free guarantee?
- Does a Hessian-vector-product loss train as stably as the energy loss under contact, where the active set changes between iterations?

## 4. Other improvements

Ordered by relevance to this repository as judged before stage 1. Section 9.3 gives the measured headroom of each item and reorders them.

1. **Feed the network VBD's local curvature.** Use the block-preconditioned gradient $H_i^{-1} g_i$ as input instead of making the network infer curvature from history. The paper's extra-input ablation did not try a Hessian diagonal. This makes robustness to stiffness and mass ratios structural, and supplies the step bound mentioned in 3.5.
2. **Use the network as a learned replacement for Chebyshev acceleration** around VBD sweeps, keeping VBD's local robustness and learning only momentum and scale.
3. **Safeguard each step.** Accept an update only if the energy decreases (one energy evaluation); otherwise fall back to a VBD or Jacobi step.
4. **Train on a short unrolled horizon with truncation in the loop,** so that wider context and contact-aware behavior are rewarded.
5. **Add a coarse level** (hierarchical graph or coarse-grid correction) for the resolution scaling in 2.3.
6. **Use robust input normalization:** direction plus log-magnitude, or a median-based scale, to handle contact outliers.
7. **For differentiation, converge and apply the implicit function theorem** instead of unrolling through history and truncation. The adjoint system is a quadratic minimization whose gradient is a Hessian-vector product, so the same network could plausibly solve it; this is untested.

Further architectural ideas, added after reading the implementation:

8. **Learned quasi-Newton coefficients.** Have the network output rotation-invariant mixing weights over a per-vertex basis (current gradient, gradient history, update history, neighbor means) instead of raw 3-vectors. The update is then equivariant and covariant under a change of units by construction, which replaces the normalization heuristics of 2.4 and 2.5. It also addresses 2.2: secant information from the history is the only route to faster-than-linear convergence without a Hessian, and a limited-memory quasi-Newton update is exactly a set of such weights.
9. **Contact-aware input.** Remove the gradient components that point into active truncation planes before the network sees them, as a projected-gradient method would. Section 6.5 shows the truncated iteration applies something other than the proposed update, so it can stall at a point that is not a minimizer; nothing else in this document addresses that.
10. **Low-dimensional global correction.** Add a small Newton solve on a few global modes per step (for example rigid and affine modes per body, or a handful of skinning modes). This targets the stiff-cantilever case of 6.2 directly and is cheaper to build than the full hierarchy of item 5.
11. **Learned initial guess.** Use a one-shot predictor as the initializer and the iterative solver as the corrector. Sections 3 and 4 otherwise treat only the iteration; the paper starts every step from VBD's adaptive initialization and reports that the scale is too small in the first iterations.
12. **Spatial adaptivity.** Update only vertices whose residual is large and stop per body, instead of running every vertex for a fixed budget. The implementation already skips a body whose gradient is below its floor; this extends the idea to regions.

## 5. Experiments that would settle the main questions

| Question | Experiment |
|---|---|
| Is the learned solver better than classical methods on *our* scenes? (the kill test, see 8.2) | Matrix-free Jacobi-preconditioned nonlinear CG, L-BFGS and Chebyshev-accelerated VBD against the shipped checkpoint, at equal gradient evaluations and equal wall time |
| Is the learned solver better than its classical equivalent? | Equal-gradient-evaluation comparison against Jacobi-preconditioned nonlinear CG and Chebyshev VBD, on meshes above 100K vertices |
| Does it hold at production time steps? | Time steps of 1/60 and 1/30 s |
| Does it handle near-incompressibility? | Poisson ratio approaching 0.5 on tetrahedral meshes |
| Is it frame-dependent? | Rotated gravity and rotated scenes |
| Is it mesh-dependent? | Graded, non-uniform meshes |
| Where is the convergence floor? | Float64 runs to a relative residual of 1e-10 |
| Are its updates descent directions? | Log the sign and size of $\langle \Delta x, g\rangle$ per vertex and globally, per iteration |

All of these except the float64 floor run to 1e-10 have now been run; results are in 9.1 and 9.2.

The first and last experiments come before any architecture work. The first decides whether improving NeDO is worth a paper (8.2). The last is cheap, needs no retraining, and tells us how much the constraint in 3.2 would change the existing network's behavior.

## 6. What the in-repo reproduction shows

The repository now has a NeDO implementation (`src/diff_vbd/solver/nedo/`) with a trained checkpoint. The numbers below are from the README's "Measured results": twelve held-out procedural tetrahedral scenes of 150 to 1,085 vertices, 20 time steps each, float64, one RTX 4090. The residual is the factor by which one time step's solve reduces the RMS gradient, as a geometric mean over scenes. The rates I derive from that table are approximate, because they come from the aggregate and not from per-scene curves.

This setup differs from the paper's in ways that matter for reading it: the network is trained on tetrahedral bodies, not cloth; the scenes are small; and the evaluation scenes come from the same procedural generator as training. It says nothing about the paper's cloth-to-volume generalization or about behavior at scale.

### 6.1 Convergence rate

| Iterations | NeDO residual | Implied NeDO rate per iteration | VBD residual | Implied VBD rate per iteration |
|---:|---:|---:|---:|---:|
| 5 | 0.030 | | 0.041 | |
| 10 | 0.0025 | 0.61 | 0.0099 | 0.75 |
| 20 | 9.8e-5 | 0.72 | 2.5e-3 | 0.87 |
| 30 | 4.0e-6 | 0.73 | 6.8e-4 | 0.88 |

- **NeDO converges linearly at a steady rate,** about 0.72 per iteration from iteration 10 on. This matches the Krylov-like reading in section 1.
- **VBD slows down** as the remaining error moves into smooth modes, which is the usual behavior of a local smoother. The gap therefore widens with the iteration budget.
- **No floor is visible in float64** down to 4e-6 at 30 iterations. The floor suspected in 2.2 may be a precision effect in the paper's FP16/FP32 pipeline, or may lie below this range; the linear rate in 2.2 stands.
- **Cost per iteration** is about 0.49 ms for NeDO and 2.9 ms for VBD, a ratio of 5.9 against the paper's 6.6. At roughly equal time, 30 NeDO iterations (17.3 ms) reach 4.0e-6 where 5 VBD iterations (15.6 ms) reach 0.041. These scenes are small enough that fixed GPU overhead dominates, so the ratio should not be extrapolated to large meshes.

### 6.2 Shortcomings confirmed

- **No descent guarantee (2.1).** At 5 iterations on the two stiffest cantilever scenes the average residual ratio is just above 1, with single steps as bad as 100× worse. The README gives ten iterations as the practical minimum.
- **Scale-blind normalization and hidden state (2.2, 2.6).** The implementation had to add three guards the paper does not describe:
  - a bound on the step scale, per iteration and overall, because the scale runs away over a long rollout;
  - clipping of the update-history inputs;
  - a gradient floor below which a body is left alone, because RMS normalization turns rounding noise into unit-sized input and the network answers with a full-sized step.

  A body in free fall, with nothing to solve, has its scale walked down to rounding level.
- **Rate depends on conditioning (2.3).** On the 25×3×3-node cantilever at 1 MPa and 60 Hz, NeDO goes from 0.30 at 10 iterations to 0.029 at 30, a rate of about 0.89 per iteration against the 0.72 average. VBD barely moves there (0.96 to 0.90). NeDO is far better than VBD on this scene but clearly slower than on easy ones, and the beam is only 25 nodes long.

### 6.3 A shortcoming the paper does not show

**NeDO does not exploit easy problems.** On a 150-vertex block dropped on a plane, 5 iterations give 4.8e-4 for NeDO against 3.8e-9 for VBD. When inertia dominates, the per-vertex Newton solve is nearly exact and VBD converges to rounding in a few sweeps, while NeDO keeps roughly the same linear rate it has everywhere else. The paper notes the analogous effect in passing (CG is faster at small condition numbers) but never compares against VBD in that regime.

The two solvers are complementary: VBD on soft, well-conditioned problems, NeDO on stiff ones with enough iterations.

### 6.4 What this changes in sections 3 and 4

- **Improvements 1 to 3 in section 4 gain the most support.** Feeding the network the block-preconditioned gradient, or wrapping it around VBD sweeps, would give it VBD's near-exact answer in the easy regime for free. A fallback to a VBD step covers the bad early iterations on stiff scenes.
- **The descent diagnostic in section 5 now has concrete targets.** For the stiff cantilever steps that get worse, log $\langle \Delta x, g\rangle$ and the energy-minimizing step length along the update. That separates a wrong direction, which the convex construction of 3.2 fixes, from a wrong step length, which needs the step control of 3.5. The carried-over scale makes step length the more likely culprit, but that is a guess until measured.
- **Experiments in section 3 are affordable.** Training takes about four hours on these scenes, and the network is already in JAX, so the Jacobian-vector products that 3.3 and 3.4 need are available.
- **Still untested here:** scaling with mesh resolution, graded meshes, rotated frames, near-incompressibility, and rollouts longer than 20 steps.

### 6.5 What reading the implementation settles

The solver is complete and its tests pass: 90 tests across the NeDO solver, its configuration, DAT, the cubic contact energy and the shared stepping code, including the tests that run the shipped checkpoint (run on CPU on 2026-12-06).

**Truncation does not preserve descent, except right after a detection.** This answers the question left open in 3.2. `truncate_displacement` in `solver/contact/dat.py` scales each vertex's displacement *accumulated since the last collision detection* by a factor $\alpha_i \in [0, 1]$, measured from the anchor position $a_i$ recorded at that detection. With current position $p_i$ and proposed update $u_i$, the update actually applied is

$$\alpha_i\,(p_i + u_i - a_i) - (p_i - a_i) \;=\; \alpha_i\, u_i \;-\; (1 - \alpha_i)\,(p_i - a_i).$$

The first term is the proposed update scaled back, which keeps its sign against the gradient. The second term pulls the vertex back toward the anchor and has no fixed sign against the gradient. So a per-vertex descent direction stays one only when the vertex is not truncated ($\alpha_i = 1$) or the anchor is the current position ($p_i = a_i$). A variant that truncates only the current update along its own ray would preserve descent, but whether it keeps DAT's guarantee needs its own argument.

**Training and inference differ in more than truncation.** At inference the scale is multiplied by the ratio of applied to proposed displacement after truncation (floored at 0.1), and the history stores the applied update. Training has neither. The paper says the scale is corrected but gives no formula, so this is the implementation's choice.

**The training distribution partly covers two of the shortcomings.**

- Frame dependence (2.5): 30% of instances of anchored scenes draw a random gravity direction. Bodies in contact scenes always see gravity along −z.
- Conditioning: Young's modulus spans 1e3 to 1e7 Pa and the time step 1/60 to 1/600 s, so 60 Hz is in distribution, unlike the paper's training.
- Poisson's ratio is drawn from 0.15 to 0.45, so near-incompressibility is outside the training range as well as untested.
- Meshes are jittered regular boxes with at most 32 nodes along the longest side. Graded meshes and resolution scaling remain uncovered.

**Where the proposals would attach.**

- *Descent diagnostic.* `nedo_iteration` in `solver/nedo/solver.py` already has the gradient, the proposed update and the applied update in hand; `IterationInfo` reports only the gradient RMS, the smallest truncation factor and the anchor travel. Adding the two inner products (proposed and applied against the gradient) is a small change, and it would measure both the network's descent violations and the truncation effect above.
- *Constrained networks (3.2).* The solver accepts any callable `network(features, graph)` returning a direction per vertex and a log-scale per body. The current gradient is the first three feature channels, already normalized. A network that is convex in those channels and conditioned on the rest is a drop-in replacement, and `train.py` differentiates only through `propose_update`.
- *Curvature input (section 4, item 1).* This needs a change to `build_features`, because the network sees nothing but the feature array. The per-vertex Hessian blocks exist in `solver/vbd.py`.
- *Safeguard (section 4, item 3).* There is no energy check in the iteration. `variational_energy` is available with the same arguments as the gradient.
- *Budget conditioning (3.3, 3.4).* Training draws a budget of 10, 20 or 30 per instance but does not pass it, or the iteration index, to the network.

## 7. Speed: where it comes from and how to measure it here

### 7.1 The two phases

- **Phase 1, method (this codebase).** Decide what the solver does: architecture, inputs, guarantees, training target. JAX timings on small scenes are dominated by fixed overhead (6.1) and say little about a tuned implementation, so methods are compared on hardware-independent counts (7.3).
- **Phase 2, implementation (CUDA).** Implement the chosen method with collision detection, truncation, gradient and network on the device. Absolute timings and the comparison against the paper's numbers come from this phase.

The risk in this split is choosing a method in phase 1 that is expensive to run in phase 2. Section 7.4 annotates each proposal with its runtime cost for that reason.

### 7.2 Where the time goes

The paper's profile on its two-layer garment scene at 10 iterations (Fig. 32):

| Component | Share of step time |
|---|---:|
| Collision detection | 53.5% |
| Network forward pass | 15.8% |
| Truncation (DAT) | 11.4% |
| Other | 10.7% |
| Gradients | 8.5% |

Two consequences:

- **The learned part is a quarter of the runtime.** Network plus gradients is 24.3%. Making both free would speed the step up by about 1.3×. A solver that is much faster than NeDO in the paper's setting has to reduce collision detection, or the number of steps and iterations that trigger it.
- **The network is the largest arithmetic cost per iteration.** From the architecture, one iteration costs about 95,000 multiply-adds per vertex, of which about 74,000 are in the 4×-expanded aggregation block. The elastic gradient costs on the order of a few thousand operations per vertex (a rough estimate, not measured). The network's share of time is only twice the gradient's because dense matrix products run far more efficiently on a GPU than gather and scatter.

The levers, ordered by how much of the runtime they can reach:

1. **Collision detection and truncation** (65% of the paper's step). Mostly phase 2. The method-side levers are fewer re-detections and fewer steps per frame.
2. **Steps per frame.** The paper runs at 1/300 s, five solves and at least five detections per 60 Hz frame. A solver that is stable at 1/60 s removes most of them. This repository already trains at 1/60 s (6.5).
3. **Iterations per step.** Two parts: the convergence rate, and the smallest budget that is safe. The paper needs 20 iterations on its hardest sequence and the reproduction needs 10 (6.2). A solver that cannot make a step worse can run at smaller budgets, so the descent guarantee of section 3 is a speed feature as well as a robustness one.
4. **Cost per iteration.** Network size and the number of passes over the mesh.
5. **Throughput.** Batched environments, for planning and learning workloads.

### 7.3 What to measure in phase 1

For every method variant, on the same scenes:

- gradient evaluations to reach a fixed residual (1e-2, 1e-4, 1e-6);
- the smallest iteration budget at which no step in a rollout increases the residual, and the largest stable time step;
- network multiply-adds per vertex per iteration, and the number of passes over the mesh;
- collision re-detections per frame;
- any extra evaluations per iteration (energy, Hessian blocks, a reverse pass).

A projected cost per frame is then steps × (iterations × per-iteration cost + detections × detection cost), with the per-unit costs taken from the paper's profile until phase 2 supplies real ones.

### 7.4 Runtime cost of each proposal

| Proposal | Hoped-for gain | Added cost at run time |
|---|---|---|
| Convex-potential network (3.2) | Safe at smaller budgets | One reverse pass, roughly doubling network cost unless the per-vertex potential is small |
| Safeguard (4, item 3) | Safe at smaller budgets | One energy evaluation and a global reduction per check; can run every few iterations |
| Curvature input (4, item 1) | Fewer iterations in easy and stiff regimes | Per-vertex 3×3 Hessian assembly and solve, in parallel without coloring. Must pay for itself: the paper measures a VBD iteration at 6.6× a NeDO iteration |
| Quasi-Newton coefficients (4, item 8) | Similar or fewer iterations | Likely negative: the network outputs a few scalars per vertex and could be one to two orders of magnitude smaller |
| Narrower network (7.5) | None | About 9× fewer multiply-adds at width 32 |
| MeanFlow stride (3.4) | Fewer network calls per step | None; the Jacobian-vector product is training-only |
| Contact-aware input (4, item 9) | Fewer stalls under contact | Negligible; the planes are already computed for truncation |
| Global correction (4, item 10) | Fewer iterations on stiff, slender bodies | A few reductions and one small dense solve per body |
| Learned initial guess (4, item 11) | Fewer iterations | One extra network call per step |
| Coarse level (4, item 5) | Fewer iterations at high resolution | Extra passes with restriction and prolongation; irregular memory access |
| Spatial adaptivity (4, item 12) | Fewer vertex updates | Needs stream compaction; works against dense batched kernels |

The proposals that reduce iterations *and* cost are the quasi-Newton coefficients and the narrower network. The proposals that buy safety at a cost are the convex potential and the safeguard; their value is the smaller budget they permit, which 7.3 measures.

### 7.5 Implementation items

Phase 1, only as far as needed to run larger experiments:

1. **Run the iteration loop on the device.** The loop lives on the host and reads one scalar back per iteration to decide whether to re-detect contacts (`solver/nedo/solver.py`).
2. **Batch instances with `jax.vmap`** where meshes share a template, to speed up training and sweeps.

Phase 2:

3. **Collision detection and truncation on the device.** Detection runs in Python on the host today and is the largest cost in the paper's GPU pipeline.
4. **A small network at reduced precision.** The paper's ablation shows a latent width of 32 costs little accuracy (final-to-initial gradient ratio 0.050 against 0.046 at width 96), and the paper already runs the network in FP16.
5. **Hand-assembled gradients** in place of automatic differentiation over the whole mesh.
6. **Fused kernels and a captured launch graph** for the iteration, as the paper does with a CUDA Graph.
7. **Batched environments** as a reported throughput number, which the paper does not give.

## 8. Toward a SIGGRAPH 2027 submission

### 8.1 What the document was missing

Sections 3 and 4 list about a dozen improvements. A paper needs one claim, and the list had neither a claim nor a test that could show the premise is wrong.

### 8.2 The kill test

*Result (9.1):* per iteration the network matches Jacobi-preconditioned nonlinear CG and does not beat it. Whether it wins at equal cost depends on what the network costs, and matrix-free Newton-CG is a stronger baseline than this section assumed.

The paper's own analysis says NeDO behaves like Jacobi-preconditioned CG. If a classical matrix-free method (nonlinear CG with a Jacobi preconditioner, L-BFGS, or Chebyshev-accelerated VBD) matches the trained network on our scenes at equal gradient evaluations, then a learned solver has no speed advantage to build on: the classical method has no network cost and ports to CUDA just as well. This comparison is the first row of the table in section 5 and should run first, together with the descent diagnostic.

The diagnostic decides which fix applies. If the bad steps are wrong directions, the convex construction of 3.2 is the fix. If they are wrong step lengths, the step control of 3.5 is.

### 8.3 Recommended thesis

*Revised in 9.4.* The three parts below survive, with different weights and different means.

**A faster learned solver: fewer, cheaper iterations that are safe at small budgets.** The claim is wall time to a fixed accuracy, against NeDO and against the best classical solver on the same hardware. Three parts carry it:

- **Safe at small budgets.** Descent by construction (3.2) or a safeguard, so the solver runs at budgets and time steps where NeDO makes steps worse or diverges. This is where the guarantee turns into speed.
- **Cheaper iterations.** A much smaller network, through the quasi-Newton coefficient form (section 4, item 8) or simply a narrower one.
- **Fewer iterations.** Curvature input, a global correction, or a learned stride, whichever the phase 1 measurements favor.

The CUDA implementation then delivers the absolute numbers. The targets it has to beat, all from the paper on one RTX 4090:

- 0.37 ms per NeDO iteration and 2.43 ms per VBD iteration on its garment scenes;
- 3.08 ms per step at 5 iterations and 7.04 ms at 20 on the two-layer outfit (23.1K vertices, 45.4K triangles), which is 65 and 28 frames per second at a 60 Hz target.

An earlier version of this section recommended against making speed the contribution, on the grounds that the original authors work in NVIDIA Warp. That advice assumed a JAX-only implementation and is withdrawn. The point that remains from it: two thirds of the paper's step time is collision detection and truncation (7.2), so a large speedup over NeDO has to come from there or from fewer steps and iterations, not from the network alone.

Two things to keep out of the core:

- **Training with truncation in the loop.** The authors name it as their next step, so it is the most likely thing to be published by them first.
- **Differentiability.** It is an angle the paper lacks entirely and this repository has, but it is a different paper.

### 8.4 What reviewers will expect that does not exist yet

- A CUDA implementation with timings at the paper's scale, on comparable hardware.
- Contact-rich scenes at tens of thousands of elements. Current evidence is tetrahedral scenes of at most 1,085 vertices.
- Evaluation outside the training generator. The current evaluation scenes come from the same generator with a different seed.
- Cloth, or a clear argument for a volumetric-only scope. The paper's headline results are garments.
- A comparison against NeDO that they trust. The reimplementation has 105,028 parameters against the paper's 113,574, and the difference is unexplained; it will be questioned.
- The classical baselines of 8.2, implemented with the same care as the learned solver.

### 8.5 Timeline

If SIGGRAPH 2027 follows recent years, the deadline is in late January 2027, about seven weeks from the date of this note (2026-12-06). The date has not been checked against the call for papers.

Seven weeks has to hold both phases, so the method must be frozen early:

- **By about 2026-12-20:** kill test, descent diagnostic, and the phase 1 measurements of 7.3 for the two or three most promising variants. Freeze the method.
- **From then to the deadline:** CUDA implementation, large scenes, baselines, results.

If the kill test and the diagnostic are not both favorable by the first date, or the method cannot be frozen then, SIGGRAPH Asia 2027 is the more realistic target.

*Status on 2026-12-07 (9.1):* the diagnostic is clear and the kill test is not favorable yet. It turns on the stage 2 runs of 9.5, which take about two days of GPU time.

## 9. What stage 1 measured

**Later results (2026-12-08) that this section predates.** A preconditioned CG that builds its preconditioner once per time step beats our NeDO in cost wherever contact does not dominate, and with a small coarse grid per body it also beats it on the contact-rich and out-of-distribution tiers. A learned rule with 1,539 parameters on top of that adds 2× to 3.6× in distribution and nothing under contact. See `architecture-review.md`, sections 1, 7 and 8. Where 9.3 to 9.5 below rank proposals against NeDO or against preconditioned CG rebuilt every iteration, read them with that in mind.

Stage 1 of `experiment-suite.md` ran on 2026-12-07 with no training: the shipped checkpoint against classical solvers from identical recorded states, an oracle for each proposal, a cost profile, and free rollouts. Terms used below:

- **Residual ratio:** the gradient RMS after a time step's solve over its value at the initial guess that all solvers share, with contact reactions left out. Lower is better.
- **GE:** cost in gradient-evaluation equivalents. One gradient of the incremental potential is 1 GE.
- **Tiers:** T1 is the eleven in-distribution scenes (150 to 1,085 vertices). T2 is a mesh-size ladder up to 64K vertices. T3 changes one factor at a time away from training. T4 is contact-rich.
- **Seed noise:** two trainings that differ only in seed differ by up to 1.5× at 10 iterations or fewer and 2× at 20 or more. Smaller differences are not findings.

### 9.1 The kill test

**Per iteration, NeDO is Jacobi-preconditioned nonlinear CG.** Residual ratio on the nine T1 scenes that are not free fall:

| Iterations | NeDO | Preconditioned CG | Plain CG |
|---:|---:|---:|---:|
| 5 | 0.13 | 0.13 | 0.28 |
| 10 | 0.017 | 0.022 | 0.096 |
| 20 | 7.5e-4 | 7.3e-4 | 0.013 |
| 30 | 4.0e-5 | 2.4e-5 | 1.8e-3 |
| 50 | 5.9e-7 | 1.2e-7 | 4.2e-5 |

The two agree within seed noise at every budget. On T3 NeDO is ahead of preconditioned CG by 2.2× at 30 iterations (0.065 against 0.14), and on the T2 ladder it needs about 1.3× fewer iterations at every size. The paper's own reading of the network (section 1) is confirmed. There is no convergence advantage to build on.

**At equal cost the verdict depends on the price of the network.** Measured in this JAX testbed at 64K vertices, relative to one gradient: network 4.8 at width 96 (1.9 at width 48, 1.3 at width 32), one block-Jacobi pass 8.5, Hessian-vector product 1.06, energy 0.53.

| Cost to a residual ratio of 1e-4 on T1 | GE |
|---|---:|
| NeDO, testbed weights (30 iterations) | about 170 |
| NeDO, network at the paper's CUDA ratio of about 1.9 gradients | about 90 |
| NeDO at width 32, if it kept the same rate | about 70 |
| Preconditioned CG (30 iterations) | about 320 |
| Plain CG (50 iterations) | about 100 |
| Newton-CG (2 iterations, median) | about 60 |

- **Against plain CG**, the ratio that decision rule D1 asks for is 0.6 at testbed weights, 1.2 at the paper's ratio and 1.5 at width 32. Every one of those is in the "marginal or worse" band (below 2).
- **Against preconditioned CG**, NeDO is 1.8× cheaper at testbed weights, because it gets the preconditioner's effect without a block pass. That comparison rests on a block pass costing 8.5 gradients, which is a property of this implementation and may not hold in CUDA.
- **Newton-CG is the strongest baseline in GE**, which section 8.2 did not anticipate. It reaches 1e-4 in a median of 59 GE on T1 and 641 GE on the T2 ladder, against 145 and 1,120 for NeDO at testbed weights, and its iteration count barely grows with mesh size. Caveats: the suite's Newton-CG is the projected reference solver, which knows which vertices rest on contact; collision detections are not charged in GE; the medians are over the time steps each method solved, and the methods solved different shares.

**Verdict.** The premise is not dead and not confirmed. A learned solver wins only as a cheaper iteration: the network must cost well under two gradients and still hold the rate. Stage 2 tests exactly that first (9.5).

### 9.2 The shortcomings, measured

| Shortcoming | Status | Evidence |
|---|---|---|
| 2.1 No descent guarantee | Confirmed, and it is step length | 2% to 4% of iterations raise the energy on every tier. Wrong directions are 0.2% or less after the first five iterations; truncation causes 0.7% at most. In the first five iterations the step is off by 2× or more a third of the time (21% too short, 11% too long) |
| 2.1 Unsafe at small budgets | Confirmed below 5 iterations and at 1/30 s | Free rollouts, seven scenes: at 1/60 s NeDO is unsafe on four scenes at 3 iterations and none at 5 or 10. At 1/30 s two scenes are unsafe at every budget. Preconditioned CG and L-BFGS are no safer |
| 2.2 Linear convergence | Confirmed; no floor seen | About 0.75 per iteration on T1, about 0.9 on T3. Still converging at 5.9e-7 after 50 iterations in float64 |
| 2.2 Scale-blind normalization | Confirmed, as a new failure | When the initial guess already solves the step (free fall), every classical method leaves it alone. NeDO at 10 iterations puts back 1% of the residual the guess removed, and in a 500-step free fall puts back all of it on every step |
| 2.3 Mesh dependence | Confirmed; the largest gap measured | Iterations to 1e-2 on the twisted bar: 51, 92, 203 at 825, 5,265 and 37,281 vertices, growing as vertices^0.36. Preconditioned CG has the same exponent. Newton-CG stays at 1 to 2 |
| 2.4 One scale per object | Not a bottleneck on these scenes | An exact step length per body gains 1.1× to 1.2×. A per-vertex scale was not bounded |
| 2.5 Frame and mesh dependence | Small | Ten random rotations of the cantilever give 0.28 to 0.34 at 10 iterations against 0.31 unrotated; a change of units changes nothing; a 10× graded mesh gives 0.33. The direct equivariance probe was not built |
| 2.6 Hidden state | Suspected, not separated | Over a 500-step cantilever the carried scale falls 7× and the ratio at 10 iterations goes from 0.31 to 0.90. The motion also settles over that time |
| 2.7 Contact outside the learned part | Confirmed in kind, cost unclear | On hard impacts vertices rest on the truncation floor and the gradient cannot vanish there; the reference solver did not converge until those components were projected out. On T4 NeDO reaches 0.42 at 10 iterations, and preconditioned CG 0.41. Changing the truncation anchor changes 10% at most |
| 2.8 Favorable evaluation | Mixed | 1/30 s is not safe. Poisson's ratio up to 0.499 and a 100× density contrast do not hurt on the anchored scenes. The missing baseline exists now and ties (9.1) |
| 6.3 Does not exploit easy problems | Confirmed | On free-fall scenes every Jacobi-based method is exact in one iteration; NeDO is at 2e-4 after 10 |

### 9.3 The proposals, measured

Each oracle gives the proposal information a real solver would not have, so its gain is an upper bound.

| Proposal | Bound from stage 1 | Decision |
|---|---|---|
| Narrower network (7.5) | Network cost falls from 4.8 to 1.3 gradients at width 32; accuracy untested here | **Train.** The kill test turns on it |
| Quasi-Newton coefficients (4, item 8) | The best update in the span of gradient, Jacobi step, neighbor mean and history removes 60× to 90× more energy than NeDO at 5 and 10 iterations and halves the residual at 5. It is 2.5× behind in residual at 20. Adding NeDO's own update to the span changes little | **Train.** Largest small-budget headroom, and the cheapest network |
| Initial guess (4, item 11) | The final residual is proportional to the initial error at every budget: 10× closer ends 10× closer, worth about seven iterations. A constant-acceleration predictor gains 1.6× to 1.9× for free | **Adopt the predictor now.** A learned guess is the next candidate |
| Safeguard (4, item 3) | Same-state: under 10% change up to 20 iterations, 5% to 20% more GE. Free rollouts at 1/60 s: smallest safe budget falls from 5 to 3. No help at 1/30 s | **Adopt as a wrapper,** for budgets of 5 and below. No training |
| Budget and iteration index as inputs (3.3) | Not bounded directly. The first five iterations carry most of the step-length error (9.2) | **Train,** as the cheap fix for early steps |
| MeanFlow stride (3.4) | A linear map that reads one ring can represent a stride of about 4 and closes 83% of a step's energy gap in one pass; it saturates beyond that. Four rings close 98% at stride 16 | Deferred, then dropped (2026-12-08): rerun at 37K vertices and under contact, the stride falls to about one Jacobi step per ring read and does not survive truncation. See `architecture-review.md`, section 9 |
| Coarse level (4, item 5) | None yet. The scaling result says this is the largest gap at production sizes | **Needs an oracle on the T2 ladder** before any training |
| Global affine correction (4, item 10) | At most 1.8× on T1, and worse at 5 iterations | Not on small meshes; covered by the coarse-level oracle |
| Curvature input (4, item 1) | Swapping the length or the direction of NeDO's update for the Jacobi one is 2× to 250× worse, growing with the budget. The Jacobi step alone is exact on easy steps | Not as its own variant. The Jacobi step enters as a basis vector of the coefficient network |
| Learned acceleration around VBD (4, item 2) | Not bounded; VBD's numbers on generated scenes are not trusted yet | Dropped as its own variant, for the same reason |
| Robust normalization (4, item 6) | Would address the put-back failure of 9.2 | Fallback. The coefficient form removes that failure by construction |
| Convex potential (3.2) | Direction failures are 0.2% of iterations | **Dropped** from the method |
| Step-length control (3.5), better scale | 1.1× to 1.2× from an exact step length per body | Dropped |
| Truncation anchor (6.5; 4, item 9) | 10% at most. The gradient-projection variant was not built | Dropped for now |
| Unrolled loss with truncation (4, item 4) | Truncation causes 0.7% of bad iterations at most | Deferred |
| Spatial adaptivity (4, item 12) | Not measured | Open |

### 9.4 What this does to the thesis

The thesis of 8.3 was "fewer, cheaper iterations that are safe at small budgets". Stage 1 keeps the sentence and changes what carries it.

- **Cheaper iterations is now the main claim, and the one the premise depends on.** NeDO has the rate of preconditioned CG. Its only edge is reaching that rate with one gradient and one small network pass, with no Hessian blocks. The method has to make that pass cost about one gradient.
- **Fewer iterations comes from the start and the first few steps, not from the rate.** The initial guess and the quasi-Newton span are the two measured levers at 5 to 10 iterations. Nothing measured improves the asymptotic rate of a one-ring method.
- **Safety comes from a check, not from construction.** The bad steps are too long, not uphill, so the convex construction of section 3 would not remove them. An energy check does, at 1/60 s.
- **A time step of 1/60 s already works at 5 iterations.** That is five times fewer solves and detections per frame than the paper's 1/300 s. It is the largest lever on frame cost (7.2) and the reimplementation has it today. 1/30 s is out of reach for every method tested.

Two risks to the thesis that stage 2 does not remove:

- **Mesh size.** At 37K vertices NeDO needs about 200 iterations for two digits, and Newton-CG needs two. A paper that claims speed at the paper's scale (23K vertices and up) needs either a coarse correction or a small fixed budget whose visual error is acceptable. The second is how the paper itself operates, and it has to be argued with error measurements on large scenes.
- **Newton-CG.** In GE it is ahead of every one-gradient method here. The argument against it is cost on a GPU and under contact (detections per Newton iteration, line searches), which only the CUDA phase can make. A learned network used as the preconditioner inside CG is the fallback direction if the learned iteration cannot beat it.

### 9.5 Stage 2 variants

Chosen by the decision rules of `experiment-suite.md`, section 10. Each trains to the screening length of 250K steps with two seeds, using the shipped optimizer setting (Adam, 3e-4).

| Priority | Variant | What is trained | Advances if |
|---:|---|---|---|
| 1 | V0, baseline seed | Shipped configuration, second seed, 500K steps | Always; gives the seed noise of the shipped setting |
| 1 | V1, smaller network | Width 48 and width 32 | Residual ratio within seed noise of width 96 at 5 to 30 iterations |
| 2 | V1b, smaller aggregation | Width 48 with the aggregation block at 1× instead of 4× | Same |
| 2 | V2a, coefficient network | Per-vertex mixing weights over gradient, neighbor mean and both histories, on rotation-invariant inputs | Matches width 96 within seed noise at 5 and 10 iterations with at least 5× fewer multiply-adds |
| 2 | V2b, coefficient network with the Jacobi step | V2a plus the block-Jacobi step in the basis | Beats width 96 by more than 1.5× at 5 and 10 iterations, and leaves already-solved steps alone. It pays a block pass per iteration, so a tie is a loss |
| 3 | V5a, budget-aware | Shipped architecture with the iteration index and the budget as inputs | Beats the baseline by more than 1.5× at 5 iterations, or is safe at 3 iterations and 1/60 s without the check |

Evaluated on every variant with no training: the constant-acceleration initial guess, and the energy check with halving.

Not trained: V3 (curvature input), V4 (convex potential), V6 (robust normalization), V7 (MeanFlow stride), V8 (acceleration around VBD), the unrolled loss of V5, and V9 (subspace correction) until its oracle has run at scale.

What each variant needs:

- V0 and V1 run with the existing `train.py` (`--width`, `--seed`). They can start now.
- V1b, V2 and V5a need the network and the feature builder to be selectable in `train.py` and `build_features`, which the other agent owns.
- Alongside the training, one more no-training oracle: exact minimization over a coarse grid of trilinear modes on the T2 ladder, to bound the coarse level.

### 9.6 What is not trusted

- **VBD on generated scenes.** It ends already-solved steps with the full residual of the previous position and overflows a contact table on one stack scene at 1/30 s. This looks like how the suite drives VBD, and is not diagnosed. No VBD number from T2 to T4 is used above.
- **T2 at 5 iterations.** One scene's steps end 1e8 worse than the guess. Not diagnosed.
- **Drift.** Carried-state drift and settling motion are not separated (2.6 in the table above).
- **Small meshes.** Every oracle ran on meshes under 1,100 vertices. The quasi-Newton and mean-flow bounds may not hold at scale.
- **Testbed cost weights.** The GE weights are JAX timings. The block pass and the network will both cost differently in CUDA, and the equal-cost verdict moves with them.
