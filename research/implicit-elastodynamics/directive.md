<!-- Loop directive for the implicit-surface elastodynamics direction, written 2026-12-13 at the user's request.
     Read it at the start of every iteration. Changes come only from the user; record them as dated amendments at the end. -->

# Directive: mesh-free, intersection-free elastodynamics on implicit geometry

## Objective

Find out whether an elastic solid represented only by a signed distance field (SDF) can be simulated by our projected Newton–Krylov machinery: Newton–PCG, the constitutive laws, the cubic barrier, DAT-style feasible steps and the implicit adjoint. It must stay intersection-free and differentiable, at equal physical accuracy, and the target is to be faster than the tetrahedral `newton_mk` solver. No tetrahedral or surface mesh is ever built for the simulated body.

Research question (from the proposal): *can a continuously represented elastic solid be simulated with a sparse, GPU-resident Newton–Krylov solver while keeping certified intersection-free contact, without ever constructing an explicit surface or volumetric mesh?*

The background, maths and literature leads are in `research/implicit-elastodynamics/proposal.md`. Sections 1–9 there are an external assistant's unverified proposal; section 10 holds our own notes. Treat all of it as hypotheses.

The expected contribution, in order of value:
1. A certified, local feasibility rule for continuous deformation fields (a continuous DAT), probably built on the convex-hull property of nonnegative, linearly precise bases (proposal §10.1).
2. Mechanical cost that scales with deformation resolution and not geometric detail (hierarchical bases over a fixed SDF).
3. Speed from structured layout: stencil Hessians, matrix-free products and geometric multigrid.

## Where things live

- Branch `implicit-elastodynamics` (from `main` at `e124a6c`). Package code goes under `src/diff_vbd/solver/implicit/`, selectable by an explicit solver name and opt-in. VBD and `newton_mk` must not change behaviour, and their tests must keep passing.
- Experiment drivers, results and notes go in `research/implicit-elastodynamics/` (`results/` for outputs). `research/` stays untracked, as on `main`.
- Log: `research/implicit-elastodynamics/log.md`. Continue the global iteration numbering of `research/loop-log.md`, whose last iteration is 150. Each entry records: the phase and question, the change, the expectation, the measured result with commands and hosts, the checks, and the next step.
- Literature: `research/implicit-elastodynamics/literature.md`.

## Phases and gates

Work in order. A phase ends when its gate is met. Some gates require a stop for the user.

**P0: literature and maths check (at most 2 iterations).**
- Check that each paper cited in proposal §1 exists and says what is claimed (the two 2026 entries especially). Record the claims as checked or not found.
- Find the closest prior work for:
  - embedded, immersed or B-spline (isogeometric) elastodynamics with Newton solvers;
  - cut-cell stabilisation (aggregation, ghost penalty, extended B-splines);
  - barrier or IPC contact on curved, high-order or spline geometry, including convex-hull-based CCD for Bézier and spline elements;
  - SDF–SDF contact and CCD;
  - certified collision-free steps for continuous fields.
- Check the maths of proposal §§3–6 and §10 on paper: the norm bound, the convex-hull property, the envelope-theorem gradient and the conditions under which it holds.
- Update the novelty table.
- **Gate:** if a published method already gives certified, local, intersection-free steps for continuous deformation fields, stop and report with a reframing proposal. Otherwise continue.

**P1: mechanics without contact.**
- Build the pieces:
  - SDF reference geometry, analytic first, then a sparse voxel SDF;
  - a sparse trilinear coefficient grid over the cells that intersect the body;
  - precomputed quadrature and basis gradients in material space;
  - the inertia, elastic and gravity terms with the existing constitutive laws;
  - the JAX Newton–PCG path as the reference implementation.
- Scenes:
  - the clamped bars of `benchmarks/newton_mk/scenes.py` (bar5k, bar37k, bar280k geometry);
  - at least one geometry-rich clamped body where conforming meshing is the costly part. Boxes are trivially meshed and would hide the point.
- Measure error against a ground truth: a fine tetrahedral `newton_mk` solve of the same shape, and the converged deflection for the bars. Quote tip displacement, strain energy and displacement L2 against wall-clock, as accuracy/cost curves for both solvers.
- Measure cut-cell conditioning (smallest occupied volume fraction against PCG iterations). Apply a standard remedy from P0 before inventing one.
- **Gate (always stop for the user):** report the equal-accuracy table and curves, the conditioning findings, and a recommendation to continue, change basis (B-splines, hierarchy) or stop.

**P2: contact with analytic colliders.**
- Surface quadrature samples on the zero level set in material space, cubic barrier against the plane and bowl SDFs, friction as in `newton_mk`, and a per-sample feasible-step rule.
- Scenes: bowl, drop1k, drop8k, drop64k geometry, plus the P1 geometry-rich body dropped onto the plane.
- Add a dense-sampling penetration audit: sample the deformed surface far more finely than the solver does and check signs. It must report zero penetrations.

**P3: deformable–deformable contact.**
- Samples of one body against the other body's field, evaluated in material space through its basis. Never evaluate $\chi^{-1}$ (proposal §10.2).
- Hierarchical detection over cells.
- Scenes: stack3, stack10, pile20.
- Continuous closest-point patch optimisation only if samples are measured to be inadequate (proposal §10.3).

**P4: certified feasibility (the main contribution).**
- Write the continuous-DAT rule and its proof in `research/implicit-elastodynamics/feasibility.md` before coding it. The proof must cover:
  - candidate coverage: no contacting pair may be missed;
  - the linear-update sweep;
  - self-contact;
  - injectivity, given that a positive local det F is not enough.
- Implement it, tighten it hierarchically (knot insertion or subdivision), and measure how much it restricts steps against per-sample truncation.
- Test on adversarial scenes: thin features, fast impacts and folding self-contact. The P2 audit must stay at zero.
- **Gate:** if the proof fails or the bounds are too loose to be useful (step restriction measured, not guessed), stop and report.

**P5: differentiability.**
- Implicit adjoint at the converged state, with the three checks per path used for `newton_mk`: forward against the JAX reference, the derivative rule against the JAX reference, and finite differences.
- Add derivatives with respect to SDF parameters (shape optimisation). This is a capability the mesh solver lacks.
- State the tolerance below which gradients are trusted.

**P6: GPU speed.**
- Only after P1–P4 hold up. Structured-stencil CUDA kernels, matrix-free Hessian–vector products, nested geometric multigrid (the existing coarse grid is already trilinear; proposal §10.5), all through jax.ffi as in `newton_mk`.
- Compare against the `newton_mk` megakernel at equal physical accuracy on the same idle host.

## Rules

- **The yardstick is equal physical accuracy.** Compare wall-clock at matched error against a common ground truth, never at equal DOF counts or equal residual tolerances. State which parts are CUDA and which are JAX in every table. Report the median and spread over repeats. Exclude compilation, and charge every stage, including set-up and SDF preprocessing.
- Verify every number against the output before writing it. Do not present a mechanics speed-up as a contact result or the reverse. Do not claim intersection-freedom before P4's proof and audit are done.
- Keep the JAX path as the reference and the control. Every new path is opt-in.
- Two attempts at the same sub-goal that fail or gain under 5% mean: record it, move on, or stop for a decision.
- Literature searches may use the web. Never put the user's name, email or project details in queries or requests to any external service.

## Standing constraints (unchanged from earlier directives)

- No heavy compute on the Mac: tests, solves and timing run on the linbox hosts.
- linbox01, linbox02 and linbox03 are all allowed. linbox02 is the timing host. linbox03 is a VM with slow cross-thread wake-ups, so never take timings there. Check load before trusting any timing, and take both sides of a comparison on the same idle GPU.
- GPUs are shared. Run preflight before every launch, take only part of the free memory, and never kill other users' processes or the user's own jobs (for example `fi-comp-design/bench_solver.py`). On the hosts use only `~/diff-vbd-suite` and `~/nedo-runs/suite` (a new subfolder `~/nedo-runs/suite/implicit/` is fine). Do not prune or clear Docker.
- Build CUDA only on linbox01 with `/usr/local/cuda-13.0` (pass `--nvcc /usr/local/cuda-13.0/bin/nvcc`), after checking it matches jaxlib's CUDA version.
- Do not commit, push or open pull requests unless the user asks.
- Do not start network training (no learned bases in this programme unless the user changes this).
- Leave the parked NeDO and safety-filter work as it is.

## Stop and report

Stop and report:
- at the P0 gate if the novelty collapses;
- always at the P1 gate;
- at the P4 gate if the proof or the bounds fail;
- when a decision on scope or resources is needed;
- when the full programme is done: P1–P5 hold, and P6 shows an equal-accuracy speed result against the `newton_mk` megakernel, or shows that the gap is algorithmic.

## Amendments

- 2026-12-13 (user, after iteration 152): "Use linbox02." Run this programme's compute on linbox02 (it was already the timing host). Use linbox01 only to build CUDA, and linbox03 not at all unless the user says otherwise.
- 2026-12-13 (user, after iteration 153 began): **gyroids as the programme's demonstration geometry.** Source: a second external-assistant note filed by the user; its citations and images are unverified, and its scaling chart is a hypothesis, not data. Changes:
  - **P1 geometry-rich body = a sheet gyroid.** $g(\mathbf x)=\sin kx\cos ky+\sin ky\cos kz+\sin kz\cos kx$, $k=2\pi/\ell$, body $\{|g|\le c\}$ intersected with a box. $g$ is not an SDF. Use $\phi=(|g|-c)/L$ with $L=2\sqrt3\,k$ (each component of $\nabla g$ is bounded by $2k$), intersected with the box by `max`. This is 1-Lipschitz, so cell classification stays conservative. It is only a lower bound on distance: P2/P3 must not use it as the contact gap without a closest-point refinement or a certified bound. Add the gyroid SDF to `src/diff_vbd/solver/implicit/sdf.py` with a test that $|\nabla\phi|\le1$ on samples.
  - **Thin walls versus cell size.** With wall thickness $t\approx 2c/|\nabla g|$ and cell size $h$, measure accuracy against $h/t$ (P1 table: at least $h/t\in\{0.25,0.5,1,2\}$).
  - **Disconnected material in one cell.** When a kept cell holds two or more disconnected pieces of material (connected components of $\{\phi<0\}$ within the cell, found on the quadrature sub-cells), duplicate the cell's nodes once per piece, as in virtual-node and CutFEM methods. Each piece gets its own complete trilinear basis, so the basis stays nonnegative and the hull property of `feasibility.md` §1 holds per piece. This is required before P3 on gyroids. P4's per-cell certification works per piece, never per cell, and `feasibility.md` must say so. Measure the spurious coupling with and without duplication on two parallel walls closer than $h$.
  - **Hierarchical, topology-aware bases** (local refinement by strain, curvature and contact, respecting the piece duplication above) are the planned remedy for $h\gg t$. They belong in P1's recommendation at the gate, not in P1's first code.
  - **Shell baseline: a scope decision.** A shell FEM baseline for sheet gyroids is plausible reviewer demand. Do not build it. Raise it at the P1 gate stop with a cost estimate.
  - **P3/P4 demos.**
    - P3: two gyroid blocks colliding head-on (compress, buckle, rebound).
    - P4 adversarial set: a gyroid compressed into widespread self-contact, then released. The dense penetration audit must report zero.
    - End goal, after P3 and P4 hold: two interlocking, initially separated gyroid networks under relative translation and rotation, with friction.
  - **P5 showcase.** Derivatives with respect to gyroid parameters (period $\ell$, thickness $c$, orientation, grading) through the implicit adjoint, checked by finite differences, then a small design optimisation (e.g. peak transmitted force plus mass) on the head-on collision. State which terms are not differentiated (basis activation and piece topology changes, the contact pair set).
  - **P6 scaling experiment.** A fixed bounding box filled with $2^3,4^3,8^3,16^3,32^3$ unit cells.
    - For each: geometry preprocessing time (including tetrahedral meshing for `newton_mk`, with the mesher named), mechanical DOFs, collision-representation memory, peak GPU memory, detection and assembly time, Newton and PCG counts, total wall-clock, physical accuracy against a common reference, and the penetration audit.
    - Run on idle linbox02, both solvers. Report only measured points. Stop for a resources decision if the largest cases do not fit.
  - **P0 follow-up (one iteration, at the start of the gyroid work).** Check the gyroid simulation and TPMS crash literature cited in the note, and search for prior SDF-native or immersed simulation of TPMS lattices with contact. Add findings to `literature.md`.
- 2026-12-13 (user, at the P1 gate): "Skip the shell baseline, continue to P2. Use newton_mk."
  - No shell baseline: the scope question is closed.
  - P1 gate passed; proceed to P2.
  - The tet side uses `newton_mk`. That covers both the ground truth and the baseline in every equal-accuracy comparison from now on, as the P1 text asked.
  - First step: re-run the P1 gyroid tet reference with `newton_mk`, as a static solve: one implicit step with a large dt, zero gravity, and the plates held by Dirichlet position groups.
- 2026-12-14 (user, during iteration 162's reruns): "Use linbox03 from now on." This replaces the 2026-12-13 "Use linbox02." amendment and the loop prompt's "all compute on linbox02; never linbox03".
  - All of this programme's compute and timings now run on linbox03; linbox01 is still used only to build CUDA.
  - The tree was copied to linbox03 `~/nedo-runs/suite/implicit` (src with a CUDA venv, `newton_mk_build`, p1, p2). `mesh-env`, used only by the P1 gyroid mesher, was not copied.
  - Timings from linbox02 and linbox03 are not mixed. Every equal-accuracy speed table is re-timed on linbox03 with both solvers, idle GPU, load checked. The linbox02 numbers stay in the log as history.
  - Earlier notes call linbox03 a VM with slow cross-thread wake-ups (up to ~10x per GPU call, 2026-12-06/10); the per-call latency is measured on the first runs and reported with every table.
- 2026-12-14 (user): "Don't touch linbox01, just a reminder." No jobs, builds or file changes on linbox01 unless the user says otherwise; a CUDA rebuild, if one is ever needed, is a question for the user. (Earlier on 2026-12-14, before this, a render-bundle attempt ran there briefly and left files under `~/nedo-runs/suite/implicit` and `~/nedo-runs/viz`; they are left as they are.)
- 2026-12-15 (user, at the end-of-P2 stop): "(b) and (c). (b) Should consist of the same relentless CUDA engineering that was involved in newton_mk." Before P3, two work items, in this order of priority but run in parallel where compute allows:
  - **(b) A CUDA path for the trilinear SDF basis**, engineered like `newton_mk`: fused kernels for the basis' quadrature (energy, gradient, Hessian-vector or assembled blocks), the matrix-free or block PCG, the contact detection against colliders, the working-set direction QP and the feasible step, all on the GPU. The goal is to remove the host-side contact loop that dominates the gyroid gap (iteration 168), and then to keep cutting wall-clock per step as `newton_mk` did: profile, fuse, measure, repeat.
    - Opt-in code under `src/diff_vbd/solver/implicit/` (CUDA sources in a subfolder there, built like `newton_mk/build.py`); `newton_mk` and VBD unchanged; the JAX path stays as the reference, and every CUDA kernel is checked against it (trajectory differences reported, as in iterations 166-167).
    - Equal physical accuracy against a stated reference stays the yardstick; re-time on idle linbox03 with both solvers.
    - CUDA builds: linbox01 is not to be touched, and linbox03 has no system toolkit. Builds run on linbox03 against a user-space CUDA 13 toolkit (pip wheels in a venv under `~/nedo-runs/suite/implicit`), matching the JAX plugin's CUDA major. If that cannot work, stop and ask.
  - **(c) A gyroid reference with an uncertainty**: set up the P1 mesher (marching cubes + fTetWild) on linbox03 in a fresh environment, mesh res 96 (and 128 if it fits), run `newton_mk` on the gyroid drop, and state a reference with its uncertainty. Name and time the mesher (P6 needs it).
- 2026-12-17 (user, after iteration 177's estimate of ~10–20 ms per Newton iteration even after a device port): "go ahead with the full CUDA working-set port, then continue the loop."
  - (b) continues with the device-resident Newton iteration: the working-set direction (adds with the ratio band, releases, the `seen` test, targets and the non-descent fallback), the active set's pruned multipliers and KKT residual, the feasible step, the Armijo search and the stop and stall tests, all on the GPU, with one host read per time step as the target.
  - The small symmetric factorisations get their own kernel (pivoted Cholesky or Jacobi; iteration 177).
  - Staged like stages 1–2: each stage is checked against the host rounds (working sets identical on the bowl; trajectories equal to the solver tolerance on the gyroid) before the next. Host fallbacks (bounded least squares when the pruning does not settle) may stay on the host as rare exits.
  - The code stays opt-in under `src/diff_vbd/solver/implicit/`; `GpuProblem`'s host rounds remain the reference for the port.
- 2026-12-17 (user, at iteration 179's stop, choosing option 2): "Open the solver-robustness track, then continue the loop."
  - (c) continues through a solver-robustness track. The working-set direction of the reference (`Problem._direction`, reproduced by `GpuProblem` and `DeviceProblem`) gets a QP subsolver that is correct for degenerate, linearly dependent constraint sets, because the gyroid at h = 1/64 stalls without one (iteration 179).
  - Then the equality baselines are redone against the new reference, and the nested 16/32/64 gyroid reference is produced with its uncertainty.
  - Changes go into the reference (`newton.py`) first. The CUDA paths follow it and are checked against it as before.
  - Prefer a design that leaves the existing trajectories unchanged where the current rule converges, so that earlier equality checks still hold; where it cannot, re-run them.
  - (b) speed work continues alongside, where compute allows.
- 2026-12-18 (user, at iteration 180's stop): "Redefine the yardstick to steps 0–20, then continue the loop."
  - On the gyroid, equal physical accuracy is now measured over steps 0–20 (t ≤ 20 dt = 1/3 s). Iteration 180 found that the nested 16/32/64 series converges there, with ratios ~1.7–2 per halving, but not after step ~30, where the contact sequence changes with h.
  - The reference is h = 1/64 (`rob_gyroid64`). The quantities are the COM trajectory over steps 0–20 and the probe field at step 20; the step-60 probes are dropped. Its uncertainty is the Richardson estimate from the 16/32/64 series over the same window.
  - Every gyroid comparison uses the same window, the `newton_mk` tet side included. The bowl and drop scenes keep their full-length yardsticks.
- 2026-12-19 (user, earlier the same day, after iteration 196): "linbox01 is free right now." The user chose "Yes, while it stays idle". All compute and timings run on linbox01 while it stays idle: never linbox03, avoid linbox02. If another user's job appears on linbox01, stop launching and report. Timings never mix hosts in one table.
- 2026-12-19 (user, loop prompt after iteration 218): **priority order within P2 track (b) and the later phases.**
  a. Incremental working-set factorisation (P2 (b), next): reuse the pivoted factor across pure-add rounds instead of refactoring. First measure the share of pure-add rounds and the factorisation work they would avoid (iteration 219).
  b. Geometric multigrid preconditioning (P2 (b)): a coarse correction in the PCG from the nested trilinear spaces. The transfer operators are defined per material piece, so duplicated nodes are never coupled across pieces. Compare against block-Jacobi per CG iteration and per window.
  c. Adaptive continuous feasibility certification (P2 (b), feeding P4): subdivide material patches only where their current or swept convex hulls cannot be separated from the collider, instead of generating guards uniformly. The dense audit must stay at zero penetration, and the argument goes into `feasibility.md` for the P4 proof.
  d. Deformable–deformable contact and self-contact (P3): continuous DAT between two deforming bodies and within one, forward maps only, never χ⁻¹.
  e. Differentiable gyroid design (P5): optimise wall thickness, period or spatial grading through the mechanics, without remeshing.
  - No phase gate is skipped to reach a later item. Items of later phases are noted and wait for their phase.
  - Every change must keep the bowl and gyroid audits at zero penetration.
