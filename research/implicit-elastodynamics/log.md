# Loop log: implicit-surface elastodynamics

Directive: `directive.md` (read it at the start of each iteration). Background: `proposal.md`.
Iterations continue the global numbering of `research/loop-log.md` (last there: 150). Branch: `implicit-elastodynamics`.

## 2026-12-13: set-up (not an iteration)

The user asked to investigate the implicit-surface elastodynamics direction. Proposal filed (`proposal.md`, with our notes in its section 10), directive written, branch `implicit-elastodynamics` created from `main` (e124a6c). The uncommitted `newton_mk` changes of iteration 150 (raw block default, `coarse_cells = 0`) were in the working tree when the branch was created and are not part of this work. Next: P0, literature and maths check.

## Iteration 151 (2026-12-13): P0, literature

- **Question.** Do the papers cited in proposal §1 exist and say what is claimed? What is the closest prior work to the planned contribution (certified, mesh-free, intersection-free steps for a continuous deformation field)?
- **Change.** Wrote `literature.md`. Web searches only (Mac, no compute). No personal or project details were in the queries.
- **Expectation.** Some of the 2026 citations could be wrong. A close competitor might exist in isogeometric contact.
- **Result.**
  - All seven citations exist and are described fairly. FreeForm is CVPR 2026 (arXiv 2605.29318). Nielsen & Erleben is CGF 45(8) 2026. Both were checked from abstracts and summaries only.
  - Closest prior work, not in the proposal:
    - Embedded IPC (2024): elasticity on a coarse embedding mesh, contact on the fine surface mesh, certified by ACCD on linear trajectories.
    - High-Order IPC (2023): contact on a linear collision proxy, chosen because conservative curved CCD is costly.
    - An IGA 2025 abstract, Immersed Incremental Potential Contact: immersed B-spline elasticity plus IPC. Only the abstract was found.
    - Sichetti et al. 2025: conservative continuous validity of high-order elements along linear trajectories. This bears on P4's injectivity part.
  - Nothing found certifies intersection-free steps for a continuous field *without a surface mesh*.
- **Checks.** Each entry is marked with how it was checked (search summaries; no full texts read yet).
- **Consequence.** The novelty has narrowed but not collapsed. The contribution must be framed as "certification from the basis, no surface mesh", against Embedded IPC. An Embedded-IPC-style baseline (coarse basis plus contact at fine resolution) belongs in P2/P3. IIPC is a watch item.
- **Next (iteration 152, last P0 iteration).** The maths check of proposal §§3–6 and §10 on paper: the norm bound, the convex-hull property for trilinear and B-spline bases along linear updates, the envelope-theorem gradient and its conditions. Then the P0 gate verdict.

## Iteration 152 (2026-12-13): P0, maths check and P0 gate

- **Question.** Are proposal §§3–6 and our §10 correct? Do the convex-hull and norm bounds hold for the candidate bases? Does the envelope-theorem gradient hold, and under what conditions?
- **Change.** Derivations written in `feasibility.md`. Numerical check `p0/check_maths.py` (output in `p0/check_maths.json`).
  - Command: `scp` to `linbox01:~/nedo-runs/suite/implicit/p0/`, then `cd ~/diff-vbd-suite && JAX_PLATFORMS=cpu nice -n 10 uv run --no-sync python .../check_maths.py`.
  - Host: linbox01, CPU (load 2.05), a few seconds.
- **Expectation.** The properties hold for trilinear and B-spline bases. The gradient holds for unique minimisers.
- **Result (copied from the JSON).**
  - Trilinear: min weight 0, partition-of-unity error 2.2e-16, linear-precision error 1.3e-15, hull identity 1.8e-15, norm bound never exceeded (margin −0.078).
  - Cubic B-spline (Greville = nodes): 0, 4.4e-16, 2.7e-15, 2.2e-15, margin −0.95.
  - 2:1 trilinear refinement reproduces the field to 6.7e-16.
  - Plane separation along linear updates: 0 violations in 40,000 point/time samples.
  - Envelope gradient on two deformed spheres (d = 0.540): largest relative error against central differences 5.8e-7 (12 coefficients).
  - Extended-B-spline basis: minimum weight −1.0.
- **Checks.** Proposal §3 (F, the mass matrix, the block Hessian $A^TCA$ with $A_{ki}=\nabla B_i^T\otimes I$) and §5's barrier Hessian were rederived and found correct. The envelope gradient requires d > 0 and a unique minimiser (Danskin); the Hessian also requires the minimiser to be isolated.
- **Findings that change the plan.**
  1. The convex-hull property gives a per-cell DAT directly. A fixed plane plus endpoint checks on control points certifies the whole material cell over the step. This is proven in `feasibility.md` §2.
  2. **Cut-cell stabilisation must not change the basis.** Extended B-splines and extrapolation-based aggregation give negative weights and break the certification. P1 will use a finite-cell α-method (weak stiffness in the empty part of cut cells), with ghost penalty as the alternative. The α-method also addresses folding of the empty parts of cut cells (feasibility §4).
  3. Trilinear is the P1 basis: 27-block stencil, against 125 and 343 for quadratic and cubic B-splines, and about 15 for tets.
- **P0 gate verdict.** The novelty has narrowed (Embedded IPC; IIPC to watch) but has not collapsed, so continue to P1. Not a stop.
- **Next (iteration 153, P1).** Design and first code of `src/diff_vbd/solver/implicit/`:
  - analytic SDF primitives (box, plus a CSG/smooth-union body for the geometry-rich scene);
  - a sparse trilinear grid over the cut and interior cells;
  - cut-cell quadrature by octree subdivision of the SDF;
  - the α-method;
  - assembly reusing `solver/constitutive.py`;
  - first a static cantilever check against the tetrahedral solver on bar5k geometry.

  Look at how `newton_mk`/`static.py` expose energy, gradient and Hessian first, so the reuse is real.

## Iteration 153 (2026-12-13): P1, the core: SDF trilinear model, tet model, one shared Newton–PCG

- **Question.** Can the existing constitutive code drive an SDF-defined trilinear discretisation? Does a static cantilever converge on it and agree with tetrahedra?
- **Change.** New opt-in package `src/diff_vbd/solver/implicit/` (imported nowhere else; VBD and `newton_mk` untouched):
  - `sdf.py`: analytic SDFs (box, sphere, torus, capsule, union, intersection, difference, smooth union) in `jax.numpy`.
  - `grid.py`: sparse trilinear grid. Cells are kept by the conservative Lipschitz test, so every material point has a complete, nonnegative partition-of-unity basis. Quadrature: octree cut cells to `depth`; a sub-cell counts as full or empty by the Lipschitz test or by sign agreement at 8 corners and 8 Gauss points, which affects quadrature only. Finite-cell α (default 1e-4) weights the empty part, in both elastic and mass weights.
  - `tets.py`: linear tets in the same form (4 nodes, 1 point), plus an unjittered Kuhn box.
  - `model.py`: `QuadratureModel`. Every point has `F = I + Σ_k u_k ⊗ ∇B_k`, so one engine serves both discretisations.
  - `newton.py`: the JAX reference.
    - Incremental potential (static when `dt=None`).
    - Projected Newton: per-point 9×9 d²W/dF² clamped to PSD.
    - Matrix-free PCG with an exact 3×3 block-Jacobi preconditioner.
    - Inexact forcing min(0.5, √ratio).
    - Armijo backtracking. A trial whose energy change is at rounding level (relative 1e-12) is accepted if the gradient norm falls; without this the bar stalled at ratio 4.8e-8.
  - Tests: `tests/test_implicit.py`, 8 tests.
- **Expectation.** Trilinear (Q1) hexes lock less in bending than linear tets at equal node count.
- **Result** (linbox02, CPU, `JAX_PLATFORMS=cpu`, source copy in `~/nedo-runs/suite/implicit/src`):
  - Tests: **8 passed** (14.5 s). They cover:
    - aligned-box node and point counts and exact volume;
    - sphere volume convergence, partition of unity and gradient sum;
    - the affine patch test for trilinear (torus with cut cells) and for tets;
    - the hull identity;
    - the projected Hessian product against autodiff at rest, and the gradient against central differences (static and dt = 1/60);
    - the block diagonal against Hessian columns;
    - a coarse static bar on both discretisations.
  - Static cantilever: E = 1e6, ν = 0.3, ρ = 1e3, g = 9.81, bar 1 × 1/8 × 1/8 clamped at x = 0, stable Neo-Hookean, from rest, tol 1e-8. Tip = displacement at (1, 1/16, 1/16):

| model | nodes | points | Newton | CG | tip (x, y, z) | elastic energy |
|---|---|---|---|---|---|---|
| trilinear h = 1/16 | 153 | 512 | 60 | 4152 | (−0.2211, 0, −0.5914) | 16.1611 |
| trilinear h = 1/32 | 825 | 4096 | 66 | 8752 | (−0.2492, 0, −0.6227) | 16.7380 |
| tet h = 1/32 | 825 | 3072 | 66 | 13039 | (−0.1977, 0.0322, −0.5633) | 15.7571 |
| tet h = 1/64 | 5265 | 24576 | 72 | 29090 | (−0.2416, 0.0100, −0.6149) | 16.6557 |

- **Reading** (provisional; there is no ground truth yet):
  - The sag is large (tip z ≈ −0.62, x ≈ −0.25), so the problem is strongly nonlinear.
  - At equal node count (825), trilinear's tip and energy lie beyond tets at 6.4x the nodes (5265). Both increase monotonically with refinement, so trilinear is closer to converged. This is consistent with Q1 locking less than Kuhn tets.
  - The tets show a spurious lateral tip displacement (y = 0.032 and 0.010) from the anisotropy of the Kuhn split; trilinear is symmetric (y = 0).
  - Newton needs 60–72 iterations because the full load is applied from rest in one solve; dynamic steps will be easier. All runs converged.
- **Checks.** Every number above was copied from the run's output.
- **Next (iteration 154).** The equal-accuracy study of the bars on the linbox02 GPU:
  - a ground truth from extrapolation over both discretisations at fine resolution (trilinear to h = 1/128, tets to h = 1/256);
  - tip, energy and displacement L2 (needs tet point location) against JAX wall-clock;
  - dynamic steps at dt = 1/60 as in the speed table;
  - then the geometry-rich clamped body (smooth-union/CSG) to exercise cut cells and α.

## Iteration 154 (2026-12-13): P1, equal-accuracy study of the clamped bar; gyroid SDF; gyroid literature

- **Question.** At equal physical accuracy against a common reference, how do the trilinear SDF basis and linear Kuhn tets compare in nodes and wall-clock, for a static and a dynamic clamped bar?
- **Change.**
  - `p1/bar_study.py`: static and dynamic, both discretisations through the same projected Newton–PCG; tip, elastic energy, and 2000 sample points for L2. Tet point location in the Kuhn grid.
  - `p1/analyse_bar.py`: Richardson extrapolation per discretisation from its three finest runs; the reference is the mean of the two extrapolations.
  - Gyroid SDF in `sdf.py` with a test (see the deviation below). Fixed a NaN gradient of `sdf.box` inside the box, which matters for P5.
  - `literature.md` §4: the gyroid/TPMS follow-up.
- **Setup.**
  - Commands: `run_bar_study.sh` in `linbox02:~/nedo-runs/suite/implicit/p1/` (GPU JAX 0.12.1 via `uv sync --extra cuda` in `~/nedo-runs/suite/implicit/src`). Outputs `static.jsonl`, `dynamic.jsonl` and `bar_study.log`, copied to `p1/results/`.
  - Material: E = 1e6, ν = 0.3, ρ = 1e3, g = 9.81, stable Neo-Hookean, bar 1 × 1/8 × 1/8 clamped at x = 0.
  - Static: from rest, tol 1e-8. Dynamic: 30 implicit-Euler steps, dt = 1/60, tol 1e-6 per step.
  - The trilinear grid is aligned with the box, so there are no cut cells. This is the best case for trilinear; cut cells come with the gyroid.
- **Expectation.** Q1 hexes beat Kuhn tets at equal nodes; both converge at second order.
- **Result.** All 20 runs converged; no unconverged dynamic step.
  - **References.**
    - Static tip z: trilinear extrapolates to −0.635225 (order 1.83), tet to −0.635259 (order 1.88), so the reference is −0.635242. Tip x −0.260712. Energy 16.974717 (the two agree to 4e-5).
    - Dynamic, step 30: tip z −0.850418 / −0.850408 (orders 1.79 / 1.89), reference −0.850413. Tip x −0.612967. Energy 43.154363 (trilinear 43.156627, tet 43.152098).
    - L2 reference field: trilinear h = 1/128. The finest tet differs from it by L2 8.5e-4 (static 1.4e-3), which bounds the L2 reference's uncertainty.
  - **Static** (relative errors; seconds = Newton loop wall-clock, JAX on GPU, compilation excluded):

| kind | h | nodes | tip z err | energy err | L2 err | s | Newton | CG |
|---|---|---|---|---|---|---|---|---|
| trilinear | 1/8 | 36 | 2.20e-1 | 1.62e-1 | 2.63e-1 | 0.39 | 50 | 1839 |
| trilinear | 1/16 | 153 | 6.91e-2 | 4.79e-2 | 8.72e-2 | 0.51 | 61 | 4253 |
| trilinear | 1/32 | 825 | 1.97e-2 | 1.39e-2 | 2.40e-2 | 0.97 | 66 | 8848 |
| trilinear | 1/64 | 5265 | 5.54e-3 | 4.10e-3 | 5.30e-3 | 4.83 | 71 | 18589 |
| trilinear | 1/128 | 37281 | 1.57e-3 | 1.20e-3 | ref | 60.2 | 74 | 37247 |
| tet | 1/16 | 153 | 3.36e-1 | 2.59e-1 | 3.94e-1 | 0.51 | 52 | 4877 |
| tet | 1/32 | 825 | 1.13e-1 | 7.17e-2 | 1.47e-1 | 1.08 | 66 | 13031 |
| tet | 1/64 | 5265 | 3.20e-2 | 1.88e-2 | 4.22e-2 | 5.35 | 70 | 28990 |
| tet | 1/128 | 37281 | 8.65e-3 | 5.14e-3 | 1.01e-2 | 65.4 | 75 | 58834 |
| tet | 1/256 | 279873 | 2.32e-3 | 1.42e-3 | 1.41e-3 | 845 | 86 | 102643 |

  - **Dynamic** (per-step means over 30 steps):

| kind | h | nodes | tip z err | energy err | L2 err | s/step | Newton/step | CG/step |
|---|---|---|---|---|---|---|---|---|
| trilinear | 1/8 | 36 | 1.03e-1 | 5.5e-4 | 1.97e-1 | 0.025 | 6.7 | 90 |
| trilinear | 1/16 | 153 | 2.76e-2 | 1.40e-2 | 5.77e-2 | 0.032 | 7.6 | 178 |
| trilinear | 1/32 | 825 | 7.85e-3 | 4.20e-3 | 1.54e-2 | 0.063 | 8.2 | 382 |
| trilinear | 1/64 | 5265 | 2.27e-3 | 1.02e-3 | 3.38e-3 | 0.322 | 8.9 | 811 |
| trilinear | 1/128 | 37281 | 6.54e-4 | 2.77e-4 | ref | 3.668 | 9.3 | 1702 |
| tet | 1/16 | 153 | 1.95e-1 | 9.43e-2 | 3.32e-1 | 0.039 | 8.5 | 327 |
| tet | 1/32 | 825 | 4.55e-2 | 1.87e-2 | 1.01e-1 | 0.067 | 8.6 | 618 |
| tet | 1/64 | 5265 | 1.17e-2 | 9.13e-3 | 2.69e-2 | 0.305 | 8.6 | 1223 |
| tet | 1/128 | 37281 | 3.16e-3 | 2.57e-3 | 6.30e-3 | 3.475 | 9.2 | 2561 |
| tet | 1/256 | 279873 | 8.55e-4 | 6.97e-4 | 8.51e-4 | 48.16 | 9.8 | 5164 |

- **Reading.**
  - **At equal accuracy, trilinear needs one refinement level less: 7.1x fewer nodes.** Measured pairs, where trilinear is better on every metric:
    - static: trilinear 1/64 (5,265 nodes, 4.8 s) against tet 1/128 (37,281 nodes, 65.4 s);
    - dynamic: trilinear 1/64 (0.32 s/step) against tet 1/128 (3.48 s/step);
    - static: trilinear 1/128 against tet 1/256 (60 s against 845 s).
  - **Wall-clock at equal accuracy: about 11–14x in favour of trilinear on the same JAX solver.** The 1-level pairs give 13.6x static, 10.8x dynamic and 14.1x static at the top.
  - At equal node count, per-step cost is about the same (dynamic 0.322 against 0.305 s at 5,265 nodes). The trilinear stencil is denser (27 against about 15 neighbours), but it needs fewer CG iterations (811 against 1,223) and has fewer quadrature points per node than tets have elements.
  - Both converge at about order 1.8–1.9 in tip error, so the gap is a constant factor (about 4x in error at equal h), not a change of rate.
  - The Kuhn tets add a spurious lateral tip displacement (static 0.064, 0.032, 0.010, 0.0027, 0.0007 from 1/16 to 1/256); trilinear has exactly 0.
- **Caveats.**
  1. The bar is grid-aligned: no cut cells, best case for trilinear. The gyroid tests the general case.
  2. Times are the JAX reference on both sides. `newton_mk`'s CUDA megakernel runs tet bar37k at about 13 ms/step, against 3.5 s here for tet 1/128 in JAX. So nothing here is a claim against `newton_mk`. It is a discretisation result: equal solver, about 7x fewer DOFs at equal accuracy.
  3. Tests ran on linbox02's CPU (`nice 10`) between about 18:10 and 18:20, during the dynamic trilinear runs. The timings of those few runs may carry some CPU contention; GPU kernels dominate. To be re-timed before any speed claim.
- **Gyroid SDF, a deviation from the amendment's formula (for the user to see).** I implemented φ = (|g| − c)/(√3 k), not /(2√3 k). Proof that |∇g| ≤ √3 k: by Cauchy–Schwarz, (cos x cos y − sin x sin z)² ≤ (cos²x + sin²x)(cos²y + sin²z). The three cyclic bounds sum to 3k². The bound is attained at the origin, ∇g = k(1, 1, 1).
  - The test checks |∇φ| ≤ 1 on 20,000 samples, that the maximum exceeds 0.99, and that every material sample lies in a kept cell.
  - With the directive's constant, the measured maximum was 0.4999, i.e. a 2x looser distance bound.
  - Wall thickness at period 1: c = 0.1, 0.2, 0.3, 0.5 give t = 0.0209, 0.0417, 0.0626, 0.1043 (`gyroid_wall_thickness`).
  - Tests: 9 passed.
- **Gyroid literature (`literature.md` §4).**
  - The note cited by the amendment is not on disk, so this was a fresh search.
  - Body-fitted FE of gyroid crash reportedly fails to predict densification (*Computation* 2024).
  - A lattice-mechanics competitor to read in full before the P1 gate: arXiv 2603.10741.
  - Node duplication follows the virtual node algorithm (Molino et al. 2004).
  - Novelty unchanged.
- **Next (iteration 155).** The gyroid clamped body:
  - a cube of 2³ gyroid cells, compressed or loaded by gravity, static and dynamic;
  - accuracy against h/t ∈ {0.25, 0.5, 1, 2} with c fixed;
  - tet ground truth from a mesher: check what is installed on linbox02 (e.g. TetGen, fTetWild); name it and time it, since the P6 table needs it;
  - cut-cell conditioning (smallest occupied fraction against CG iterations) and the effect of α;
  - then the per-piece node duplication and the two-parallel-walls coupling test;
  - then the P1 gate stop.

## Iteration 155 — P1: gyroid body, h/t study, cut-cell conditioning, per-piece duplication (2026-12-13)

- **Question.** On a geometry-rich body with cut cells (the amendment's sheet gyroid), does the trilinear SDF discretisation still reach equal accuracy with fewer DOFs and less time than a meshed tet baseline? How does its accuracy depend on h/t? Does per-piece node duplication remove spurious coupling across walls closer than h?
- **Set-up.**
  - Sheet gyroid, period 1, c = 0.3 (wall t = 0.0626), cut to the unit cube: one unit cell.
  - Load case: 5% compression between clamped plates (z = 0 fixed, z = 1 displaced −0.05), static, linear initial guess.
  - Solver settings: tol 1e-8, max Newton 200, CG max 20,000.
  - Quantities of interest: plate reaction (sum of dE/du_z on the top nodes), elastic energy, displacement at 3000 material samples.
  - Code and output:
    - script `p1/gyroid_study.py`, analysis `p1/analyse_gyroid.py`;
    - results copied to `p1/results/` (gyroid*.jsonl, gyroid_consistent_analysis.json, walls_coupling.jsonl, meshes.jsonl);
    - all runs on linbox02 GPU 0 (JAX, CUDA), with the GPU checked idle first.
- **Tet baseline: mesher and meshing cost (needed for P6).**
  - Surface: marching cubes (scikit-image) on the SDF on a grid aligned with the cube faces. Volume mesh: **fTetWild** (wildmeshing-toolkit 2.0, 16 threads, eps_rel 1e-3, target edge δ).
  - Vertices within 2e-3·diag of a cube face are snapped onto it.
  - TetGen was tried first and rejected: minimum dihedral 0.06–0.6° even with cleaning and quality flags.
  - Snapping leaves some zero-volume tets: 5 at δ = 1/64, 201 at δ = 1/96. The loader drops them.

| δ | surface tris | nodes | tets | volume | min dihedral | mesher s |
|---|---|---|---|---|---|---|
| 1/16 | 6,086 | 2,782 | 8,391 | 0.1650 | 3.7° | 2.9 |
| 1/24 | 13,336 | 8,212 | 31,945 | 0.1854 | 3.7° | 8.7 |
| 1/32 | 23,224 | 15,447 | 62,060 | 0.1902 | 1.5° | 18.0 |
| 1/48 | 50,296 | 60,237 | 295,851 | 0.1916 | 10.1° | 77.3 |
| 1/64 | 89,176 | 104,672 | 504,613 | 0.1927 | 14.9° (5 degenerate) | 172.1 |
| 1/96 | 197,176 | 439,458 | 2,320,414 | 0.1930 | 0.2° (201 degenerate) | 983.1 |

  The SDF volume is 0.19347. The meshed volume converges to it from below.
- **Finding 1: the quadrature confound.**
  - In the first trilinear sequence each h had its own cut-cell quadrature: octree depth 2, i.e. sub-cell h/4, giving 1/32, 1/64, 1/128, 1/256.
  - That sequence seemed to plateau: h = 1/64 gave −2736.44 and h = 1/128 gave −2736.09.
  - Re-running every h with a common sub-cell of 1/128 shows this was a coincidence of different quadrature errors. At h = 1/64 the reaction is −2736.4 with 1/256 sub-cells and −2777.9 with 1/128 sub-cells.
  - The two quadratures differ by 1.5% at h = 1/64, about the size of the discretisation error itself.
  - **Only the consistent sequence is used below.** All h use quadrature sub-cells of 1/128. h = 1/128 itself uses depth 0, i.e. its own cells.
- **Reference.**
  - Three-point extrapolation (p found by bisection) on the consistent trilinear sequence:
    - h = 1/32, 1/64, 1/128 → −2702.3, p = 1.16;
    - h = 1/16, 1/32, 1/64 → −2729.3, p = 1.55.
  - Tet extrapolation:
    - δ = 1/24, 1/48, 1/96 (ratio 2) → −2722.6, p = 1.43;
    - the other triples are not monotone: the meshes are not nested, and δ = 1/64 is worse than δ = 1/48.
  - **So the reference reaction is −2702 to −2729: uncertain by about 1%.** The table uses −2702.3, the extrapolation `analyse_gyroid.py` picks automatically.
  - Errors below about 1% cannot be ranked. L2 is measured against the trilinear h = 1/128 run. This favours trilinear: tet samples near the faceted surface are evaluated by extrapolating from the nearest tet (worst barycentric −0.27 to −1.2).
- **Result: the h/t study is the trilinear sequence** (t = 0.0626, so h = 1/8, 1/16, 1/32, 1/64 give h/t = 2, 1, 0.5, 0.25).

| kind | h or δ | h/t | nodes | quad points | reaction err | energy err | L2 err (vs tri 1/128) | solve s | Newton | CG |
|---|---|---|---|---|---|---|---|---|---|---|
| trilinear | 1/8 | 2.00 | 729 | 2.88M | 4.73e-1 | 4.46e-1 | 1.31e-1 | 24.2 | 12 | 389 |
| trilinear | 1/16 | 1.00 | 3,715 | 2.87M | 1.64e-1 | 1.53e-1 | 6.21e-2 | 48.6 | 16 | 1,421 |
| trilinear | 1/32 | 0.50 | 18,055 | 2.84M | 6.26e-2 | 5.79e-2 | 2.20e-2 | 82.0 | 19 | 3,605 |
| trilinear | 1/64 | 0.25 | 98,631 | 2.80M | 2.80e-2 | 2.58e-2 | 5.97e-3 | 139.5 | 19 | 7,942 |
| trilinear | 1/128 | 0.125 | 594,683 | 4.05M | 1.25e-2 | 1.15e-2 | ref | 465.5 | 48 | 18,021 |
| tet | 1/16 | 1.00 | 2,782 | 8,391 | 1.21e-1 | 1.33e-1 | 1.46e-1 | 0.50 | 14 | 2,149 |
| tet | 1/24 | 0.67 | 8,212 | 31,945 | 8.34e-2 | 7.26e-2 | 5.08e-2 | 1.07 | 16 | 3,641 |
| tet | 1/32 | 0.50 | 15,447 | 62,060 | 6.82e-2 | 5.95e-2 | 3.79e-2 | 2.16 | 17 | 4,959 |
| tet | 1/48 | 0.33 | 60,237 | 295,851 | 3.57e-2 | 3.10e-2 | 1.59e-2 | 17.5 | 19 | 10,406 |
| tet | 1/64 | 0.25 | 104,672 | 504,608 | 3.89e-2 | 3.50e-2 | 1.36e-2 | 36.2 | 19 | 12,665 |
| tet | 1/96 | 0.17 | 439,452 | 2.32M | 1.80e-2 | 1.56e-2 | 4.48e-3 | 249.9 | 22 | 20,949 |

  The quad points column for tets is the tet count (one point per tet).
- **Reading.**
  - **h/t.** Trilinear errors are 47%, 16%, 6.3% and 2.8% at h/t = 2, 1, 0.5 and 0.25 (reaction). Walls thinner than a cell (h/t ≥ 1) are badly over-stiff, as expected for trilinear bending across a thin sheet. Useful accuracy (a few %) needs h/t ≤ 0.5, i.e. 2–4 cells across the wall. At h/t ≤ 0.5 the trilinear error falls at about first order (p = 1.2–1.5), not 1.8 as on the bar: cut cells and a curved boundary cost about half an order.
  - **Equal accuracy, nodes: no clear win on the gyroid.**
    - At 3–4% reaction error, trilinear h = 1/64 (98.6k nodes, 2.8%) is level with tet 1/48 (60k, 3.6%) and tet 1/64 (105k, 3.9%).
    - At 1–2%: trilinear 1/128 (595k, 1.25%) against tet 1/96 (439k, 1.8%).
    - Given the 1% uncertainty in the reference, call it a tie in DOFs at equal accuracy. The bar's 7x advantage does not carry over to a thin-walled cut-cell body.
  - **Equal accuracy, time: trilinear is slower in solve time, faster end to end.**
    - Trilinear 1/64 solve 139.5 s. Its cost is dominated by 2.8M quadrature points (about 28 per node; about 150 per node with the 1/128 sub-cells at coarser h).
    - Tet 1/48–1/64 solve 17.5–36.2 s, plus 77–172 s of meshing.
    - Counting meshing, they are roughly level at 3%. At about 1.5%, trilinear 1/128 takes 466 s against tet 1/96's 250 + 983 s.
    - The trilinear quadrature is brute-force octree subdivision. Point count, not DOFs, is the bottleneck, and it is fixable: moment-fitted cut-cell quadrature with nonnegative weights (a few dozen points per cut cell) would cut the cost roughly 10–50x without touching the basis. This is the largest lever measured.
  - **The tet baseline has real pain points, recorded for P6.**
    - Meshing time grows faster than the solve: 983 s at δ = 1/96, 4x the solve.
    - Minimum dihedral angles are erratic (0.2–15°).
    - TetGen fails outright on this surface.
    - Snapping to the clamp faces creates degenerate tets.
    - The meshed geometry is itself an approximation: volume 85–99.8% of the SDF's.
- **Cut-cell conditioning and α** (trilinear h = 1/32, depth 2, i.e. 1/128 quadrature):

| α | reaction | CG | Newton | s |
|---|---|---|---|---|
| 1e-6 | −2858.6 | 3,790 | 19 | 18.6 |
| 1e-4 (default) | −2859.9 | 3,697 | 19 | 18.3 |
| 1e-2 | −2921.3 | 3,217 | 18 | 16.3 |

  - α = 1e-4 against 1e-6 changes the reaction by 0.05% and CG by 2.5%. The block-Jacobi PCG copes with tiny cut fractions at h = 1/32 (2400 cells below 1% occupied, some at 0%). At h = 1/64, 10,592 cells are below 1% and CG is 7,942 against tet 1/64's 12,665.
  - α = 1e-2 adds a 2.1% bias for a 13% CG saving: not worth it.
  - **Conditioning is not a P1 problem.** α = 1e-4 stays the default.
- **Per-piece node duplication** (`build_trilinear(split_pieces=True)`, `grid._split_pieces`). Two parallel slabs with a gap of 0.02 < h. Slab A is sheared and slab B is free; B should not move. Script `p1/walls_coupling.py`.

| h | split | nodes | cells split | shared A–B coefficients | B mean \|u_y\|/shear | B energy |
|---|---|---|---|---|---|---|
| 1/16 | no | 486 | 0 | 162 | 0.478 | 5.39 |
| 1/16 | yes | 648 | 64 | 0 | 8.7e-16 | 3.8e-13 |
| 1/32 | no | 2,890 | 0 | 289 | 0.443 | 3.38 |
| 1/32 | yes | 2,890 | 0 | 0 | 2.7e-16 | 5.4e-14 |

  - Without duplication, the free slab moves with 44–48% of the imposed shear and holds 60–100% of A's energy.
  - With duplication, the coupling is at rounding level.
  - At h = 1/32 no single cell holds both slabs. The coupling ran through nodes shared by face-adjacent cells, one on each slab. The split catches this case too: it unions node copies only across face-connected pieces. The node count is unchanged because the empty cells dropped balance the copies added.
  - On the gyroid at c = 0.3, the split is active only at h = 1/4 (16 cells split). At finer h it mostly drops empty kept cells: at h = 1/32 it drops 1824 cells, nodes 18,055 → 16,351.
  - Tests: split is a no-op without disconnected material; it decouples two slabs; the split gyroid keeps the patch test and the hull identity. 12/12 pass (linbox02 CPU).
  - A hazard found along the way: a piece-labelling lattice coarser than half the wall over-splits. It cut the c = 0.1 gyroid at h = 1/4 into cracks (5,577 nodes). The default lattice is now m = max(8, 4·2^depth) per cell, and the requirement is documented. Under-resolving the lattice only leaves the coupling in place (safe); over-splitting is unsafe. Recorded in `feasibility.md` §5.
- **Literature.** I read arXiv 2603.10741 (Guillet, Hirschler, Jolivet, Antolin, Bouclier; March 2026):
  - quasi-static neo-Hookean lattices in spline-composed IGA, with a reduced-basis plus FETI-DP preconditioner, serial on one CPU core;
  - no TPMS, contact, dynamics or derivatives, and no comparison with body-fitted FE.

  It is not a competitor on any axis of the novelty claim. Recorded in `literature.md` §4.
- **Checks.**
  - Every number in the tables was read from the jsonl files above, and the analysis was re-run on linbox02.
  - All 15 gyroid runs and all 4 coupling runs converged.
  - No GPU out-of-memory except the documented attempt at h = 1/32 with sub-cells of 1/256 (11M points), which was dropped.
  - Timings were taken on linbox02 with no other user's GPU jobs. As in iteration 154, they are the JAX reference on both sides.
- **Next.** **P1 gate: stop and report** (the directive always stops at this gate).

## P1 gate — stopped for the user (2026-12-13, after iteration 155)

Equal-accuracy tables: iteration 154 (bar) and iteration 155 (gyroid, h/t, α, per-piece duplication).

**Deviation.** The tet ground truth is the in-programme JAX tet path (`implicit/tets.py` + `newton.py`, the same solver as the trilinear path). It is not a `newton_mk` solve: the directive's wording asks for `newton_mk`.

**Recommendation.** Continue to P2. Before P6 timing, add these two items:
1. **Moment-fitted cut-cell quadrature** with nonnegative weights. Measured bottleneck: quadrature points, not DOFs.
2. **Hierarchical, topology-aware refinement** near thin walls (h/t ≤ 0.5 locally, coarse in the bulk). Measured need: errors of 16–47% at h/t ≥ 1.

Do not switch to B-splines: they gain smoothness, not thin-wall resolution, and widen the stencil.

**Scope decision raised: shell baseline.**
- Model: a nonlinear shell on the gyroid mid-surface (g = 0), triangulated by marching cubes plus remeshing, with thickness t(x) = 2c/|∇g|, in JAX on the shared Newton–PCG.
- Estimated effort: 3–5 loop iterations. Compute: GPU minutes on linbox02.
- Risks:
  - t/R ≈ 0.4 at c = 0.3 (mid-surface curvature radius about ℓ/2π), so shell kinematics are themselves inaccurate there;
  - contact needs a thickness-offset model distinct from the SDF path.

## Iteration 156 — P1 tet reference re-run with `newton_mk` (2026-12-13)

- **User decision at the P1 gate:** "Skip the shell baseline, continue to P2. Use newton_mk." Recorded as an amendment in `directive.md`.
- **Question.** Does the `newton_mk` megakernel reproduce the JAX tet reference on the gyroid? What does using it for the tet side do to the P1 cost comparison?
- **Change.**
  - Built the `newton_mk` CUDA libraries on linbox01:
    - command: `python -m diff_vbd.solver.newton_mk.build --nvcc /usr/local/cuda-13.0/bin/nvcc --arch sm_89 --out ~/nedo-runs/suite/implicit/newton_mk_build`;
    - result: sources aea657a1ce4d2155, nvcc 13.0.88, jaxlib 0.12.1;
    - the sources were byte-identical to the working tree (md5 checked);
    - copied to linbox02, where `library.check()` passes.
  - New script `p1/gyroid_newton_mk.py`:
    - the same meshes, with the same degenerate tets dropped (no tets needed flipping);
    - same material, default law, same linear initial guess;
    - plates as two Dirichlet position groups, contact disabled;
    - static equilibrium as one backward-Euler step with dt = 100 and zero gravity;
    - tight stop (stop_ratio 1e-10), double-precision PCG;
    - the step runs twice on one carry, and the second run is timed;
    - reaction and energy evaluated with the JAX tet model on the `newton_mk` positions.
  - All runs on linbox02 GPU, which was idle (40 MiB, load 0.7).
- **A mistake on the way.**
  - `coarse_cells = 16` (the bars' setting) on a cube gives a 17³-node dense coarse inverse. The result: 1.5 s per rebuild and about 6 ms per CG iteration.
  - Sweep at δ = 1/32 (`mk_sweep.jsonl`):

    | coarse_cells | CG | s |
    |---|---|---|
    | 0 (auto) | 838 | 0.063 |
    | 1 | 3534 | 0.190 |
    | 2 | 1772 | 0.107 |
    | 4 | 834 | 0.064 |
    | 8 | 879 | 0.219 |

  - The automatic setting is level with the best, so it is used.
- **Result** (`p1/results/gyroid_newton_mk.jsonl`):

| δ | nodes | reaction (newton_mk) | reaction (JAX tet, it. 155) | passes | CG | newton_mk s | JAX tet s | meshing s |
|---|---|---|---|---|---|---|---|---|
| 1/16 | 2,782 | −2374.92179 | −2374.92177 | 11 | 675 | 0.023 | 0.50 | 2.9 |
| 1/24 | 8,212 | −2927.61690 | −2927.61687 | 11 | 651 | 0.036 | 1.07 | 8.7 |
| 1/32 | 15,447 | −2886.66821 | −2886.66817 | 11 | 836 | 0.063 | 2.16 | 18.0 |
| 1/48 | 60,237 | −2798.79621 | −2798.79618 | 11 | 1,611 | 0.405 | 17.5 | 77.3 |
| 1/64 | 104,672 | −2807.29141 | −2807.29139 | 19 | 1,677 | 0.691 | 36.2 | 172.1 |
| 1/96 | 439,452 | −2750.93824 | −2750.93820 | 13 | 3,584 | 5.79 | 249.9 | 983.1 |

  - Elastic energies agree to all printed digits.
  - The free-gradient RMS at the end is 3.9e-8 to 2.8e-10.
- **Checks.** Per-mesh agreement with the JAX tet path: the reactions differ by 0.7e-8 to 1.5e-8 relative. This is consistent with the two solvers' stop tolerances. **So the tet reference and the tet accuracy columns of iteration 155 stand unchanged.** Only the tet timing changes.
- **Reading (this revises the P1 speed reading).**
  - **Against `newton_mk`, the JAX trilinear path is far slower in solve time.** At about 3% reaction error, trilinear h = 1/64 takes 139.5 s (JAX), against 0.40–0.69 s for tet δ = 1/48–1/64 (`newton_mk`). That is about 200–350x.
  - This is solver against solver (JAX reference against a CUDA megakernel). It is not a discretisation result: in JAX against JAX, iteration 155 found the DOF counts level. It confirms P6's premise: the trilinear path needs its own kernels (and fewer quadrature points) before any speed claim.
  - **End to end on one static solve, meshing now dominates the tet pipeline:**
    - at about 3% error: 77–172 s of fTetWild against under 1 s of solve;
    - at about 1.8%: 983 s against 5.8 s.
  - The SDF path has no meshing step. Its advantage is real only where a mesh would be rebuilt often: shape changes, i.e. P5 design optimisation over gyroid parameters, where every design iteration re-meshes.
  - Within a long dynamic run on fixed geometry, meshing amortises. There `newton_mk` sets the bar the trilinear CUDA path must meet (P6).
- **Next (iteration 157, P2).** Contact with analytic colliders:
  - surface quadrature samples on the zero level set in material space;
  - a cubic barrier against plane and bowl SDFs, friction as in `newton_mk`, and a per-sample feasible-step rule;
  - a dense-sampling penetration audit;
  - first scene drop1k geometry (a cube onto a plane), against `newton_mk` on the table scene at equal accuracy.

## Iteration 157 — P2: surface-sample contact with analytic colliders; the drop scene against `newton_mk` (2026-12-13)

- **Question.** Can the SDF body carry `newton_mk`'s contact model on surface quadrature samples (cubic penalty, lagged friction, feasible steps) with zero penetrations in a dense audit? At equal accuracy on the drop1k geometry, how do the trilinear SDF path and `newton_mk` compare?
- **Change** (opt-in, `src/diff_vbd/solver/implicit/`).
  - **`surface.py`: surface quadrature in material space.**
    - Marching tetrahedra on a lattice offset by half a step from the grid (a grid-aligned plane is recovered exactly).
    - Narrow band: blocks of 16³ lattice cubes, skipped by φ's Lipschitz bound.
    - One sample per lattice cube, at the area-weighted centroid of its triangles, weighted by their area.
    - `attach_points` attaches a point to its cell and, with per-piece duplication, to the piece of the nearest material quadrature point in that cell. Shared by samples and probes.
    - No new dependency: scikit-image is not in the project environment.
  - **`contact.py`: `newton_mk`'s model as a surface integral.**
    - Cubic penalty: E_c = κ_A Σ_s w_s Σ_c max(d̂ − d_c(x_s), 0)³, with the package's plane and sphere signed distances.
    - Lagged smooth Coulomb friction: the package's `f0` and tangent basis, with normal force 3κ_A w_s (d̂ − d_prev)².
    - Per-sample 3x3 Hessians, clamped to PSD.
    - Per-sample feasible step: 0.99 of the exact time of impact along the update.
    - `audit`: signed distances at a much denser sample set.
  - **`newton.py`: contact joins** the energy, the gradient, the matrix-free product and the block diagonal, and every line search starts at the feasible step. Two solver fixes the drops exposed:
    1. **Rounding-floor stop.** Once the ratio is below 1e-6 and has not halved in 6 iterations, stop and flag `stalled`, as `newton_mk`'s stall rule does.
    2. **Stop test floor.** The ratio is taken against max(starting free gradient, weight-vector norm). A body that starts a step at rest has a rounding-level starting gradient: at step 58 of the res-4 drop, the slope was −2.4e-14 against an energy of −53.5, and Newton ran out its 500 iterations. Unchanged without gravity: the P1 compression has a zero weight vector.
  - **Tests.** 4 new, 16/16 pass (linbox02 CPU):
    - box and sphere sample areas, partition of unity, linear precision;
    - contact gradient against finite differences with friction;
    - contact Hessian product and block diagonal against autodiff;
    - the feasible-step bound;
    - a 12-step drop with zero audit penetrations.
- **Scene** (`p2/drop_study.py`, analysis `p2/analyse_drop.py`, results `p2/results/drop.jsonl`).
  - Body and loading:
    - the drop1k geometry: a cube of side 0.5, starting 0.05 above the plane z = 0, at rest;
    - 60 steps at dt = 1/60, E = 1e6, ν = 0.3, density 1e3, friction 0.5.
  - **Contact constants fixed in physical units across resolutions**, so every run discretises the same continuous problem:
    - d̂ = 0.15 s0 = 8.33e-3, with s0 = 0.5/9;
    - ε_v = 0.01 s0/dt;
    - κ_A = κ_1k / s0² = 2.916e8, where κ_1k is drop1k's table stiffness.
  - `newton_mk` (per-vertex κ) gets κ = κ_A s². That is the area of an interior surface vertex; edge and corner vertices are over-weighted, an O(s) error of vertex-lumped contact.
  - Discretisations:
    - trilinear: h = 0.5/res, samples at h/4, audit at h/16 after every step;
    - `newton_mk`: unjittered Kuhn tets on the same nodes, coarse_cells 4 (the table's), double-precision PCG;
    - both with stop ratio 1e-8.
  - All runs on linbox02 GPU, idle at launch. Both kinds ran there one after the other.
- **Reference.**
  - Final centre-of-mass height, three-point extrapolation per kind (ratios of successive differences 1.98 and 1.86, so both first order):
    - trilinear → 0.2551687;
    - `newton_mk` → 0.2551486.
  - **Reference 0.25516 ± 1.0e-5** (midpoint ± half the difference).
  - Trajectory error is the maximum over the 60 steps of |COM − reference COM|, against each kind's finest run. Both tables are printed by `analyse_drop.py`; the one against `newton_mk` 64 is shown here.

| kind | res | nodes | final COM | final COM err (vs 0.25516) | COM traj err (vs mk 64) | probe err (vs mk 64) | min gap | pen | Newton | CG | ms/step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| newton_mk | 4 | 125 | 0.2555485 | 3.9e-4 | 7.39e-4 | 1.01 | 4.11e-3 | 0 | 520 | 3,193 | 3.76 |
| newton_mk | 8 | 729 | 0.2553650 | 2.1e-4 | 3.56e-4 | 0.490 | 3.96e-3 | 0 | 441 | 5,155 | 4.87 |
| newton_mk | 16 | 4,913 | 0.2552653 | 1.07e-4 | 1.59e-4 | 0.218 | 3.90e-3 | 0 | 467 | 8,252 | 9.13 |
| newton_mk | 32 | 35,937 | 0.2552114 | 5.3e-5 | 5.56e-5 | 0.076 | 3.87e-3 | 0 | 496 | 14,620 | 32.0 |
| newton_mk | 64 | 274,625 | 0.2551824 | 2.4e-5 | ref | ref | 3.85e-3 | 0 | 498 | 22,838 | 430.0 |
| trilinear | 4 | 125 | 0.2549998 | 1.6e-4 | 3.49e-4 | 0.475 | 2.86e-3 | 0 | 204 | 2,501 | 14.7 |
| trilinear | 8 | 729 | 0.2550763 | 8.2e-5 | 1.74e-4 | 0.285 | 3.24e-3 | 0 | 245 | 6,903 | 57.7 |
| trilinear | 16 | 4,913 | 0.2551221 | 3.7e-5 | 8.32e-5 | 0.159 | 3.67e-3 | 0 | 252 | 14,128 | 321.9 |
| trilinear | 32 | 35,937 | 0.2551452 | 1.4e-5 | 5.85e-5 | 0.098 | 3.84e-3 | 0 | 259 | 27,208 | 2,278.5 |

  - Columns:
    - "probe err" is the RMS final-displacement error at 2000 interior probes, over the RMS of the reference's deformation (3.9e-4 m, mean removed);
    - "min gap" is the smallest gap over the run: the trilinear dense audit, or `newton_mk`'s surface vertices;
    - "pen" counts penetrations over the run.
  - Trilinear sample area: 1.4575, 1.4789, 1.4895, 1.4948, against 1.5 exact. The O(h) chamfer at the cube's edges.
- **Reading.**
  - **Zero penetrations everywhere.**
    - Trilinear: in the dense audit of 25k–1.6M samples after each of 60 steps.
    - `newton_mk`: at the vertices.
    - The resting gap converges to the same value from both sides: about 3.85e-3, i.e. 0.46 d̂.
  - **At equal accuracy, trilinear needs about 1–1.5 refinement levels less, i.e. 7–20x fewer nodes.** Final COM error:
    - trilinear 8 (729 nodes, 8.2e-5) lies between `newton_mk` 16 (4,913, 1.07e-4) and 32 (35,937, 5.3e-5);
    - trilinear 16 (4,913, 3.7e-5) lies between `newton_mk` 32 and 64 (274,625, 2.4e-5).

    Trajectory and probe errors rank the same way. Both converge at first order here. The likely O(h) sources are the contact surface's discretisation (trilinear edge chamfer; `newton_mk` edge-vertex over-weighting) and the lumped-against-consistent mass difference. They were not separated.
  - **Wall-clock: JAX trilinear against the CUDA megakernel.**
    - At about 8e-5 error: trilinear 8 takes 57.7 ms/step against `newton_mk` 16–32 at 9.1–32 ms/step.
    - At about 3.5e-5: trilinear 16 takes 322 ms/step against `newton_mk` 32–64 at 32–430 ms/step.
    - The CUDA solver wins by about 2–6x despite 7–20x more nodes. This is the P1 picture again: the discretisation is better, but the solver gap (JAX against megakernel) is larger. That is P6's job.
  - The probe errors of the two finest runs differ by 9.8%. Deformation at t = 1 s is a small elastic oscillation (RMS 0.39 mm), so it ranks resolutions only coarsely.
  - The feasible-step rule cut only one Newton iteration per run (the landing step).
- **Checks.**
  - All numbers above are from `p2/results/drop.jsonl`.
  - Trilinear: every step converged (worst final ratio 9.8e-9, no stalled steps after the floor fix).
  - The first two trilinear attempts failed at res 4 and are discarded (the stop-test fixes above). The `newton_mk` rows come from the first launch, with the same code and settings.
- **Next.** The bowl and the gyroid drop:
  - Both solvers' runs for the gyroid drop are under way, and `newton_mk`'s bowl runs are done.
  - The trilinear bowl failed at res 4, step 4 (ratio 0.67). The Lipschitz step bound for spheres, (d − s)/|Δx|, also counts tangential motion, so samples sliding along the wall locked.
  - Replaced by the exact time of impact along the line (a quadratic), with a test. To be re-run when the gyroid job has finished.

## Iteration 158 — P2: exact sphere steps, active constraints, guard points; the bowl against `newton_mk`; the gyroid drop under way (2026-12-13)

- **Question.** Does the surface-sample contact of iteration 157 carry over to a curved, concave collider (the bowl) and to a geometry-rich body (the gyroid drop), still with zero penetrations in the dense audit? At equal accuracy on the bowl, how do trilinear and `newton_mk` compare?
- **Change** (opt-in, `src/diff_vbd/solver/implicit/`; VBD and `newton_mk` untouched).
  1. **Exact time of impact against spheres** (`contact.py`, `max_step`). The Lipschitz bound (d − s)/|Δx| of iteration 157 counts tangential motion, so samples sliding along the bowl wall locked (res 4, step 4, ratio 0.67). Replaced by the exact root of the quadratic |x + αΔx − c|² = r² along the update, for containers and for balls. A container sample on the boundary returns 0 only if it is moving outwards (c ≥ 0 and b ≥ 0); the first version returned 0 for any sample on the boundary, which blocked inward moves.
  2. **Active constraints at the separation** (`newton.py`).
     - The gyroid and bowl impacts saturate the cubic penalty. The minimiser then sits on the feasible-step boundary (gap = separation = 1e-4 d̂), and the projected Newton line search stalls against it. `newton_mk` does the same: its minimum gap in every bowl and gyroid run at res ≥ 8 equals its separation exactly (6.43e-7 and 4.69e-7).
     - Treated as an active set:
       - candidates are the constraint points with gap < 2 × separation;
       - multipliers λ ≥ 0 from `scipy.optimize.lsq_linear` on the sparse A, whose columns are a_s = J_sᵀ n_s;
       - a point is active if λ_s |a_s| > 1e-8 |g|. The first version compared λ with its own maximum, which dropped real constraints;
       - the Newton direction comes from projected PCG on the null space of the active a_s, with A's Gram pseudo-inverse padded to a power of two;
       - primal rule: a candidate the direction pushes inwards (tolerance 1e-9) is added and the direction recomputed, at most 8 rounds. Without it, near candidates with λ = 0 blocked the step;
       - the stop test uses the KKT residual |g − Aλ| in place of |g|.
  3. **Guard points** (`surface.py`, `guard_points`).
     - The first bowl audit found penetrations, all at the cube's corners: 8,841 audit entries at res 4 (min −3.7e-3), min −1.7e-3 at res 8. The cause is the O(δ) chamfer of marching tetrahedra at a corner: no sample sits on the corner, and the feasible step only guards samples.
     - Guards are the corners of every possibly-material sub-box of side h/4, attached to their (cell, piece). The trilinear map restricted to a sub-box is trilinear, so the deformed sub-box lies in the convex hull of its 8 deformed corners. The corners move linearly along the update. If every corner stays in a convex allowed region (half-space, ball interior), so does the whole sub-box for every α up to the step. The feasible step then certifies the material, not just the samples.
     - Written up in `feasibility.md` §6, with the injectivity assumption of the boundary-only variant used here.
     - Guards enter the feasible step and the active set only. The energy still uses the area-weighted samples.
  4. **Tests.** 3 new, 19/19 pass (linbox02 CPU):
     - container step exact, with no locking under sliding;
     - an impact beyond the penalty converges with active constraints;
     - guard points cover the material and certify a corner in a bowl.
- **Scenes** (`p2/contact_study.py`). Same conventions as iteration 157: E = 1e6, ν = 0.3, density 1e3, dt = 1/60, gravity, friction 0.5, 60 steps from rest. Contact constants fixed per scene in physical units: d̂ = 0.15 s0, ε_v = 0.01 s0/dt, κ_A = 100 ρ s0 / (6 dt² d̂) = 4.0e8. `newton_mk` gets κ = κ_A × (mean surface area per surface vertex).
  - **Bowl:** the table's bowl. A cube of side 0.3, bottom at z = 0.05, inside a sphere of radius 0.9 centred at (0, 0, 0.9); s0 = 0.3/7, d̂ = 6.43e-3.
    - Trilinear: h = 0.3/res, samples at h/4, guards at h/4, audit at h/16 after every step.
    - `newton_mk`: unjittered Kuhn tets on the same nodes, coarse_cells 1 (the table's), audited at its surface vertices. That is exact for vertices only: a triangle's interior can cross a concave sphere.
  - **Gyroid drop:** the P1 sheet gyroid (c = 0.3, unit cube), 0.05 above the plane z = 0; s0 = 1/32. Trilinear h = 1/res with quadrature sub-cells of 1/64 and per-piece duplication. `newton_mk` on the P1 fTetWild meshes, lifted, automatic coarse grid.
  - All runs on linbox02 GPU, idle at launch, one after another.
- **Bowl result** (`p2/results/bowl.jsonl` = `bowl_mk.jsonl` + `bowl_tri.jsonl`; analysis `p2/results/bowl_analysis.json`).
  - **Reference.** Final centre-of-mass height, three-point extrapolation per kind:
    - trilinear 8/16/32 → 0.1689845. The ratio of successive differences is 1.41, so convergence is irregular;
    - `newton_mk` 16/32/64 → 0.1690637 (ratio 2.81).
    - **Reference 0.169024 ± 4.0e-5** (midpoint ± half the difference).

| kind | res | nodes | final COM | final COM err (vs 0.169024) | COM traj err (vs tri 32) | COM traj err (vs mk 64) | min gap | pen | Newton | CG | ms/step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| newton_mk | 4 | 125 | 0.1758930 | 6.87e-3 | 7.60e-3 | 7.41e-3 | 1.19e-3 | 0 | 602 | 10,078 | 5.6 |
| newton_mk | 8 | 729 | 0.1718901 | 2.87e-3 | 3.35e-3 | 3.15e-3 | 6.44e-7 | 0 | 322 | 8,296 | 4.0 |
| newton_mk | 16 | 4,913 | 0.1702269 | 1.20e-3 | 1.48e-3 | 1.28e-3 | 6.43e-7 | 0 | 395 | 16,690 | 9.7 |
| newton_mk | 32 | 35,937 | 0.1694779 | 4.5e-4 | 5.75e-4 | 3.75e-4 | 6.43e-7 | 0 | 450 | 31,692 | 45.2 |
| newton_mk | 64 | 274,625 | 0.1692112 | 1.87e-4 | 1.99e-4 | ref | 6.43e-7 | 0 | 496 | 60,854 | 908.9 |
| trilinear | 4 | 125 | 0.1703391 | 1.32e-3 | 2.08e-3 | 1.90e-3 | 4.15e-4 | 0 | 290 | 7,428 | 52.3 |
| trilinear | 8 | 729 | 0.1691073 | 8.3e-5 | 1.74e-4 | 1.61e-4 | 1.08e-4 | 0 | 304 | 14,024 | 140.1 |
| trilinear | 16 | 4,913 | 0.1690714 | 4.7e-5 | 5.5e-5 | 2.49e-4 | 1.50e-5 | 0 | 441 | 41,744 | 837.1 |
| trilinear | 32 | 35,937 | 0.1690460 | 2.2e-5 | ref | 1.99e-4 | 4.87e-7 | 0 | 478 | 79,922 | 5,074.6 |

  - Columns as in iteration 157. "ms/step" is the median step time; "pen" counts penetrations over the run (trilinear: dense audit of 24.6k–1.57M points after every step; `newton_mk`: surface vertices).
  - Trilinear sample area 0.5247, 0.5324, 0.5362, 0.5381, against 0.54 exact (the corner chamfer).
  - Trilinear constraint points (samples + guards): 4,254, 17,694, 72,222, 291,870. Guard build: 4.4, 4.0, 20.4, 318.2 s.
  - Trilinear Newton health. Stalled steps (rounding-floor rule) 7, 7, 20, 13. Line-search truncations by the feasible step 11, 11, 22, 42. Worst final ratio 4.9e-8, 2.2e-7, 2.1e-7, 2.8e-7. So every step ended within 3e-7 of the KKT stop, but not below 1e-8.
- **Reading.**
  - **Zero penetrations in every run.** Trilinear: dense audit after every step, with guards. Without guards the res-4 and res-8 runs penetrated (above). Trilinear's audited minimum gap falls with refinement (4.15e-4 at res 4 to 4.87e-7 at res 32). At res 32 it is below the solver's separation (6.43e-7), because audit points lie between constraint points, but it stays positive. `newton_mk` sits on its separation from res 8 on.
  - **At equal accuracy, trilinear needs about 3 refinement levels less.** Final COM error:
    - trilinear 8 (729 nodes, 8.3e-5 ± 4e-5) is at least as accurate as `newton_mk` 64 (274,625 nodes, 1.87e-4 ± 4e-5). That is 377x fewer nodes;
    - trilinear 16 and 32 are within about the reference's uncertainty.

    Against the `newton_mk` 64 trajectory, all trilinear runs from res 8 on differ by 1.6–2.5e-4. That is the size of `newton_mk` 64's own error against the reference, so the finest `newton_mk` run, not trilinear, sets that floor. The two discretisations of the bowl's curved contact converge at very different rates: `newton_mk`'s errors halve to third with each level (vertex-lumped contact on a curved wall), while trilinear's are already small at res 8.
  - **Wall-clock at equal accuracy:** trilinear 8 at 140 ms/step against `newton_mk` 64 at 909 ms/step, so trilinear is **6.5x faster** here. This is the first scene where the JAX trilinear path beats the CUDA megakernel in wall-clock: the accuracy gap (377x nodes) outweighs the solver gap. At res 16 and above the JAX path is slow (0.84 and 5.07 s/step).
  - **Probe errors** (in `bowl_analysis.json`) do not rank the resolutions here. The bowl deformation at t = 1 s is small, and the two finest runs differ by 66% of its RMS (trilinear 32 against `newton_mk` 64). I report only COM-based accuracy for the bowl.
- **Gyroid drop** (`p2/results/gyroid_drop_mk.jsonl`; trilinear running).
  - `newton_mk`, P1 fTetWild meshes:

| res | nodes | tets | final COM | min gap | pen | Newton | CG | ms/step |
|---|---|---|---|---|---|---|---|---|
| 16 | 2,782 | 8,391 | 0.4854108 | 4.70e-7 | 0 | 357 | 16,948 | 9.7 |
| 24 | 8,212 | 31,945 | 0.4827836 | 4.69e-7 | 0 | 425 | 25,171 | 18.1 |
| 32 | 15,447 | 62,060 | 0.4841098 | 4.69e-7 | 0 | 400 | 29,272 | 30.7 |
| 48 | 60,237 | 295,851 | 0.4831388 | 4.69e-7 | 0 | 436 | 30,767 | 113.2 |
| 64 | 104,672 | 504,608 | 0.4833430 | 4.69e-7 | 0 | 440 | 40,809 | 213.4 |

  - The final COM does not converge monotonically: it oscillates by about 1e-3 at res 16–32 and by 2e-4 at 48/64. The fTetWild meshes are not nested and approximate the surface to their own tolerance, so no extrapolated reference exists yet. Res 64 dropped 5 degenerate tets.
  - Probes: `worst_barycentric` is negative at res 16, 24, 32 and 64 (−0.83, −0.36, −0.06, −0.026). Some interior probes lie outside the tet mesh and are evaluated by extrapolation in the nearest tet. Probe errors on the gyroid will be quoted only at res ≥ 48.
  - **Trilinear h = 1/16:**
    - The first launch (res 16 then 32, no progress output) ran over 71 minutes without finishing res 16 and was stopped.
    - Relaunched at res 16 alone with per-step output (`p2/run_gy.sh`, log `gy16.log`). Free-fall steps take 4.1–5.1 s at 9–11 Newton iterations. The landing step (step 5) took 48.5 s, 78 Newton iterations, 3,715 CG and 85 active constraints; it converged to 9.2e-10, with an audit gap of 8.4e-5.
    - The cost is the 1/64 quadrature sub-cells (P1's per-piece setting), together with the active-set loop.
- **Caveats.**
  - **Timing of the active-set path.** The projected PCG is jitted on shapes padded to powers of two, so the first step that reaches a new size recompiles inside the timed step. The multipliers (`lsq_linear`) and the Gram pseudo-inverse (dense, size ≤ padded count) run on the host each Newton iteration. Medians suppress the compiles but not the host work. The trilinear step times are therefore upper bounds for the method, and the comparison above is conservative for trilinear.
  - Totals are not comparable: trilinear's `total_seconds` includes step 0 (with compilation), while `newton_mk`'s excludes step 0. Only medians are compared.
  - The guard build is a Python loop over missing (cell, sub-box, piece) triples: 318 s at res 32 against 390 s of stepping. To be vectorised before the gyroid at h = 1/32 and before the guarded drop rerun.
  - `newton_mk`'s bowl audit covers vertices only. Trilinear's covers the dense surface. The two "pen" columns are not the same test.
- **Checks.**
  - Bowl numbers from `p2/results/bowl.jsonl` and `bowl_analysis.json`. Final COMs and extrapolations recomputed from the `com` arrays.
  - Gyroid `newton_mk` numbers from `p2/results/gyroid_drop_mk.jsonl` (copied from linbox02 today). `p2/results/gyroid_drop.jsonl` is an older partial copy, superseded.
  - Gyroid trilinear step lines from `~/nedo-runs/suite/implicit/p2/gy16.log` on linbox02, steps 0–5.
  - The first bowl attempts (Lipschitz sphere step; λ threshold; no guards) are discarded. The rows above come from one launch per kind with the final code.
- **Next.**
  1. Finish the gyroid trilinear h = 1/16 run (in progress) and compare it with the `newton_mk` rows.
  2. Vectorise `guard_points`.
  3. Rerun drop1k with guards (`drop_study.py --kind trilinear --res 4 8 16 32 --out drop_guards.jsonl`) to confirm that iteration 157's numbers are unchanged with the guards and the active set. Iteration 157 had no corner penetrations on the plane, but its audit is the same test.
  4. Decide on gyroid h = 1/32 from the h = 1/16 cost.
  5. Then drop8k/drop64k geometry, and the P2 summary before P3.

## Iteration 159 — P2: a cycling active set, fixed; faster guard build; bowl and drop reproduced; the gyroid drop at h = 1/8 and 1/16 (2026-12-14)

- **Question.** Why did the trilinear gyroid drop at h = 1/16 not finish after 71 minutes (iteration 158)? Once fixed, how does the trilinear gyroid drop compare with `newton_mk`'s, and do iteration 157's and 158's numbers survive the fix and the guard points?
- **Diagnosis.**
  - Added an opt-in per-Newton-iteration trace to `newton.py`, enabled by setting `DIFF_VBD_IMPLICIT_TRACE`. It prints the ratio, step, CG count, active and candidate counts, and the time spent on the direction and on the rest.
  - The traced re-run (`p2/gy16_cycling.log` on linbox02) showed the following in step 6:
    - Newton reduced the ratio to 5.42e-3 by iteration 41, then repeated it unchanged for 15 iterations. The step was 1.0 and 288 constraints were active.
    - From iteration 57 the projected PCG hit its cap: 10,011 or 40,011 iterations, 49–194 s per Newton iteration.
  - **Cause.** The direction was solved on the null space of a working set. That set was the first-order active set (bounded least squares on g), grown by candidates the direction pushed inward. Nothing ever released a held constraint whose multiplier in the Newton subproblem is negative. The iteration reached a working set whose projected direction is about 0, while the KKT residual of min G stayed at 5.4e-3, and it could not leave it.
- **Change** (opt-in, `src/diff_vbd/solver/implicit/`).
  1. **`_direction`: a primal active-set rule for the Newton subproblem** min ½ dᵀHd + gᵀd s.t. a_sᵀd ≥ 0 for held s. After each projected solve:
     - **adds first:** every candidate the direction pushes inward joins the working set, always;
     - **then releases:** a held constraint with QP multiplier μ = (AᵀA)⁺Aᵀ(Hd + g) below −1e-8 |g| / |a_s| is released, at most `ACTIVE_ROUNDS` = 8 rounds, never back to a working set already tried.

     The first version applied releases before adds and stopped on any repeated set. It failed differently, at step 5 (`p2/gy16_zero_step.log`): it returned a direction that pushed an unheld candidate inward, so the feasible step collapsed to 0 for 490 iterations (ratio 0.82). With adds always first, the returned direction pushes no candidate inward.
  2. **`guard_points`: the missing-piece lookup grouped by cell.** The old loop re-indexed the full material-point array for every missing sub-box. Checked against the old code (`check_guards.py`, linbox02 CPU): **identical** points, nodes and basis.

| case | guards | old | new |
|---|---|---|---|
| bowl res 8 | 11,548 | 0.77 s | 0.26 s |
| bowl res 16 | 47,644 | 13.67 s | 0.74 s |
| gyroid res 16 | 92,304 | 43.02 s | 1.91 s |

  3. Tests: 19/19 pass on linbox02 CPU after each change.
- **Bowl, rerun with the new rule** (`p2/results/bowl_tri_v2.jsonl`; `run_p2d.sh`, linbox02 GPU, idle at launch).
  - Final COM equals iteration 158's to within 1.2e-9 at every resolution. Penetrations 0. Minimum audited gap unchanged: 4.149e-4, 1.082e-4, 1.497e-5, 4.876e-7.
  - Iteration 158's bowl table and its conclusions stand.
  - Newton 301, 324, 421, 464 (was 290, 304, 441, 478). Stalled steps 8, 10, 14, 10. Worst final ratio ≤ 3.1e-7.
  - Median ms/step: 59.9, 147.9, 678.6, 5,103.9 (was 52.3, 140.1, 837.1, 5,074.6).
  - Total build including the guards: 4.4, 3.3, 7.0, 23.3 s (was 4.4, 4.0, 20.4, 318.2 s).
- **Drop1k, rerun with guards and the new rule** (`p2/results/drop_guards.jsonl`).
  - The trajectory equals iteration 157's to within 3e-13 at every resolution. Newton and CG counts are identical (CG 27,207 against 27,208 at res 32). Penetrations 0. Iteration 157's table stands.
  - Median ms/step 16.0, 88.2, 336.2, 2,293.3, against 14.7, 57.7, 321.9, 2,278.5 without guards. The guards (2,716 to 193,564) enter only the feasible-step and candidate scans. The +53% at res 8 is not explained by their count, since res 16 and 32 changed by under 5%. Not investigated: these are median times of the JAX path, which is not P2's timing target.
- **Gyroid drop, trilinear** (`p2/results/gyroid_drop_tri.jsonl`; trace of the h = 1/16 run in `p2/results/gyroid_tri16_trace.log`). Scene as in iteration 158; quadrature sub-cells 1/64, per-piece duplication.

| h | nodes | samples | guards | audit pts | area | final COM | min gap | pen | Newton | CG | stalled | worst ratio | s/step (median) | build s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1/8 | 811 | 10,606 | 29,728 | 171,022 | 6.8013 | 0.4895081 | 4.76e-7 | 0 | 712 | 95,849 | 0 | 9.9e-9 | 14.80 | 15.9 |
| 1/16 | 3,211 | 42,574 | 92,304 | 685,870 | 6.8946 | 0.4851526 | 4.78e-7 | 0 | 954 | 248,505 | 2 | 2.2e-8 | 26.99 | 20.5 |

  - **Zero penetrations** in the dense audit after every step. The minimum gap sits just above the separation (4.69e-7), with up to about 400 active constraints after landing.
  - **Against `newton_mk`** (rows in iteration 158). Maximum COM-trajectory difference from `newton_mk` 64:
    - trilinear 1/8: 1.56e-2;
    - trilinear 1/16: 7.3e-3;
    - `newton_mk` 16, 24, 32, 48: 1.04e-2, 5.6e-3, 5.6e-3, 5.0e-4.
  - The bounce minimum of the COM:

| run | min COM | at step |
|---|---|---|
| trilinear 1/8 | 0.47470 | 9 |
| trilinear 1/16 | 0.46892 | 10 |
| `newton_mk` 48 | 0.46337 | 10 |
| `newton_mk` 64 | 0.46364 | 10 |

  - **Reading.**
    - Trilinear converges towards the tet answer from the stiff side (higher COM, shallower bounce), at about first order: the trajectory difference halves from h = 1/8 to 1/16.
    - First-order extrapolation of the bounce minimum gives 0.4631, against 0.4634–0.4636 for `newton_mk` 48/64. It is consistent, but rests on two points.
    - At h = 1/16 the trilinear error (7.3e-3, 3,211 nodes) is comparable with `newton_mk` 16–32 (2,782–15,447 nodes). **On the gyroid at these resolutions there is no node advantage**, unlike the bowl and the drop.
    - This is P1's h/t effect. The sheet's wall is about one cell thick at h = 1/16 (h/t ≈ 1), and trilinear cut cells stiffen thin walls. The planned remedy is the hierarchical, topology-aware basis recommended at the P1 gate.
    - Cost: the 1/64 quadrature sub-cells dominate (the h = 1/8 run spends about 12 s per settled step, close to h = 1/16's).
  - The final COM is not a usable metric here: trilinear 1/8 and 1/16 differ by 4.4e-3 and `newton_mk` oscillates by ±1e-3 across meshes. Trajectory and bounce errors are used instead.
- **Checks.**
  - All numbers above recomputed from the files named, copied today from linbox02 (`p2d.log` also copied; it contains no Traceback).
  - The trilinear h = 1/16 run converged in all 60 steps. Two steps stalled at the rounding floor; the worst final ratio was 2.2e-8.
  - The old guard function used for the comparison is the iteration-158 code, rebuilt in `p2/check_guards.py` (run on linbox02).
- **Next.**
  1. The trilinear gyroid at h = 1/32 (launched on linbox02 at the end of this iteration, GPU idle at launch) gives the third point for the gyroid convergence and the equal-accuracy comparison.
  2. Then drop8k/drop64k geometry, the remaining P2 scenes. They are cube drops like drop1k at larger sizes, so they test cost, not new contact behaviour.
  3. Then the P2 summary and P3.

## Iteration 160 — P2: the trilinear gyroid drop at h = 1/32; no extrapolated reference yet (2026-12-14)

- **Question.** With a third trilinear resolution, does the gyroid drop converge to the `newton_mk` answer? Can a reference with an uncertainty be stated, and where does trilinear stand at equal accuracy?
- **Run.** `p2/run_gy32.sh` on linbox02, GPU idle at launch, the code of iteration 159. Result in `p2/results/gyroid_drop_tri.jsonl`, log in `p2/results/gyroid_tri32.log`.
  - h = 1/32: 16,351 nodes, 171,022 samples, 373,436 guards, audit 2,749,294 points.
  - Sample area 6.9695 (6.8013 and 6.8946 at h = 1/8 and 1/16).
  - Build 44.6 s.
  - All 60 steps converged: Newton 1,246, CG 1,345,618, truncations 485, 6 steps stalled at the rounding floor, worst final ratio 8.3e-8.
  - **Zero penetrations**; minimum audited gap 4.75e-7, against a separation of 4.69e-7.
  - Median 108.1 s/step, total 6,670 s. The landing steps cost the most (step 6: 400 s, 111 Newton, 798 active).
- **Convergence of the trilinear sequence.** Maximum COM-trajectory differences:

| run | vs `newton_mk` 64 | vs `newton_mk` 48 | min COM (step) | nodes | s/step |
|---|---|---|---|---|---|
| trilinear 1/8 | 1.56e-2 | 1.58e-2 | 0.47470 (9) | 811 | 14.8 |
| trilinear 1/16 | 7.28e-3 | 7.32e-3 | 0.46892 (10) | 3,211 | 27.0 |
| trilinear 1/32 | 1.32e-3 | 1.56e-3 | 0.46479 (10) | 16,351 | 108.1 |
| `newton_mk` 16 | 1.04e-2 | | 0.46581 | 2,782 | 0.0097 |
| `newton_mk` 24 | 5.59e-3 | | 0.46586 | 8,212 | 0.0181 |
| `newton_mk` 32 | 5.58e-3 | | 0.46587 | 15,447 | 0.0307 |
| `newton_mk` 48 | 5.00e-4 | | 0.46337 | 60,237 | 0.113 |
| `newton_mk` 64 | ref | | 0.46364 | 104,672 | 0.213 |

  - Successive trilinear trajectory differences are 8.52e-3 (1/8 → 1/16) and 6.24e-3 (1/16 → 1/32), a ratio of 1.37. The bounce minimum gives 1.40.
  - This is not the asymptotic range. Richardson with that ratio puts the bounce minimum at 0.4544, about 0.01 below every tet result, and the extrapolated trajectory 1.5e-2 from `newton_mk` 64. Iteration 159's first-order guess (0.4631, from two points) does not survive the third point.
  - The likely reason is P1's h/t effect still at work: h/t ≈ 2, 1, 0.5 across the three runs, and the wall is resolved by about two cells only at h = 1/32.
- **Reference.**
  - `newton_mk`'s fTetWild meshes are not nested. Its bounce minimum stalls at about 0.4658 for res 16–32, then drops to 0.4634–0.4636 at 48/64, and its final COM oscillates.
  - The best available estimate is `newton_mk` 48/64: they differ by 5.0e-4 in trajectory and by 2.7e-4 in bounce minimum. That spread is a lower bound on the reference's uncertainty, not an estimate of it.
  - **No reference with a defensible uncertainty is stated for the gyroid drop.** An equal-accuracy claim on this scene needs either a further `newton_mk` level (res 96, with fTetWild meshing cost) or a trilinear h = 1/64 run. At the observed growth (3.6x to 4x per level in s/step), h = 1/64 would take roughly 7–8 hours for the 60 steps.
- **Reading against `newton_mk` 64, as a provisional yardstick.**
  - Trilinear 1/32 (16,351 nodes, 1.32e-3) lies between `newton_mk` 32 (15,447 nodes, 5.6e-3) and 48 (60,237 nodes, 5.0e-4).
  - At about the same node count it is about 4x closer to `newton_mk` 64 than `newton_mk` 32 is. That is the first sign of a per-node advantage on the gyroid, but it is measured against a reference of unstated accuracy.
  - **Wall-clock: no contest.** 108 s/step against 31–113 ms/step, so 1,000–3,500x slower. The cost is the 1/64 quadrature (608,000 points at h = 1/32), plus the active-set PCG with up to 1,000 constraints: 1.35M CG iterations, about 1,080 per Newton iteration. Newton counts (1,246) are 3x `newton_mk`'s at res 64 (440).
  - On the gyroid, the JAX path is far from competitive. The paths to closing the gap are P1's hierarchical basis (fewer quadrature points per thin wall), a better preconditioner for the constrained system, and P6's GPU port.
- **Checks.**
  - Numbers from `p2/results/gyroid_drop_tri.jsonl` (rows h = 1/8, 1/16, 1/32) and `p2/results/gyroid_drop_mk.jsonl`, recomputed from the `com` arrays.
  - `gyroid_tri32.log` has no Traceback and 60 step lines.
  - The monitor watching this run delivered no events after step 30, though the run wrote its result at 03:29. The run's own log is complete; the gap was in the watcher, not the job.
- **Next.**
  1. The drop8k and drop64k runs (`p2/run_p2e.sh`, `drop_study.py --table-n 20/40`, both solvers) started automatically after this run, on an idle GPU.
  2. Then the P2 summary. Its open item: a reference with an uncertainty for the gyroid drop. That is a resources question (`newton_mk` res 96 meshing, or trilinear h = 1/64 at hours of GPU time), to be raised at the end of P2.

## Iteration 161 — P2: drop8k/drop64k constants; four solver fixes for whole-face contact (2026-12-14)

- **Question.** The remaining P2 scenes are drop8k and drop64k. Does the trilinear contact solver handle them? Both drop the same cube, but with the speed table's contact constants for 20 and 40 nodes per side.
- **Scene change.** `p2/drop_study.py --table-n n` sets d̂ = 0.15 s0, ε_v = 0.01 s0/dt and κ_A = κ_n / s0², with s0 = 0.5/(n − 1) and κ_n the table's per-vertex cubic stiffness for vertex mass ρ L³/n³. The default, n = 10, reproduces drop1k exactly.
  - The definitions come from `research/suite/bench.py`: `T2-drop-n{10,20,40}` are `_block` cubes of side 0.5 at height 0.05.
  - Physically, the cubic's peak pressure 3 κ_A d̂² shrinks with d̂²: 6.0e4 Pa for drop1k, 1.4e4 Pa for drop8k, 3.2e3 Pa for drop64k. The cube's weight per unit area is ρ g L = 4.9e3 Pa. So drop8k's impact and drop64k's resting state are carried by the separation constraint, over the whole bottom face, not by the penalty.
- **`newton_mk` rows** (linbox02, GPU idle; the solver side is unchanged). Files: `p2/results/drop_n20_mk.jsonl` and `drop_n40_mk.jsonl`.

| scene | res | nodes | final COM | min gap | pen | Newton | CG | ms/step |
|---|---|---|---|---|---|---|---|---|
| drop8k | 4 | 125 | 0.2513144 | 3.96e-7 | 0 | 525 | 3,226 | 3.7 |
| drop8k | 8 | 729 | 0.2511453 | 3.96e-7 | 0 | 475 | 5,656 | 4.8 |
| drop8k | 16 | 4,913 | 0.2510539 | 3.96e-7 | 0 | 430 | 7,923 | 8.9 |
| drop8k | 32 | 35,937 | 0.2510047 | 3.96e-7 | 0 | 466 | 14,361 | 32.3 |
| drop8k | 64 | 274,625 | 0.2509782 | 3.95e-7 | 0 | 534 | 26,448 | 466.6 |
| drop64k | 4 | 125 | 0.2493663 | 1.93e-7 | 0 | 747 | 4,556 | 3.4 |
| drop64k | 8 | 729 | 0.2492585 | 1.93e-7 | 0 | 328 | 4,104 | 3.6 |
| drop64k | 16 | 4,913 | 0.2492147 | 1.93e-7 | 0 | 355 | 7,750 | 6.1 |
| drop64k | 32 | 35,937 | 0.2491966 | 1.92e-7 | 0 | 422 | 17,878 | 29.8 |
| drop64k | 64 | 274,625 | 0.2491898 | 1.92e-7 | 0 | 520 | 42,421 | 785.6 |

  In both scenes `newton_mk`'s minimum gap equals its separation (1e-4 d̂), as predicted.
- **Trilinear failures and fixes** (`src/diff_vbd/solver/implicit/newton.py`; traces in `p2/results/`: `p2e_stuck.log`, `n20t16_slow.log`, `n20t4_dbg.log`, `n40t16_dbg.log`, `p2g_nan.log`).
  1. **drop8k res 16, step 6: no progress for 50 min.** Each Newton step was cut to 0.1–1% by the feasible step: some point outside the candidate band (2 × separation) was carried past the separation. Points joined the working set a few at a time (0 → 818 in 43 iterations, ratio 0.66 → 0.41).
     - **Fix: linearised crossing constraints.** After each projected solve, every constraint point whose linearised gap after the full step, gap + aᵀd, falls below the separation joins the working set at once, with the equality aᵀd = r.
     - First version r = 0.99 (sep − gap): the target puts points from outside the penalty zone deep inside it. On drop8k res 4 the direction then rose in energy, and Armijo halved the step 40 times.
     - Final version r = 0.5 (sep − gap), so a crossing point goes halfway to the separation. Points within 2 × separation keep r = 0; only those are excluded from the feasible-step test.
     - Equalities with r ≠ 0 are met by a particular solution d_p (minimum-norm solution of Aᵀd = r, by sparse LSQR), plus a null-space correction for −(g + H d_p).
  2. **Descent safeguard.** Even halfway targets gave an ascent direction at drop8k res 16 (slope gᵀd = +1.53; d = 0 is not in the affine set). If gᵀd ≥ 0, the direction is recomputed without targets: only points within 2 × separation are added, and the feasible step truncates the rest. That is the iteration-159 rule, a descent direction.
  3. **Range basis replaces the dense Gram pseudo-inverse.** drop8k's landing put about 8,000–10,000 points in the working set. The dense pseudo-inverse of AᵀA (padded to 16k × 16k) was CPU-bound for tens of minutes, with the GPU at 0%.
     - `_projector` now returns an orthonormal basis Q of range(A) on the touched degrees of freedom only. It is taken from the smaller of AᵀA (m × m) and AAᵀ (t × t), by symmetric eigendecomposition with relative cut 1e-12.
     - A flat patch has about 30 points per cell face against 4 face nodes, so t ≪ m there. For the gyroid, m < t.
     - The projected PCG applies v ↦ v − Q Qᵀ v on the touched DOFs. The QP multipliers μ come from sparse LSQR.
  4. **Rounding floor and NaN** (drop64k res 16, step 12). With about 8,000 active constraints, the KKT residual from bounded least squares (lsmr) had a floor of about 5e-7 to 1e-6. The stall rule did not fire: it measured "not halving" against 1.03e-6, just above its 1e-6 threshold. At that floor the projected PCG broke down (rz → 0, α = 0/0) and returned NaN.
     - (a) Both PCGs stop at a breakdown (pᵀAp ≤ 0 or rz ≤ 0).
     - (b) The stall rule tests the lowest ratio reached.
     - (c) The KKT residual is now |g − Q Qᵀ g| on the active set, an exact orthogonal projection. Bounded least squares, at its default tolerance, only picks the active set.
     - Tightening lsmr to 1e-12 instead was tried: it cost about 100 s per Newton pass (step 6 took 796 s) and was dropped.
  - After all four, drop64k res 16 converged through step 12: landing step 5 in 31 s and 17 Newton iterations, with 7,888 held constraints and minimum audited gap 2.1e-7. All 19 tests pass after each change (linbox02 CPU). The traced validation run was stopped after step 12 to start the clean queue.
- **Consequence.** Every trilinear result of iterations 157–160 (drop1k, bowl, gyroid) came from earlier solver rules. All are being rerun with the final code (`p2/run_p2g.sh`, linbox02, GPU idle at launch):
  - drop8k res 4–32;
  - drop64k res 4–16;
  - drop1k res 4–32;
  - bowl res 4–32;
  - gyroid h = 1/8, 1/16, 1/32;
  - drop64k res 32, last.

  The earlier rows stay in `p2/results/` and `superseded/` for comparison.
- **Checks.** The `newton_mk` tables were recomputed from the two jsonl files. The trilinear numbers quoted above are from the named trace logs.
- **Next.** The rerun results: equal-accuracy tables for drop8k and drop64k, plus checks that drop1k, bowl and gyroid are unchanged within their uncertainties. Then the P2 summary.

## Iteration 162 — P2: bowl res 32 hung at landing under the iteration-161 rules; a ratio-test band on the working set's adds (2026-12-14)

- **Question.** Does the final iteration-161 solver run the bowl at res 32 as before (iteration 159: about 5 s per step), and if not, why?
- **Observation** (linbox02, `run_p2g.sh` queue). The bowl rows for res 4, 8 and 16 finished. Res 32 sat on step 4 (the landing) for more than 14 minutes: no output, python at about 1,075% CPU, GPU at 0%. The queue was stopped by PID. The res 32 case was rerun alone with `DIFF_VBD_IMPLICIT_TRACE=1`, plus a new per-round trace line in `_direction`.
- **Diagnosis** (`p2/results/bowl32_band_trace.log` covers the fixed run; the pre-fix trace was overwritten, so its numbers are quoted from the session):
  - Newton iteration 0 of step 4: the full step would carry 6,282 constraint points past the separation. All of them joined the working set at once with halfway targets.
  - QP-multiplier releases then dropped about half the set per round (6,286 → 3,395 → 1,695 → 834 → 380) until the rounds ran out. Each round was a dense eigendecomposition on several thousand dimensions, about 25 s on the CPU. Total: 215 s for one direction.
  - The resulting step was only 1.95e-3. The next iteration repeated the pattern (199 s, step 1.2e-4).
  - On the concave bowl, the points reach the separation at very different fractions of the step, and their halfway equalities are mutually inconsistent. On a flat landing they all cross together, which is why drop8k and drop64k did not show this.
- **Change** (`src/diff_vbd/solver/implicit/newton.py`, `_direction`):
  - Points within 2 × separation still always join the set.
  - Of the points outside that band, only those whose crossing fraction t = (gap − sep)/(gap − gap_after) is within `ADD_BAND` = 2 × the smallest join in a round (a ratio-test band).
  - Add rounds are capped at `ADD_ROUNDS` = 16; the feasible step truncates whatever is left.
  - The per-round trace line is printed only when `DIFF_VBD_IMPLICIT_TRACE` is set.
- **Expectation.** On flat landings the band takes every crossing point, so the results should be unchanged. On the bowl the set should stay small enough that release rounds are cheap.
- **Result** (linbox02 GPU; debug runs, partly concurrent, so their timings are not comparisons):
  - **Bowl res 32** (`p2/results/bowl32_band_dbg.jsonl`): the landing step took 51 Newton iterations and 146 s, about 30 of them with truncated steps while the contact grew to 44 active points. In most of those iterations the targeted working set did not settle and the descent fallback was taken. The whole run: 514 Newton iterations, 15 stalled steps (worst ratio 1.08e-7), 22 truncations, 7.5 s per step, zero penetrations, minimum gap 4.9e-7. Final COM 0.16904601, against 0.16904599 in iteration 159 (`bowl_tri_v2.jsonl`): a difference of 1.8e-8, far inside the reference uncertainty of 4e-5.
  - **drop8k res 16** (`p2/results/n20t16_band_dbg.jsonl`, trace `n20t16_band_trace.log`): final COM 0.25092119977975286, against 0.2509211997798248 for the iteration-161 code (`g_drop_n20_tri.jsonl`). Both have 303 Newton iterations and 0 stalled steps. The trace has 47 rounds that shrink the set, 32 of them releasing targeted points, so a rule that dropped targets at the first release would have changed drop8k. That alternative was not used.
  - Tests: 19/19 pass (`tests/test_implicit.py`, linbox02 CPU, `JAX_PLATFORMS=cpu uv run --locked python -m pytest -q -x`, 49.8 s).
- **Open.** The bowl landing at res 32 is still about 3x slower per step than the iteration-159 rules (debug timing). The cost is the failed targeted attempt before the descent fallback in each truncated iteration. The idle-GPU rerun will give the real number. The bowl comparison of iteration 158 is at res 8, where the trilinear result already matches `newton_mk` at res 64, so it does not hinge on res 32.
- **Rerun.** The iteration-161 queue outputs moved to `~/nedo-runs/suite/implicit/p2/pre_band/` on linbox02. `run_p2g.sh` was relaunched with the band rule, the GPU idle at launch (0%, 40 MiB): drop8k res 4–32 → drop64k res 4–16 → drop1k res 4–32 → bowl res 4–32 → gyroid h = 1/8, 1/16, 1/32 → drop64k res 32.
- **Checks.** The numbers above were read from the named jsonl files and traces, and from `results/g_drop_n20_tri.jsonl` and `results/bowl_tri_v2.jsonl`.
- **Next.** The rerun results, then the equal-accuracy tables (iteration 163) and the P2 summary.

## Iteration 163 — P2: the drop8k res 32 landing cost; compute moved to linbox03 and calibrated (2026-12-14)

- **Question 1.** The band-rule queue (iteration 162) stopped printing for 20 minutes in drop8k res 32. Is that a regression?
  - **Not in the answer.** Rerun alone with the trace (linbox02, `p2/results/n20r32_band_dbg.jsonl`, trace `n20r32_band_trace.log`): final COM 0.2509432427831349, against 0.25094324278319063 for the iteration-161 code (`pre_band/g_drop_n20_tri.jsonl` on linbox02). Same 320 Newton iterations, 0 stalls, median step 2.41 s in both.
  - **In time, yes.** The landing step (step 6, 15 Newton iterations, 29,957 held constraints) took 1,195.6 s, against 481.2 s with the iteration-161 code. Whole run: 1,375 s against 649 s.
  - The landing step was already the bulk of the iteration-161 run. The cost is outside the direction (2.7–7 s per pass): it is `_active_set` (the `rest` column), 30–355 s per pass once about 22–30k candidates lie within 2 × separation.
- **Change tried:** take the unconstrained minimum-norm multipliers by sparse LSQR first, and call the bounded solver only if one is negative. Same answer, still slow: COM 0.2509432427831349, step 6 1,099.3 s, total 1,279 s (`n20r32_lsqr_dbg.jsonl`, trace `n20r32_lsqr_trace.log`). The change is still in the code. Timers were added inside `_active_set` (LSQR seconds and iterations, whether the bounded solver ran, projector seconds); the profile now runs on linbox03.
- **Host change.** The user: "Use linbox03 from now on." Recorded as a directive amendment (2026-12-14). My own debug run on linbox02 was stopped. The tree was copied to linbox03 `~/nedo-runs/suite/implicit` through the laptop (src without its venv, `newton_mk_build`, p1, p2); the two hosts do not trust each other's keys. Then:
  - `uv sync --locked --extra cuda` → `[CudaDevice(id=0)]`;
  - tests 19/19 (`JAX_PLATFORMS=cpu uv run --locked --extra cuda --extra dev python -m pytest -q -x tests/test_implicit.py`, 61.5 s).
  - linbox03 at launch: GPU 0%, 41 MiB; load 1.4; 12 cores; no other users' GPU processes.
- **Calibration** (`p2/run_l3cal.sh`; `p2/results/l3_n20_mk.jsonl`, `l3_n20_tri.jsonl`), drop8k on linbox03 against the linbox02 rows:

| solver | res | COM diff vs linbox02 | Newton (02 / 03) | ms per step (02 / 03) | 03/02 |
|---|---|---|---|---|---|
| `newton_mk` | 4 | 9.1e-13 | 525 / 555 | 3.7 / 6.0 | 1.6 |
| `newton_mk` | 8 | 0 | 475 / 417 | 4.8 / 5.8 | 1.2 |
| `newton_mk` | 16 | 0 | 430 / 434 | 8.9 / 10.7 | 1.2 |
| trilinear | 4 | 1.5e-14 | 248 / 250 | 28.2 / 107.9 | 3.8 |
| trilinear | 8 | 1.5e-14 | 283 / 283 | 108.4 / 158.3 | 1.5 |

  - The answers carry over. The `newton_mk` Newton totals differ although the trajectories agree to ≤ 9e-13. The likely cause is that the megakernel's pass count is not deterministic run to run; this was not checked.
  - The JAX trilinear path loses most on small problems (3.8x at res 4): many small device calls and host syncs per Newton pass, which is what the VM's slow wake-ups penalise. The megakernel makes few host round trips and loses 1.2–1.6x.
  - Both hosts have 12 cores (`nproc`). Per-core speed of the CPU-side active-set code on linbox03 is not yet measured.
  - **Consequence for P2.** Every equal-accuracy speed table is re-timed on linbox03 with both solvers. Expect the trilinear side to look worse at small sizes than in the linbox02 tables (iterations 158 and 161). Accuracy conclusions do not depend on the host.
- **Checks.** Every number above was read from the named jsonl files and traces.
- **Next.** The `_active_set` profile at the drop8k res 32 landing (linbox03, running). Fix the dominant cost. Then rerun the trilinear queue and the `newton_mk` rows on linbox03, and write the equal-accuracy tables.

## Iteration 164 — P2: the active-set multipliers by pruned least squares; the drop8k res 32 landing 13x cheaper (2026-12-14)

- **Question.** What makes `_active_set` cost 30–355 s per Newton pass at the drop8k res 32 landing, and can it be removed without changing the answers?
- **Profile** (linbox03, timers added to `_active_set`; `p2/results/n20r32_prof_bounded.log`), with the iteration-163 code (LSQR first, bounded solver if any multiplier is negative):
  - near 3,833: LSQR 0.14 s, bounded `lsq_linear` 6.64 s, projector 0.02 s;
  - near 21,856: LSQR 0.47 s, bounded 56.62 s, projector 0.12 s.
  - The minimum-norm multipliers always have some negative entries, so the bounded solver always ran, and it was the whole cost.
- **Change** (`src/diff_vbd/solver/implicit/newton.py`, `_active_set`; `PRUNE_ROUNDS` = 12): pruned least squares.
  - Minimum-norm multipliers by sparse LSQR. Drop the points with a negative multiplier (μ·|a| < −1e-8|g|) and solve again on the rest.
  - When none is negative, g's projection onto range(A_kept) is a nonnegative combination of the kept columns. The exact projected residual |g − QQᵀg| is then a valid KKT residual: an upper bound on the distance from g to the cone.
  - `lsq_linear` is only the fallback after 12 rounds without settling.
  - The trace line now also prints the kept count.
- **Expectation.** Same trajectories within the reference uncertainties, since the active set may differ only where the multipliers are not unique, and a landing step of roughly the direction cost.
- **Result** (linbox03, `p2/run_prune.sh`, log `p2/results/prune.log`):

| case | final COM | change | Newton (before / now) | stalls | penetrations |
|---|---|---|---|---|---|
| drop8k res 4 | 0.2508108660 | 2.3e-15 vs `l3_n20_tri` | 250 / 250 | 0 | 0 |
| drop8k res 8 | 0.2508807933 | 5.7e-15 vs `l3_n20_tri` | 283 / 292 | 1 | 0 |
| drop8k res 16 | 0.2509211998 | −6.4e-14 vs iteration 161 | 303 / 303 | 0 | 0 |
| drop8k res 32 | 0.2509432428 | −1.6e-15 vs iteration 162/163 | 320 / 320 | 0 | 0 |
| bowl res 8 | 0.1691074435 | 1.3e-7 vs `bowl_tri_v2` | 324 / 326 | 9 | 0 |
| bowl res 16 | 0.1690714895 | 8.5e-8 vs `bowl_tri_v2` | 421 / 411 | 13 | 0 |

  - Files: `pr_n20_tri.jsonl`, `pr_n20r32.jsonl`, `pr_bowl_tri.jsonl`.
  - The bowl changes are far inside its reference uncertainty (0.169024 ± 4e-5). The drop8k changes are at rounding level.
  - **drop8k res 32 landing** (step 6, traced): 15 Newton iterations, 91.9 s, 28,265 held constraints. Before: 481.2 s (iteration-161 code) and 1,195.6 s (band rule), both on linbox02. Whole run 269.0 s, against 649 s and 1,375 s.
  - Pruned LSQR settled every time; the bounded fallback never ran in the 10 traced passes. Per pass: 0.75 s at 3,841 candidates, 5.47 s at 21,794, 1.8–2.9 s at 29,883 (warm, fewer LSQR iterations).
  - Tests: 19/19 (linbox03 CPU).
- **Checks.** Every number above was read from the named jsonl files and `prune.log` / `n20r32_prof_bounded.log`.
- **Launched.** `p2/run_l3.sh` on linbox03 (GPU 0%, 41 MiB, no other GPU processes at launch). It runs both solvers on every P2 scene with this code, in order: drop1k, drop8k, bowl, drop64k (trilinear res 4–16), gyroid (`newton_mk` res 16–64, trilinear h = 1/8, 1/16, 1/32), then drop64k trilinear res 32. Output in `l3_*.jsonl`.
- **Next.** The equal-accuracy tables from the linbox03 queue, with references and uncertainties, then the P2 summary.

## Iteration 165 — P2: the linbox03 tables, both solvers on one host; renders; the gyroid h = 1/32 landing (2026-12-14)

- **Question.** With the iteration-164 code, what are the equal-accuracy comparisons on linbox03, both solvers on the same GPU?
- **Run.** `p2/run_l3.sh`, linbox03, launched 12:05 with the GPU idle (0%, 41 MiB, no other GPU processes). Rows finished between 12:07 (drop1k `newton_mk`) and 13:16 (gyroid trilinear h = 1/16), all before anything else used the host. Files: `p2/results/l3_*.jsonl`, log `results/l3.log`.
  - Errors are |final COM − reference| (gyroid: maximum trajectory difference from `newton_mk` res 64, as in iteration 160). ms is the median step.
  - References: drop8k 0.2509585 ± 1.1e-5 and drop64k 0.2491860 ± 2.5e-7 (iteration 161; the linbox03 trilinear rows reproduce the extrapolation, 0.2491863 for drop64k); bowl 0.169024 ± 4e-5.

| scene | solver | res | nodes | final COM | error | ms/step | pen. |
|---|---|---|---|---|---|---|---|
| drop8k | `newton_mk` | 16 | 4,913 | 0.2510539 | 9.54e-05 | 10.7 | 0 |
| drop8k | `newton_mk` | 32 | 35,937 | 0.2510047 | 4.62e-05 | 33.8 | 0 |
| drop8k | `newton_mk` | 64 | 274,625 | 0.2509782 | 1.97e-05 | 468.9 | 0 |
| drop8k | trilinear | 8 | 729 | 0.2508808 | 7.77e-05 | 161.4 | 0 |
| drop8k | trilinear | 16 | 4,913 | 0.2509212 | 3.73e-05 | 505.4 | 0 |
| drop8k | trilinear | 32 | 35,937 | 0.2509432 | 1.53e-05 | 2478.7 | 0 |
| drop64k | `newton_mk` | 32 | 35,937 | 0.2491966 | 1.06e-05 | 33.4 | 0 |
| drop64k | `newton_mk` | 64 | 274,625 | 0.2491898 | 3.79e-06 | 786.5 | 0 |
| drop64k | trilinear | 4 | 125 | 0.2492035 | 1.75e-05 | 196.8 | 0 |
| drop64k | trilinear | 8 | 729 | 0.2491908 | 4.76e-06 | 514.0 | 0 |
| drop64k | trilinear | 16 | 4,913 | 0.2491874 | 1.44e-06 | 3215.7 | 0 |
| bowl | `newton_mk` | 32 | 35,937 | 0.1694779 | 4.54e-04 | 47.4 | 0 |
| bowl | `newton_mk` | 64 | 274,625 | 0.1692112 | 1.87e-04 | 924.9 | 0 |
| bowl | trilinear | 8 | 729 | 0.1691074 | 8.34e-05 | 271.6 | 0 |
| bowl | trilinear | 16 | 4,913 | 0.1690715 | 4.75e-05 | 962.1 | 0 |
| gyroid | `newton_mk` | 48 | 60,237 | 5.00e-04 (vs res 64) | — | 117.8 | 0 |
| gyroid | trilinear | 8 | 811 | 1.56e-02 (vs res 64) | — | 7,530 | 0 |
| gyroid | trilinear | 16 | 3,211 | 7.28e-03 (vs res 64) | — | 13,067 | 0 |

  Every row of every file, with drop1k and the coarse `newton_mk` levels, is in the jsonl files. Every penetration count is 0.
- **Equal accuracy on linbox03:**
  - **drop8k.** Trilinear is about one level ahead. At ~4e-5: trilinear res 16 at 505 ms against `newton_mk` res 32 at 34 ms; at ~2e-5: trilinear res 32 at 2,479 ms against `newton_mk` res 64 at 469 ms. `newton_mk` is 5–15x faster.
  - **drop64k.** At ~4–5e-6: trilinear res 8 at 514 ms against `newton_mk` res 64 at 787 ms. **Trilinear is 1.5x faster.** On linbox02 (iteration 161, before the pruned least squares of iteration 164), `newton_mk` was 2.4x faster. Trilinear res 16 (1.4e-6, 3.2 s) is beyond `newton_mk`'s finest level.
  - **bowl.** Trilinear res 8 (8.3e-5, 272 ms) is more accurate than `newton_mk` res 64 (1.9e-4, 925 ms): **trilinear 3.4x faster** at better accuracy. On linbox02 it was 6.5x. The JAX path loses more than the megakernel on this host (iteration 163).
  - **drop1k.** No extrapolated reference with an uncertainty yet (as in iteration 157); the rows reproduce linbox02's to ≤ 2e-13.
  - **gyroid.** Still pre-asymptotic: no reference with an uncertainty, so no equal-accuracy claim. Trilinear h = 1/8 and 1/16 match iteration 160's trajectory errors exactly, at half the step time (7.5 s and 13.1 s, against 14.8 s and 27.0 s on linbox02).
- **The gyroid h = 1/32 landing.** In the same queue, h = 1/32 took 951 s for step 5 (43 Newton iterations) and had spent more than 48 minutes on step 6 when the queue was stopped (it was overlapped by the renders, below).
  - Traced alone with per-round timers (`results/gy32_trace_run2.log`): the landing's first direction added 6,954 points with targets. Then each round took 294–310 s, of which the projector took 2.4–2.8 s and the projected PCG 1–2 iterations.
  - The rest was the particular solution d_p, the minimum-norm solution of Aᵀd = r. It came from sparse LSQR at atol = btol = 1e-14, which ran to its cap of 20 m iterations (m ≈ 7k).
- **Change** (`newton.py`):
  - `_projector` keeps its eigendecomposition and exposes two pseudo-inverse solves:
    - if AᵀA = UWUᵀ: d_p = A(AᵀA)⁺r = A U W⁻¹ Uᵀ r, and μ = (AᵀA)⁺Aᵀg;
    - if AAᵀ = VWVᵀ on the touched rows: d_p = (AAᵀ)⁺A r, and μ = Aᵀ(AAᵀ)⁺g.
  - The particular solution and the release multipliers now use these instead of LSQR. Both are the same minimum-norm least-squares solutions LSQR converges to, up to the 1e-12 eigenvalue cut.
  - The round trace now prints the solve and projector seconds, and the release-multiplier time.
  - Tests 19/19 (linbox03 CPU).
- **Equivalence** (`p2/run_pinv.sh`, linbox03; two GPU jobs of another user ran throughout, so these timings are not comparisons):
  - drop8k res 8 and 16 (`results/pv_n20_tri.jsonl`): final COM equal to 5.6e-17 and 0.
  - bowl res 8 and 16 (`results/pv_bowl_tri.jsonl`): final COM within 3.1e-8 and 1.2e-9, far inside 4e-5; zero penetrations.
  - The gyroid checks and h = 1/32 are running.
- **Renders** (at the user's request; not timing runs). `contact_study.py --dump PREFIX` writes a `research/viz` render bundle per run:
  - trilinear: the SDF's zero level set at spacing size/64 (marching tetrahedra, welded, oriented along ∇φ), deformed through the trilinear basis;
  - `newton_mk`: its boundary faces.
  - Rendered on linbox03 (Blender 4.3 env at `~/nedo-runs/viz`). The user's hosts were linbox02 at first, then linbox01, then linbox03; linbox01's GPU was 98% used by another user, and one `newton_mk` bundle failed there for lack of memory.
  - Labelled side-by-side videos (real time and 4x slow), built with `p2/figures/side.sh`:
    - `p2/figures/side_bowl_labelled*.mp4` (trilinear res 4 / `newton_mk` res 8);
    - `p2/figures/side_gyroid_labelled*.mp4` (trilinear h = 1/16, 3,211 nodes / `newton_mk` res 64, 104,672 nodes).
  - The render runs overlapped the P2 queue from 13:51 to 15:05; only gyroid h = 1/32 was running then, and it is being rerun.
- **Checks.** The table was generated from the jsonl files by script. The row completion times are the files' modification times on linbox03.
- **Next.** The gyroid equivalence and h = 1/32 results, and drop64k res 32. Then idle-host re-timing of any trilinear row whose code changed since its timing. Then the P2 summary, with the gyroid reference raised as a resources question.

## Iteration 166 — P2: gyroid h = 1/32 with the pseudo-inverse solves; drop64k res 32 fails at step 18, and why; surface extraction by dual contouring of SDF data (2026-12-14)

- **Questions.** (1) Do the iteration-165 pseudo-inverse solves leave the gyroid answers unchanged, and does gyroid h = 1/32 now land in reasonable time? (2) What does drop64k trilinear res 32 give against 0.2491860 ± 2.5e-7? (3) At the user's request: render the trilinear surface with the method of arXiv 2604.00157.
- **Gyroid** (`p2/run_pinv.sh`, linbox03; files `results/pv_gyroid_tri.jsonl`, `results/pv_gyroid_tri32.jsonl`, `results/gy32_pv_trace.log`). Error = maximum COM-trajectory difference from `newton_mk` res 64, as in iterations 160 and 165:
  - h = 1/8 and 1/16: trajectories within 9.2e-8 and 1.3e-7 of the iteration-165 rows; errors 1.556e-2 and 7.284e-3, unchanged.
  - h = 1/32 (16,351 nodes): error 1.315e-3 (iteration 160: 1.32e-3); 1,104 Newton iterations, 523,523 CG; 9 stalled steps, worst ratio 4.3e-8; 0 penetrating; total 4,077 s. Landing: step 5 80.8 s, step 6 466.7 s (iteration 165: step 5 951 s, step 6 > 48 min).
  - Not a timing: CPU-heavy extraction tests (below) ran beside it from about 17:15, and steps 30 and 40 took 96 s and 71 s, against about 31 s in steps 14–16 and 30 s at step 50. Median step 51.7 s.
  - On the gyroid `newton_mk` stays far ahead: res 48 (60,237 nodes) is within 5.0e-4 of res 64 at 118 ms per step. There is still no reference with an uncertainty here.
- **drop64k res 32** (`run_pinv.sh`, last row; `results/pinv.log`). **Failed**: `RuntimeError: trilinear res 32: step 18 did not converge (ratio 3.55e-04)`, after step 12 took 1,403.9 s and step 18 ran from 18:36 to 20:15. Steps 13–17 took 49–82 s, with 15–16k active points.
- **Diagnosis** (traced rerun, `results/n40r32_trace_old.log`, stopped after step 13). The time is the bounded least-squares fallback of `_active_set` (`lsq_linear`), which runs when 12 rounds of pruned LSQR leave negative multipliers:
  - it ran 5 times by step 13: once at step 5 (31,242 candidates, 680.3 s), once at step 10 (4,902, 260.8 s), three times at step 12 (17,762 / 19,130 / 19,638 candidates: 639.5 s, 632.2 s, 873.2 s; 2,145 s of step 12's 2,317.5 s);
  - every other part of a pass took seconds: LSQR 5–27 s, projector ≤ 1.7 s, working-set rounds 0.1–1.7 s.
  - Iteration 164 never saw the fallback run in its 10 traced passes (drop8k res 32), so its "fallback only" cost was not measured at this size.
- **Change** (`newton.py`, `_active_set`):
  - PRUNE_ROUNDS 12 → 48 (each round is one LSQR solve, ~0.1–2 s);
  - new BOUNDED_MAX = 2000: the bounded solver backs up an unsettled pruning only up to 2,000 candidates;
  - above that, the multipliers are the pruned ones clipped at zero, and the KKT residual is |g − Aλ| with λ ≥ 0, which is itself an upper bound on the distance from g to the cone (so the stop test stays conservative; it can only be harder to pass than the projected residual);
  - the trace prints the pruning rounds and which fallback ran.
  - Running: tests, then drop64k res 32 traced with this code (`p2/run_clip.sh`, files `cl_drop_n40_tri32.jsonl`, `n40r32_clip_trace.log`).
- **Rendered surface by dual contouring of signed distance data** (Carrera, Wang, Batty, Stein, Sellán, SIGGRAPH 2026, arXiv 2604.00157). The user asked for this method for the trilinear basis's animation surface.
  - Implementation: the paper's maintained code, `gpytoolbox.dual_contouring_of_signed_distance_data` (gpytoolbox 0.3.8, default parameters), in its own venv on linbox03 (`~/nedo-runs/suite/implicit/dcsdf_env`), so the project's locked environment is untouched. `p2/dc_mesh.py` is the bridge; `contact_study.py --viz-mesh dc` selects it (default `mt`, marching tetrahedra). Quads are split along the shorter diagonal, then oriented and attached to the trilinear basis as before.
  - The method needs signed **distance** samples. The scene SDFs are only 1-Lipschitz lower bounds (the sheet gyroid's (|g| − c)/(√3 k) underestimates by up to √3). Fed φ directly, the vertices sat 0.37 δ RMS and up to 2.2 δ off φ = 0 (δ = size/64; first run, measured in φ; its log was overwritten by the second run, so this number is from the run's console output only). So the samples are redistanced: the sign of φ times the distance to a marching-tetrahedra mesh at δ/4.
  - A lattice with nodes on the box faces gave degenerate sign changes there: 1,868 open edges and box-face area 0.23 against 1.05 (second run: distances in `results/dc_test_gyroid.log`, edge and area counts from a direct count on its saved mesh, `dc_test_gyroid_v1.npz` on linbox03). The lattice is now offset by half a cell, as `marching_tetrahedra` does.
  - Result (`results/dc_test_gyroid2.log`), distances to the δ/4 reference mesh:

| surface (δ = 1/64) | vertices | RMS / δ | p99 / δ | max / δ | area | box-face area | open edges |
|---|---|---|---|---|---|---|---|
| dual contouring, redistanced | 42,574 | 0.014 | 0.058 | 0.187 | 7.0104 | 1.013 | 0 |
| marching tetrahedra | 124,834 | 0.025 | 0.126 | 0.332 | 6.8946 | 0.895 | 0 |
| reference (MT at δ/4) | — | — | — | — | 7.0091 | 1.050 | 0 |

  - Extraction cost on linbox03 CPU: 9.4 s redistancing plus 559 s dual contouring (4 threads, beside other jobs).
  - Render (`p2/run_vizdc.sh`, linbox03; not timing runs): gyroid trilinear h = 1/16 rerun with `--dump --viz-mesh dc` (78 of 42,574 vertices attach by the clipped fallback), rendered as before. Videos: `p2/figures/side_gyroid_dc_labelled.mp4`, `side_gyroid_dc_labelled_slow4x.mp4`, `vdc_gyroid_trilinear_16.mp4`. The sheet's cut faces are closed and sharp; some stair-stepping remains along the cut edges, and there is one small triangular dent on the large central face.
- **Host use.** linbox03 only. A GPU job of another user was gone by 17:08. The extraction tests, the render and the traced runs overlapped the gyroid h = 1/32 and drop64k rows; none of them is a timing row.
- **Checks.** Gyroid numbers from the jsonl files by script; the fallback times and step numbers from `n40r32_trace_old.log` by grep; the mesh numbers from the two `dc_test` logs and a direct count on the saved meshes on linbox03.
- **Next.** The drop64k res 32 row with the capped fallback; equivalence of the change on the rows it can touch; idle-host re-timing; the P2 summary with the gyroid reference raised as a resources question.

## Iteration 167 — P2: drop64k res 32 completes with the capped fallback; equivalence; re-timing launched (2026-12-14/15)

- **Question.** With the iteration-166 change (PRUNE_ROUNDS 48, bounded solver only up to 2,000 candidates), does drop64k trilinear res 32 complete, what does it give against 0.2491860 ± 2.5e-7, and does the change leave the other rows unchanged?
- **Tests.** 19/19 (`results/clip_tests.log`, linbox03 CPU).
- **drop64k res 32** (`p2/run_clip.sh`, linbox03, traced; `results/cl_drop_n40_tri32.jsonl`, `results/n40r32_clip_trace.log`):
  - **completes**: final COM 0.2491866, error 5.8e-7; 404 Newton iterations, 47,642 CG, 3 truncations, 2 stalled steps, worst ratio 2.1e-8; 0 penetrating, minimum gap 1.98e-7.
  - Error sequence res 4 → 32: 1.75e-5, 4.76e-6, 1.44e-6, 5.8e-7. Ratios 3.7, 3.3, 2.5: still converging, slowing at the finest level. The res-32 value lies 6e-7 from the reference, which was extrapolated from coarser levels with ±2.5e-7; the reference's uncertainty may be optimistic, and a res-32-based extrapolation is part of the P2 summary.
  - The former trouble steps: step 5 68.4 s, step 10 59.5 s, step 12 109.2 s (was 1,403.9 s untraced, 2,317.5 s traced), step 18 58.5 s with 7 Newton iterations (did not converge before).
  - Pruned LSQR settled in every one of the 391 passes, in 1–28 rounds; 10 passes needed more than 12, the old cap. Neither the clipped nor the bounded fallback ran. So the cure was the round cap; the clipped path is untested on a real case.
  - Not a timing: from about 23:05 (step 52 on) another user's jobs ran on linbox03 (two GPU processes, load ~14.9 on 12 cores); steps 52–59 took 382–439 s against 59–130 s before. Total 6,429 s.
- **Equivalence** (`p2/run_cleq.sh`, linbox03, traced; final COM against the previous rows):
  - drop8k res 8, 16, 32 (`results/cq_n20_tri.jsonl` against `pv_n20_tri.jsonl`, `pr_n20r32.jsonl`): differences 0, 0, 5.6e-17;
  - bowl res 8, 16 (`results/cq_bowl_tri.jsonl` against `pv_bowl_tri.jsonl`): 5.2e-14, 5.3e-13;
  - drop64k res 4, 8, 16 (`results/cq_n40_tri.jsonl` against `l3_drop_n40_tri.jsonl`): 0, 5.6e-12, 1.7e-9 (the one pass in these runs that needed more than 12 rounds is in res 16; 1.7e-9 is far inside the ±2.5e-7 reference uncertainty).
  - Zero penetrations throughout.
- **Re-timing launched** (`p2/run_t4.sh`, linbox03, from 00:53 with the GPU idle: 0%, 41 MiB, no GPU processes, no other user's process above 50% CPU). Both solvers on every P2 scene with the current code, in the order of iteration 164's queue, then drop64k trilinear res 32 and gyroid trilinear h = 1/32 last. Before and after every row the script records the load average, the GPU process count and other users' busy processes, so a row that overlapped another user can be identified. Output `t4_*.jsonl`, log `t4.log`.
- **Checks.** Numbers from the named jsonl files by script; round counts and fallback counts from the trace by grep; step times from the trace.
- **Next.** The re-timed equal-accuracy tables; a reference for drop64k that includes res 32; the P2 summary, with the gyroid reference raised as a resources question.

## Iteration 168 — P2: re-timed tables on idle linbox03, both solvers; the drop64k reference revisited; P2 summary (2026-12-15)

- **Question.** With the current code (iterations 164–166), what are the equal-accuracy comparisons, both solvers timed on the same idle GPU?
- **Run.** `p2/run_t4.sh`, linbox03, 00:53–03:53. Every row's before/after host line (`results/t4.log`) shows 0 GPU processes of others and no other user's process above 50% CPU; the load averages of 4–12 are this queue's own trilinear rows (CPU-bound host side). Files `results/t4_*.jsonl`. Per-call latency on linbox03 was measured in iteration 163 (calibration against linbox02); timings here are not mixed with linbox02's.
  - Errors: |final COM − reference| with references drop8k 0.2509585 ± 1.1e-5, drop64k 0.2491860 ± 2.5e-7, bowl 0.169024 ± 4e-5; gyroid: maximum COM-trajectory difference from `newton_mk` res 64 (no reference). ms/step is the median step.

| scene | solver | res | nodes | final COM | error | ms/step | Newton | pen. |
|---|---|---|---|---|---|---|---|---|
| drop8k | `newton_mk` | 4 | 125 | 0.2513144 | 3.56e-04 | 6.4 | 597 | 0 |
| drop8k | `newton_mk` | 8 | 729 | 0.2511453 | 1.87e-04 | 6.7 | 435 | 0 |
| drop8k | `newton_mk` | 16 | 4,913 | 0.2510539 | 9.54e-05 | 10.9 | 441 | 0 |
| drop8k | `newton_mk` | 32 | 35,937 | 0.2510047 | 4.62e-05 | 36.0 | 475 | 0 |
| drop8k | `newton_mk` | 64 | 274,625 | 0.2509782 | 1.97e-05 | 472.6 | 536 | 0 |
| drop8k | trilinear | 4 | 125 | 0.2508109 | 1.48e-04 | 112.0 | 248 | 0 |
| drop8k | trilinear | 8 | 729 | 0.2508808 | 7.77e-05 | 189.1 | 287 | 0 |
| drop8k | trilinear | 16 | 4,913 | 0.2509212 | 3.73e-05 | 521.7 | 303 | 0 |
| drop8k | trilinear | 32 | 35,937 | 0.2509432 | 1.53e-05 | 2,509.8 | 321 | 0 |
| drop64k | `newton_mk` | 4 | 125 | 0.2493663 | 1.80e-04 | 5.4 | 522 | 0 |
| drop64k | `newton_mk` | 8 | 729 | 0.2492585 | 7.25e-05 | 6.2 | 366 | 0 |
| drop64k | `newton_mk` | 16 | 4,913 | 0.2492147 | 2.87e-05 | 9.3 | 357 | 0 |
| drop64k | `newton_mk` | 32 | 35,937 | 0.2491966 | 1.06e-05 | 35.4 | 425 | 0 |
| drop64k | `newton_mk` | 64 | 274,625 | 0.2491898 | 3.79e-06 | 788.3 | 517 | 0 |
| drop64k | trilinear | 4 | 125 | 0.2492035 | 1.75e-05 | 213.5 | 297 | 0 |
| drop64k | trilinear | 8 | 729 | 0.2491908 | 4.76e-06 | 556.9 | 333 | 0 |
| drop64k | trilinear | 16 | 4,913 | 0.2491874 | 1.44e-06 | 4,133.3 | 359 | 0 |
| drop64k | trilinear | 32 | 35,937 | 0.2491866 | 5.81e-07 | 55,882.6 | 394 | 0 |
| bowl | `newton_mk` | 4 | 125 | 0.1758930 | 6.87e-03 | 8.2 | 618 | 0 |
| bowl | `newton_mk` | 8 | 729 | 0.1718901 | 2.87e-03 | 6.9 | 367 | 0 |
| bowl | `newton_mk` | 16 | 4,913 | 0.1702269 | 1.20e-03 | 14.4 | 394 | 0 |
| bowl | `newton_mk` | 32 | 35,937 | 0.1694779 | 4.54e-04 | 47.9 | 448 | 0 |
| bowl | `newton_mk` | 64 | 274,625 | 0.1692112 | 1.87e-04 | 919.5 | 491 | 0 |
| bowl | trilinear | 4 | 125 | 0.1703403 | 1.32e-03 | 255.3 | 309 | 0 |
| bowl | trilinear | 8 | 729 | 0.1691074 | 8.34e-05 | 302.5 | 284 | 0 |
| bowl | trilinear | 16 | 4,913 | 0.1690715 | 4.75e-05 | 1,038.7 | 440 | 0 |
| bowl | trilinear | 32 | 35,937 | 0.1690460 | 2.20e-05 | 5,341.4 | 480 | 0 |
| gyroid | `newton_mk` | 16 | 2,782 | — | 1.04e-02 (vs mk 64) | 11.9 | 360 | 0 |
| gyroid | `newton_mk` | 24 | 8,212 | — | 5.59e-03 (vs mk 64) | 20.7 | 430 | 0 |
| gyroid | `newton_mk` | 32 | 15,447 | — | 5.58e-03 (vs mk 64) | 36.3 | 395 | 0 |
| gyroid | `newton_mk` | 48 | 60,237 | — | 5.00e-04 (vs mk 64) | 120.4 | 457 | 0 |
| gyroid | `newton_mk` | 64 | 104,672 | — | 0.00e+00 (vs mk 64) | 215.4 | 440 | 0 |
| gyroid | trilinear | h = 1/8 | 811 | — | 1.56e-02 (vs mk 64) | 7,709.0 | 624 | 0 |
| gyroid | trilinear | h = 1/16 | 3,211 | — | 7.28e-03 (vs mk 64) | 14,224.8 | 833 | 0 |
| gyroid | trilinear | h = 1/32 | 16,351 | — | 1.32e-03 (vs mk 64) | 38,383.2 | 1111 | 0 |

  drop1k rows are in `t4_drop_n10_*.jsonl` (no reference with an uncertainty yet, as before).
- **Agreement with earlier runs.** Every final COM matches the iteration-165/167 rows (drop8k, drop64k, bowl to the printed digits; gyroid `newton_mk` res 64 trajectory to 2.4e-12; gyroid trilinear h = 1/32 error 1.316e-3 against 1.315e-3).
- **The drop64k reference revisited** (Richardson on the `t4` rows):
  - trilinear res 4/8/16: order 1.94, limit 0.24918627; res 8/16/32: order 1.95, limit 0.24918628. The trilinear sequence is in its asymptotic range and self-consistent to 1e-8.
  - `newton_mk` res 16/32/64: order 1.42, limit 0.24918573 — not yet asymptotic.
  - The two limits differ by 5.5e-7. The stated reference 0.2491860 ± 2.5e-7 lies between them and roughly covers both. Errors below about 3e-7 are not resolvable on drop64k until the gap is explained (a real difference between the sample-based and tet-boundary contact models, or `newton_mk` still pre-asymptotic at res 64). Against the trilinear limit, trilinear res 32 is 3.0e-7 off.
- **Equal accuracy on idle linbox03:**
  - **drop8k:** `newton_mk` 5–15x faster (at ~4e-5: trilinear res 16 522 ms, `newton_mk` res 32 36 ms; at ~2e-5: trilinear res 32 2,510 ms, `newton_mk` res 64 473 ms).
  - **drop64k:** at ~4–5e-6, trilinear res 8 557 ms against `newton_mk` res 64 788 ms: **trilinear 1.4x faster**. Trilinear res 16 (1.4e-6, 4.1 s) is beyond `newton_mk`'s finest level.
  - **bowl:** trilinear res 8 (8.3e-5, 303 ms) is more accurate than `newton_mk` res 64 (1.9e-4, 920 ms): **trilinear 3.0x faster** at better accuracy. Trilinear res 16 and 32 (4.8e-5, 2.2e-5) are at or inside the reference's ±4e-5: the bowl reference must be tightened before finer rows mean anything.
  - **gyroid (no reference):** at mutual errors ~5–7e-3, trilinear h = 1/16 (3,211 nodes) takes 14.2 s per step and `newton_mk` res 24 (8,212 nodes) 21 ms: **`newton_mk` ~700x faster**. Trilinear h = 1/32 (1.3e-3, 38.4 s) against `newton_mk` res 48 (5.0e-4, 120 ms): ~300x.
  - Zero penetrations in every row, by the dense audit.
- **Why the trilinear side is slow where it is.** Its time per step does not scale like its node count: at 125 nodes it is 90–255 ms per step against 5–8 ms for `newton_mk`. The trilinear path is the JAX reference with a host-side working-set QP (sparse LSQR multipliers, dense projector factors, per-round host↔device transfers); the profiles of iterations 164–166 show the host side dominating every contact pass. On the gyroid the contact sets are larger and the working set iterates more (Newton 624–1,111 against 360–457), so the host side dominates more. This is an implementation gap as much as a method gap; the megakernel side has no such host loop.

### P2 summary

- **Built** (all opt-in, under `src/diff_vbd/solver/implicit/`): surface quadrature samples on the SDF zero level set in material space; cubic penalty against plane and bowl SDFs with lagged friction as in `newton_mk`; the per-sample feasible-step rule (0.99 × exact time of impact, separation 1e-4 d̂) with guard points; a working-set QP direction with pruned least-squares multipliers and pseudo-inverse solves from the projector factors; the dense penetration audit at h/16. VBD and `newton_mk` unchanged; JAX reference kept; 19/19 tests.
- **Scenes:** bowl, drop1k, drop8k, drop64k and the sheet gyroid dropped on the plane, both solvers, idle linbox03. **The audit reports zero penetrations in every run.**
- **Accuracy per node:** the trilinear basis is ahead on every scene with a reference (drop8k about one level; drop64k: trilinear res 8 matches `newton_mk` res 64, three levels; bowl: trilinear res 8 is more accurate than `newton_mk` res 64). On the gyroid it is not: h = 1/16 with 3,211 nodes is comparable with `newton_mk` res 16–32 (2,782–15,447 nodes).
- **Speed at equal accuracy:** trilinear wins on drop64k (1.4x) and the bowl (3.0x), loses on drop8k (5–15x) and, by far, on the gyroid (~300–700x, against `newton_mk` res 64 since there is no reference).
- **Open items:**
  1. A gyroid reference with an uncertainty. Options: `newton_mk` at res 96 (needs the P1 tet mesher, whose `mesh-env` was not copied to linbox03 and lived on linbox02, which is to be avoided), or trilinear h = 1/64 (estimated many hours per run at the current host-side cost).
  2. The drop64k discrepancy between the two solvers' limits (5.5e-7), and a tighter bowl reference.
  3. The host-side cost of the trilinear contact pass, which decides the gyroid comparison more than the basis does.
- **Recommendation.** P2's requirements are met. Before P3 (deformable–deformable contact on gyroids), the user should decide whether to (a) continue to P3 with the JAX path as is, accepting that gyroid speed comparisons stay unfavourable until a CUDA path exists; (b) first spend iterations on the trilinear contact pass's host side (move the working-set QP onto the GPU, or replace LSQR and the dense projector), since the gyroid gap is mostly there; or (c) first build the gyroid reference (which needs the mesher set up on linbox03). This is a scope and resources decision, so the loop stops here.
- **Stop.** Per the directive's stop rule for decisions on scope or resources.

## Iteration 169 — user decision (b) + (c); CUDA toolchain on linbox03; the mesher on linbox03; res 96 and 128 launched (2026-12-15)

- **Decision (user, at the end-of-P2 stop):** "(b) and (c). (b) Should consist of the same relentless CUDA engineering that was involved in newton_mk." Recorded as the 2026-12-15 amendment in `directive.md`.
- **Question.** Can CUDA be built without linbox01, and can the P1 mesher run on linbox03?
- **CUDA toolchain on linbox03.**
  - linbox03 has no system toolkit (no `/usr/local/cuda*`, no `nvcc` on PATH). The JAX venv (`~/nedo-runs/suite/implicit/src/.venv`) already ships `nvidia-cuda-nvcc` 13.5.79 (with `cicc`, headers and `libcudart`) under `site-packages/nvidia/cu13`. That is the same CUDA major as jaxlib 0.12.1's plugin.
  - `python -m diff_vbd.solver.newton_mk.build --nvcc .../nvidia/cu13/bin/nvcc --out ~/nedo-runs/suite/implicit/mk_rebuild_test` built all 7 libraries (sources aea657a1ce4d2155, sm_89). The source hash equals the linbox01 build's manifest; only nvcc differs (13.0.88 → 13.5.79).
  - Check: `DIFF_VBD_NEWTON_MK_BUILD=.../mk_rebuild_test pytest -q -x tests/test_newton_mk.py` passed 20 tests and 8 subtests in 389.8 s on linbox03.
  - The timing tables keep using the linbox01-built `newton_mk_build` until a row is re-timed. New CUDA code for the trilinear path builds on linbox03 with this toolkit.
- **Mesher on linbox03 (for (c)).**
  - Fresh venv `~/nedo-runs/suite/implicit/mesh-env` (uv, Python 3.12) with numpy, scikit-image, pyvista, tetgen and wildmeshing from PyPI. `wm.tetwild` is present with the dict API that `p1/gyroid_mesh.py` uses.
  - The P1 meshes (16–96) were already in `p1/meshes` on linbox03. Res 96 has 439,458 nodes and 2,320,414 tets; it took 983 s of fTetWild on linbox02.
- **Launched (linbox03):**
  - `p2/run_gy96.sh`: `newton_mk` res 96 gyroid drop, the same scene as `t4_gyroid_mk`, writing `gy96_mk.jsonl`. GPU idle at start.
  - `p1/gyroid_mesh.py --delta 128` in mesh-env, on the CPU (12 cores; the script asks fTetWild for 16 threads). Log in `p1/mesh128.log`.
- **Next.** (c): read res 96 and extrapolate 48/64/96 if the sequence allows; run res 128 once meshed. (b): profile the trilinear gyroid step by phase and design the CUDA path (data layout of the sparse trilinear grid with piece duplication, fused quadrature kernels, contact on the GPU).

## Iteration 170 — (c) `newton_mk` res 96 on the gyroid drop; (b) where the trilinear gyroid time goes, and the CUDA plan (2026-12-15)

- **Questions.** (c) Does `newton_mk` res 96 settle the gyroid reference? (b) Which costs must a CUDA path remove, and in what order?
- **(c) Res 96** (`p2/run_gy96.sh`, linbox03, GPU idle at start; CPU shared with the res 128 meshing, so this is not a timing row). Output `p2/results/gy96_mk.jsonl`, log `gy96.log`.
  - 439,452 nodes, 2,320,213 tets (201 degenerate dropped); 456 Newton, 49,034 CG; 1.17 s per step; final COM 0.4824182; 0 penetrating; min gap 4.69e-7, which is the separation.
  - Maximum COM-trajectory difference from res 96:

    | kind | res | nodes | max \|ΔCOM\| vs `newton_mk` 96 | final COM |
    |---|---|---|---|---|
    | `newton_mk` | 16 | 2,782 | 1.18e-02 | 0.4854108 |
    | `newton_mk` | 24 | 8,212 | 6.93e-03 | 0.4827836 |
    | `newton_mk` | 32 | 15,447 | 7.08e-03 | 0.4841098 |
    | `newton_mk` | 48 | 60,237 | 1.98e-03 | 0.4831388 |
    | `newton_mk` | 64 | 104,672 | 1.75e-03 | 0.4833430 |
    | trilinear | 1/8 | 811 | 1.70e-02 | 0.4895082 |
    | trilinear | 1/16 | 3,211 | 8.69e-03 | 0.4851525 |
    | trilinear | 1/32 | 16,351 | 2.86e-03 | 0.4840332 |

  - **No reference yet.**
    - The `newton_mk` sequence is not monotone: 48 → 64 moves 5.0e-4, 64 → 96 moves 1.75e-3 (largest at step 52, in the rebound). The fTetWild meshes are not nested; the res 96 mesh has a minimum dihedral of 0.22° (P1 `meshes.jsonl`).
    - The trilinear trajectories are not in the asymptotic range either: per-step observed orders from 8/16/32 range from −1.7 to 2.5 (median 0.46).
    - An order-2 extrapolation of the trilinear runs differs from `newton_mk` 48, 64 and 96 by 1.59e-3, 1.45e-3 and 1.58e-3.
    - What can be said: **the solutions agree to about 2e-3 in this measure, and differences below ~2e-3 are not resolvable on this scene yet.** This does not change iteration 168's equal-accuracy comparison (at 5–9e-3 against res 96 too: trilinear 1/16 8.7e-3, `newton_mk` 24 6.9e-3).
  - Next for (c): res 128 (meshing under way). Also consider a smoother measure than the trajectory maximum (final COM, the rebound minimum, or the time average), whose differences may extrapolate. The maximum is dominated by the timing of the rebound.
- **(b) Where the trilinear gyroid time goes.** From the traced h = 1/32 run (`p2/results/gy32_pv_trace.log`, iteration 166 code; tracing adds overhead, about 67 s per step against 38.4 s untraced):
  - 1,104 Newton iterations over 60 steps, 1,046 of them with contact candidates; **5,780 working-set rounds** (5.2 per Newton iteration), **523,523 CG iterations** (474 per Newton iteration).
  - The time splits into:
    - projected PCG solves, 2,516 s, about 4.8 ms per CG iteration (JAX `while_loop` with the gather/scatter products and the projection, on linbox03's slow per-call path);
    - host LSQR multipliers, 1,358 s;
    - projector eigendecompositions, 443 s;
    - "rest" (line search, active set at the new iterate), 1,385 s.
  - Free flight costs about 0.3 s per Newton iteration for 2–30 CG iterations: per-call overhead, not arithmetic.
  - The size of the problem: 16,351 nodes, 608,000 quadrature points, 171,022 samples and 373,436 guards. `newton_mk` res 48 (60,237 nodes) takes 7.6 Newton iterations per step at up to 300 CG with its two-level preconditioner.
  - **Implication.** Removing the host round trips alone is not enough. 523k CG at even ~30 µs each is 16 s, or 0.26 s per step, still 2x `newton_mk` res 48. The CUDA path must also cut the CG count (a coarse correction) and the working-set rounds, as `newton_mk` did.
- **CUDA plan.** Stages, each measured against the JAX reference before the next:
  1. **Operator kernels.** Assembled 3x3 block-sparse Hessian on the trilinear node graph, fused per quadrature point: deformation gradient, law, PSD projection, then the 8x8 node blocks summed into rows. The graph is a 27-point stencil, with piece copies only linking nodes of the same piece. Also the energy and gradient kernel, and block-sparse PCG with block Jacobi. Check against the JAX hvp and gradient; time a free-flight step.
  2. **Contact on the GPU.** Samples against analytic colliders: penalty and lagged friction energy, gradient and 3x3 blocks, scattered by the sample's 8 basis weights. The feasible step is a min-reduction over samples and guards, with the exact sphere root.
  3. **Constraint handling without the host QP.** The working-set projector is the hard part: samples couple nodes, so `newton_mk`'s per-vertex normal projection does not carry over. Candidates, to be decided by measurement:
     - (i) the exact projector by a device-side iterative solve on AᵀA;
     - (ii) a stiff penalty on held samples inside the Hessian (β a aᵀ with the same sparsity as the contact blocks), with multipliers read off as λ = −β Aᵀd;
     - (iii) `newton_mk`'s rule (DAT truncation plus the stall exit), with a frame for the stop test.
     The equal-accuracy yardstick decides, not trajectory equivalence with the JAX path.
  4. **Coarse correction.** The trilinear grids nest exactly: prolongation is trilinear interpolation from the grid of 2h, per piece. So a Galerkin coarse operator, as in `newton_mk`'s `galerkin.cu`, needs no geometric search.
  5. **One persistent kernel per step,** as `step.cu`: no host round trip inside a step.
  - Code: `src/diff_vbd/solver/implicit/cuda/*.cu` and a `build.py` modelled on `newton_mk/build.py`, built on linbox03 with the venv nvcc 13.5 (iteration 169).
- **Next.** Stage 1: the operator kernels and their check against the JAX reference. Res 128: run `newton_mk` once meshed.

## Iteration 171 — (b) stage 1: the trilinear operator in CUDA (energy, gradient, assembled projected Hessian, block PCG), checked against JAX (2026-12-15)

- **Question.** Can the trilinear model's energy, gradient, projected Hessian and PCG run in CUDA at round-off agreement with the JAX reference, and how fast are they?
- **Change** (opt-in, new files; nothing existing changed):
  - `src/diff_vbd/solver/implicit/cuda/tri.cu`, with FFI handlers `TriAssemble`, `TriJacobi`, `TriMatvec` and `TriPcg`.
  - `src/diff_vbd/solver/implicit/gpu.py`: build/load, the device layout and `GpuOperator`. Build with `python -m diff_vbd.solver.implicit.gpu --nvcc …`; linbox03 directory `~/nedo-runs/suite/implicit/tri_build`, venv nvcc 13.5.
  - **Layout.** Points are grouped by element (a cell piece with 8 distinct nodes: the unique rows of `point_nodes`). The 3x3 block-sparse pattern is the union of the elements' 8x8 node blocks, with a slot table (E, 64). A contact sample's block has its element's pattern, so stage 2 adds no pattern.
  - **Hessian, two kernels.**
    - `point_kernel`, one thread per point: F, the stable Neo-Hookean C (9x9, row-major vec(F) as `jax.hessian`), the PSD projection, and w·C stored as its upper triangle (45 doubles, SoA).
    - `assemble_kernel`, one 352-thread block per element: phase A computes the point terms (energy, w·P, inertia and gravity terms), 32 points at a time; phase B has 324 threads, one per entry (i, m) of the 36 node pairs a ≤ b, summing the chunk, while 24 threads sum the gradient. Atomics go into the block-sparse rows, with the transposed entry for (b, a).
  - **Analytic PSD projection** (`project_snh`). F = U diag(s) Vᵀ from a Jacobi eigen-decomposition of FᵀF. C's eigenvectors are the six twist/flip matrices U (E_ij ∓ E_ji) Vᵀ/√2 and the span of U E_ii Vᵀ (Smith et al. 2018). Eigenvalues are taken as Rayleigh quotients, the 3x3 scaling block is diagonalised, and each negative eigenpair is subtracted from C. Registers only. A generic 9x9 Jacobi path stays behind a debug flag.
  - **PCG** (`pcg_kernel`): one cooperative kernel with the JAX loop's recurrences, block-Jacobi preconditioner, stop rules and breakdown guard. Three grid barriers per iteration.
- **Check** (`research/implicit-elastodynamics/cuda/check_stage1.py`, linbox03 GPU; P2 gyroid model with piece duplication). Two states: mild (2% compression, a twist, noise) and strong (25%, indefinite point Hessians). Output `cuda/results/stage1_v4.jsonl`.

  | h | state | points | elements | blocks | energy | gradient | H·v | Jacobi inv | PCG iters (1e-10) JAX/GPU | x rel |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 1/16 | mild | 662,784 | 1,760 | 59,939 | 3.2e-15 | 4.6e-15 | 2.9e-15 | 2.2e-15 | 383/384 | 8.2e-10 |
  | 1/16 | strong | | | | 5.9e-16 | 1.8e-15 | 2.6e-15 | 1.9e-15 | 383/384 | 2.1e-10 |
  | 1/32 | mild | 608,000 | 10,592 | 336,527 | 2.7e-15 | 8.6e-15 | 2.2e-15 | 2.1e-15 | 584/584 | 1.2e-10 |
  | 1/32 | strong | | | | 3.9e-16 | 1.1e-15 | 2.0e-15 | 1.8e-15 | 586/582 | 1.0e-9 |

  The x differences are what PCG's round-off sensitivity at 1e-10 gives; at rtol 1e-6 the iteration counts match to ±1.
- **Timings** (ms per call, JAX vs CUDA, same host and GPU; each includes linbox03's per-call floor of 2–4 ms, measured by a jitted `x + 1`):

  | h | Hessian data | energy | H·v | PCG to 1e-6 |
  |---|---|---|---|---|
  | 1/16 | 270 / 13.9 | 5.9 / 4.0 | 7.6 / 2.4 | 1,165 (211 it) / 9.5 (211 it) |
  | 1/32 | 245 / 13.7 | 6.2 / 2.6 | 6.6 / 3.5 | 1,345 (310 it) / 13.5 (311 it) |

  - PCG: about 45 µs per iteration against 5.5 ms, **~120x**.
  - Hessian: **~18x**, including the floor.
- **How the Hessian kernel got there** (h = 1/16, ms; debug flags in `cuda/time_assemble.py`):
  - one warp per element computing C inline: 74;
  - 352 threads per element: 96 (the inline 9x9 Cholesky test lived in local memory);
  - C in its own thread-per-point kernel: 45;
  - Cholesky test on C + 1e-12 × mean diagonal: no change. Stable Neo-Hookean has exact zero eigenvalues at rest and its twist eigenvalues are ±O(strain) near it, so about half the points are truly indefinite and went to Jacobi;
  - the analytic projection: **13.9**, at 2–3e-15 agreement with `eigh`.
- **Observation for the design.**
  - linbox03's per-call floor (2–4 ms for any jitted call) is larger than most kernels here. A host-driven Newton loop with ~10 device calls per iteration would spend ~30 ms per iteration on calls alone. Stage 5 (one persistent kernel per step) matters more on this host than it did for `newton_mk` on linbox02.
  - The h = 1/16 model has 663k quadrature points for 3,211 nodes (sub-cells of 1/64 in cut cells). Point count, not node count, sets the Hessian cost.
- **(c) status.** fTetWild at res 128 is past its split phase (14.5M vertices, 76M tets before optimisation) and has been in its first smoothing pass for over an hour on 10 cores.
- **Next.** Stage 2: contact samples and colliders on the GPU (energy, gradient and 3x3 blocks folded into the element slots; the feasible step as a min-reduction over samples and guards), checked against `contact.py`. Then a GPU Newton driver without the working set, to see where the per-step time goes before the constraint decision of stage 3.

## Iteration 172 — (b) stage 2: contact and the feasible step in CUDA; the hybrid `GpuProblem` reproduces JAX trajectories; host load from the meshing (2026-12-15)

- **Questions.** Do the contact terms and the feasible step run in CUDA at round-off agreement? With all device work on the kernels and `Problem`'s host logic unchanged, do the trajectories match the JAX reference, and what does the step cost?
- **Change** (`implicit/cuda/tri.cu`, `implicit/gpu.py`; opt-in, nothing existing changed):
  - `contact_kernel`, one thread per sample: cubic penalty and lagged smooth friction against plane and sphere colliders, with analytic gradient and 3x3 Hessian, PSD-clamped by `eig3`. The gradient is scattered by the sample's 8 basis values; the blocks B_a B_b H go into its element's slots. Samples are matched to elements by their node rows (every sample and guard sits in a model element).
  - `max_step_kernel`: `contact.max_step` (exact plane and sphere roots, the exclude rule for held pairs) as a warp-and-atomic min over samples and guards.
  - `pcgp_kernel`: `pcg_projected` with the dense projector Q (Tp x Rp, padded) applied in two grid phases; the real T and R are read on the device.
  - **No host synchronisation in any handler.** The first versions read scalars such as rtol and material parameters with a device-to-host copy and a stream sync; every kernel now reads them on the device.
  - `make_gpu_problem()` gives `GpuProblem(Problem)`: `Problem`'s Newton loop, line search, working-set rounds, multipliers and projector, unchanged on the host. Energy, gradient, Hessian and Jacobi, products, both PCGs and the feasible step run in `tri.cu`.
- **Stage 2 check** (`cuda/check_stage2.py`, linbox03; bodies lowered into the penalty zone at 0.4 d̂, a lagged slip around the friction transition; `cuda/results/stage2.jsonl`):

  | case | samples (with energy) | points with guards | energy | gradient | H·v | Jacobi inv | feasible step JAX / GPU (and with a random exclude mask) |
  |---|---|---|---|---|---|---|---|
  | gyroid 1/16 | 42,574 (549) | 134,878 | 0 | 2.8e-14 | 3.5e-15 | 2.6e-15 | 0.16996986 / identical (both) |
  | bowl 1/16 | 24,578 (5,221) | 72,222 | 0 | 8.2e-15 | 3.8e-15 | 4.3e-15 | 0 / 0 |
  | gyroid 1/32 | 171,022 (2,902) | 544,458 | 1.6e-16 | 4.6e-14 | 3.0e-15 | 2.5e-15 | 0.17018373 / identical (both) |

  - The bowl's feasible step along the test direction is 0, so this check exercises the sphere roots only weakly; the trajectory check below covers them.
  - The gradient differences of ~3e-14 come from the large contact terms (34% and 99.9% of the gradient norm).
- **Trajectory check** (`cuda/drop_gpu.py`: `contact_study.run_trilinear` with `GpuProblem`; bowl res 4, 60 steps, tol 1e-8). Run back to back with the JAX reference under the same host load (`cuda/run_bowl4_ab.sh`; `cuda/results/ab_jax.jsonl`, `ab_gpu.jsonl`, `ab.log`):

  | path | Newton | CG | stalled steps | s/step (median) | penetrating |
  |---|---|---|---|---|---|
  | JAX | 321 | 8,362 | 11 | 0.820 | 0 |
  | CUDA kernels + host logic | 315 | 8,152 | 8 | 0.700 | 0 |

  - Maximum COM-trajectory difference 3.8e-10 (solves at tol 1e-8). An earlier run (`gpu_smoke.jsonl`) matched the idle-host t4 JAX row to 2.1e-10, probes to 1.2e-10.
- **Host load.** Neither number is a timing. fTetWild at res 128 uses ~10 of the host's 12 cores (load 17–19). Under cProfile, even `isinstance` took ~240 µs per call. The t4 JAX row of the same scene took 0.255 s per step on the idle host. I reniced the mesher to 19 at 12:41.
  - The profile also shows 229 XLA compilations in 15 steps: the padded projector shapes change between working sets and each new shape recompiles. This holds for the JAX path too.
- **What this establishes.** The CUDA kernels are a drop-in for every device operation of the reference, with trajectories equal to round-off. At small sizes the step is dominated by the host logic (working set, multipliers, projector, per-call latency), which the kernels do not touch. The next stages must move that logic.
- **Stage 3 design question.** How should the working-set logic move to the device?
  - (a) Keep the exact algorithm, with dense device linear algebra on the touched subset (Gram eigendecomposition for the projector and the multipliers). Exact equivalence, but an O(t³) eigendecomposition per round, with t up to a few thousand.
  - (b) A primal-dual active-set (semismooth Newton) or augmented-Lagrangian treatment of the linearised contact constraints in the direction QP. The constraint term ρ a aᵀ has the element pattern, so it folds into the same blocks; multipliers come out of the iteration; no projector and no host. A different iteration converging to the same KKT point, judged by the equal-accuracy yardstick.
  - To be decided by a small study on the bowl and gyroid at low resolution: Newton counts, CG counts and accuracy against the exact working set.
- **Next.** The stage-3 study (prototype (b) in the hybrid driver first, since it needs only kernels that exist plus a constraint-block kernel). (c): res 128 meshing continues at nice 19.
- **(c) res 128 stopped** (12:58). fTetWild had been in its first smoothing pass since 10:46 with no log output, at 14.5M vertices and 76M tets (the res 96 mesh has 2.3M tets and took 983 s in all), using ~10 cores and 19 GB. It made every host-side timing on linbox03 meaningless, and res 96 already showed that the non-nested tet meshes do not converge monotonically on this scene. **The gyroid reference will instead come from a nested trilinear sequence 16/32/64**, run once the CUDA path makes h = 1/64 affordable (estimated at 7–8 h on the JAX path, iteration 160). The res 128 mesh can be retried later with a fixed thread count if a tet level is still wanted.

## Iteration 173 — (b) stage 3 study: relaxed contact directions fail on the bowl; the exact working set goes to the device (2026-12-15)

- **Question.** Can the working-set logic be replaced by a relaxed treatment of the linearised contact constraints that needs only element-pattern blocks? That is option (b) of iteration 172's design question, an augmented Lagrangian or a stiff penalty in the direction solve.
- **Change.** `cuda/al_problem.py`, research only: `AlProblem(GpuProblem)` overrides `_direction`. A new device kernel, `tri_cblocks` (`TriCblocks` in `tri.cu`), adds Σ w a aᵀ for listed constraint points into the element blocks. The package's JAX path and newton_mk are unchanged.
  - `al` mode: AL rounds act = μ + ρ(r − aᵀd) > 0, warm-started correction PCG, μ ← max(0, ·), and crossing adds.
  - `penalty` mode: β a aᵀ toward the target sep(1 + η), releases by the sign of the implied force, adds where the step crosses sep(1 + η/2).
- **Expectation.** Same KKT points as the exact working set, with similar Newton counts on bowl res 4.
- **Result** (linbox03, `drop_gpu.py --al --scene bowl --res 4`, tol 1e-8; `cuda/results/stage3_study.txt`). The reference (`GpuProblem`, exact working set) finishes all 60 steps (iteration 172). No relaxed variant does:

  | variant | outcome |
  |---|---|
  | AL, ρ = 100 × mean diag, loose CG | breaks at round 1: μ = 0, the direction is not a descent direction |
  | AL, ρ = 10×, warm starts, η = 1e-2 sep | CG-0 stalls |
  | AL, η = sep, inner rtol 1e-2 | held points leave the near band, μ is lost, not a descent direction |
  | AL, band (2 + η) sep | step 4, ratio 1.46e2: the active set flips between about 5 and 280, candidates grow from 3 to 552, g·d changes sign, 40 rounds without convergence |
  | penalty, β = 1e4 × mean diag | step 5, ratio 1.82e-4: stuck at a fixed point with 12 candidates, g·d = +1.2e-7, step 3e-5, 500 Newton iterations |
  | penalty, β = 1e3× | step 4, ratio 1.41 |
  | penalty, β = 1e2× | step 3, ratio 3.8e-4 |

  - In the penalty runs every solve converged within 40 CG iterations, so the failure is not a truncated solve. The relaxed direction is simply not a descent direction for the merit function the reference's line search and stop test use: its multipliers μ = β(r − aᵀd) are only approximate, and its targets conflict with the stationarity residual.
  - Making a relaxed formulation consistent would mean a new merit function, stop test and line search, which is a different solver. That falls outside "the same solver, faster".
- **Decision: option (a).** Keep the reference's algorithm, with its working set, pruned-LSQR multipliers, projector and crossing adds, and move its linear algebra to the device:
  - (i) The constraint Jacobian on the touched subset is sparse (each row has at most 8 nodes × 3), so the multiplier least-squares problem becomes CGLS on the device instead of scipy LSQR, with the same pruning rounds.
  - (ii) The projector's Gram matrix G = AᵀA (T × T, t up to a few thousand) gets a device Cholesky or eigendecomposition through cuSOLVER (jax.numpy.linalg on the GPU) instead of the host. The dense Q application exists already (`tri_pcgp`).
  - (iii) Pad T to powers of two, so the projector shapes stop recompiling (229 compilations in 15 steps, iteration 172).
  - Each piece is checked for equality against the JAX path, as in stages 1–2.
- **Next.** Stage 3(a): profile the host share of `GpuProblem` on bowl res 4 and gyroid 1/16 on the now idle host, then move the LSQR and the projector to the device in that order, checking that trajectories stay equal.

## Iteration 174 — (b) idle-host timings at h = 1/16; the working set's linear algebra on the device (stage 3(a)); the per-round host floor (2026-12-17)

- **Questions.**
  - What does the hybrid CUDA path gain over JAX on the gyroid at h = 1/16 on an idle host?
  - Does moving the working set's least squares and projector to the device change it?
  - Where does the rest of the step go?
- **Hosts.** linbox03, idle: load 0.1–0.2 before the runs and no other GPU user (41 MiB). The Mac's Tailscale was down from 2026-12-15 until today; the 2026-12-15 gyroid profile had finished but covered only free fall.
- **A/B, gyroid h = 1/16, 60 steps, tol 1e-8** (`cuda/run_gy16_ab.sh`; `cuda/results/gy16_gpu.jsonl`, `gy16_jax.jsonl`, `gy16_ab.out`). Bowl res 4 on the same idle host: JAX 0.192 s per step, GPU 0.186 s (`ab_jax_idle.jsonl`, `ab_gpu_idle.jsonl`).

  | path | Newton | CG | truncations | stalled | s/step (median) | total s | penetrating |
  |---|---|---|---|---|---|---|---|
  | JAX reference | 829 | 98,518 | 24 | 2 | 14.47 | 939.5 | 0 |
  | CUDA kernels, host working set | 841 | 100,789 | 31 | 2 | 2.50 | 178.1 | 0 |
  | CUDA kernels, device working set (below) | 835 | 101,657 | 33 | 0 | 2.53 | 203.8 | 0 |

  - The GPU paths are 5.7–5.8× faster than JAX per step.
  - Maximum trajectory differences: GPU (host working set) against JAX, COM 1.26e-7 and probes 5.0e-7; device working set against host working set, COM 6.6e-8 and probes 3.6e-7; device against JAX, COM 6.6e-8 and probes 2.5e-7. These are at the level the solve tolerance allows, with different iteration paths.
  - The load average reached 10.6 just after the GPU run; no other user's process showed in `ps`, so it came from the runs' own threads.
- **Change: stage 3(a)** in `gpu.py` (`GpuProblem`; `DIFF_VBD_IMPLICIT_DEVICE_WS=0` restores the host path):
  - Every Gram matrix is taken on the t touched degrees of freedom, G = A diag(w) Aᵀ (t × t), built by a scatter of the 24×24 outer products. The 1/32 landing traces (`p2/results`) show t_pad ≤ 2048 while the candidates reach 31k, and LSQR took 0.5–75 s per Newton pass there.
  - From one device `eigh`: the min-norm multipliers Aᵀ G⁺ g (LSQR's limit from a zero start), the projector basis (eigenvectors with w > 1e-12 w_max, largest first) and the min-norm solution of Aᵀd = r.
  - The pruning rounds run in one `lax.while_loop` with masks; shapes are padded to powers of two. The bounded and clipped fallbacks stay on the host as before.
  - Bowl res 4: 279 Newton against 307, COM difference 1.8e-10, probes 4.3e-11 (`ws_bowl4.jsonl`). The median step there is 0.40 s against 0.19 s: at 125 nodes, compiles and extra calls dominate.
- **Where the 2.5 s step goes** (trace, `gy16_trace_ws.log`):
  - A contact step does about 14–19 Newton iterations. Each runs 8–9 working-set rounds (adds and releases) of about 30 ms each, plus about 70 ms for the rest.
  - The rounds are tiny: 80–130 constraints, a 128 × 64 projector, 2–38 CG iterations (about 45 µs each). The projector takes 10–30 ms of each round, and the multiplier pruning about 20 ms.
- **The cause is the host round trip** (inline micro-benchmarks on idle linbox03, `latency_linbox03.txt`):
  - A trivial jitted call with a sync costs 0.55 ms.
  - Every device-to-host read costs 1.9–2.4 ms, whatever its size and even for an array that is already computed. Reading a scalar costs 4.5 ms in all.
  - Three outputs read separately take 4.7 ms; one `device_get` of the tuple takes 2.8 ms.
  - This is the "10× slower per GPU call" quirk recorded for linbox03. A round of the working set makes several such reads (rank, CG count, crossings, multipliers), so it costs about 30 ms for under 2 ms of GPU work.
  - Device `eigh`: 5.1 / 12.0 / 78.8 ms at n = 128 / 512 / 2048, against numpy 8.6 / 66 / 1,188 ms. Stage 3(a) is therefore what makes the 1/32 landing affordable (t_pad up to 2048), even though it does not show at 1/16.
- **What this establishes.** At h = 1/16 the step is bound by host round trips: 14 × 9 rounds per step at several 2 ms reads each, about 0.3 s per Newton iteration in all. The fix is the one stage 5 was planned for, pulled forward: the whole working-set direction (adds, releases, multipliers, projector, projected PCG) as one device loop with masks over a candidate pool fixed per Newton iteration, and one host read per Newton iteration.
- **Next.** Stage 3(b'): `_direction` as a device `lax.while_loop` over a padded candidate pool (the points within the add band at the start of the Newton iteration), the working set as a mask, the Gram and projector from masks, and the crossing test and ratio band on the device. Check it against the host rounds (equal working sets on bowl res 4), then time gyroid 1/16.

## Iteration 175 — (b) the working-set rounds as single device calls; small Gram factors on the host; gyroid h = 1/16 from 2.50 to 0.835 s per step (2026-12-17)

- **Question.** How much of the h = 1/16 gyroid step can be removed by cutting host round trips, keeping the reference's working-set algorithm unchanged?
- **Changes** (`gpu.py`, `GpuProblem`; all on idle linbox03; every run is gyroid h = 1/16, 60 steps, tol 1e-8, unless stated):
  1. **One device call per working-set round** (`ws_round`): projector factors, the particular solution A G⁺ r, `tri_pcgp`, the crossing test with its ratio band (same order as `np.argwhere`), and the release multipliers.
     - Input: one packed float64 upload. Output: d, plus one integer vector (CG count, add count, a fixed-capacity add list of 8192 that raises on overflow, and the keep mask), read once.
     - The set bookkeeping (adds, releases, `seen`) stays on the host, so the working sets are the reference's own.
  2. **Small Gram factors on the host.** For t_pad ≤ 256 (`DIFF_VBD_IMPLICIT_HOST_EIG_MAX`), `_host_factors` builds the dense A and runs numpy `eigh` on one thread (`OPENBLAS_NUM_THREADS=1` in the run scripts). The factors travel in the round's packed upload.
     - Micro-benchmarks on linbox03: device `eigh` 2.1 / 4.9 / 6.5 / 11.7 ms at n = 64 / 128 / 256 / 512; numpy on one thread 0.4 / 1.1 / 5.4 / 37 ms; device QR 1.3–5.2 ms, Cholesky 1.1–2.5 ms; a host-to-device upload 1.0–2.3 ms for 1e3–1e6 doubles.
     - The active set's pruning and KKT residual use the same host path for small t. The residual is taken from A diag(keep) Aᵀ on the candidates' touched rows: the same subspace as the reference's projector on the kept rows.
     - For larger t (the 1/32 landing) everything stays on the device, with one `device_get` per call.
  3. **A host copy of the free mask.** `_device_a` had read `self.free` from the device on every round. That cost a transfer and, in round 1, a wait behind the queued Hessian: host preparation 15.8 ms against 1.2 ms after the fix.
- **Results** (`cuda/results/gy16_ws2.jsonl`, `gy16_ws3.jsonl`, `gy16_ws4.jsonl`; trace `gy16_trace5.log`):

  | version | Newton | CG | stalled | s/step (median) | total s |
  |---|---|---|---|---|---|
  | JAX reference (iteration 174) | 829 | 98,518 | 2 | 14.47 | 939.5 |
  | CUDA kernels, host working set (174) | 841 | 100,789 | 2 | 2.50 | 178.1 |
  | + device least squares and projector (174) | 835 | 101,657 | 0 | 2.53 | 203.8 |
  | + one call per round (1) | 821 | 100,105 | 0 | 1.72 | 134.6 |
  | + small factors on the host (2) | 829 | 95,431 | 1 | 1.00 | 83.3 |
  | + host free mask (3) | 818 | 99,223 | — | **0.835** | 69.4 |

  - **Equivalence.** Against JAX, version (2) differs by COM 3.8e-8 and probes 4.0e-7 (solve tolerance 1e-8); (1) against the previous row by COM 4.0e-8. Bowl res 4: COM 1.8e-10 for (1) and 1.2e-10 for (2), against the host-round rows (`ws2_bowl4.jsonl`, `ws3_bowl4.jsonl`). All runs have 0 penetrating.
  - Bowl res 4 per step: (1) 0.27 s, (2) 0.126 s. On the idle host, JAX takes 0.192 s and the hybrid 0.186 s.
- **Where 0.835 s goes** (trace of version 3; 828 Newton iterations; 3.4 rounds per iteration):
  - Round 1: median 17 ms, of which the call is 15 ms. It waits on the Hessian assembly over 662,784 points.
  - Later rounds: median 7 ms (preparation 1.5 ms, call and read 5.3 ms).
  - Directions take 46.8 s in total. The rest (descent check, feasible step, Armijo energies, gradient, active set) takes 20.6 s, about 25 ms per iteration.
- **Against `newton_mk` at equal accuracy.** On the gyroid, trilinear h = 1/16 sits at mutual error ~7e-3 against `newton_mk` res 24 (5.6e-3 vs mk 64, 20.7 ms per step; iteration 168). That is now about 40× (it was ~700×). The floor of the current discretisation is the next obstacle:
  - Every Newton iteration assembles over 662,784 quadrature points (about 376 per element) and evaluates energies and gradients over them. That is roughly 10–15 ms per Hessian, so about 0.3–0.4 s per step even with zero host overhead.
  - This is the lever iteration 155 measured and named first: moment-fitted cut-cell quadrature with nonnegative weights, estimated at 10–50× fewer points, without touching the basis.
- **Decision.** Two tracks, in this order:
  - (i) **Quadrature compression.** Moment-fitted nonnegative weights per element, on a small point set per element, fitted to the brute-force octree quadrature's integrals of the trilinear-basis polynomial moments. It is judged by the equal-accuracy yardstick: the trajectory difference against the brute-force quadrature, set against the discretisation error.
  - (ii) **A persistent per-step device loop** (stage 5) for the remaining host round trips: about 3.4 rounds × 5 ms plus 25 ms per Newton iteration.
  - (i) comes first because it cuts the work, which (ii) cannot.
- **Next.** (i): measure the moment-fitting error on the gyroid h = 1/16 elements, energy and gradient at a strained state, for 8 / 27 / 64 points per element, against the brute-force rule.

## Iteration 176 — (b)/(i) moment-fitted quadrature compression: the trajectories keep their accuracy; the timing is blocked by host load (2026-12-17)

- **Question.** Can the brute-force octree quadrature (662,784 points at gyroid h = 1/16) be replaced by a compressed rule with far fewer points, without changing the solution beyond the discretisation error?
- **Change** (research code, `cuda/compress.py`; the package is unchanged):
  - Per element (a distinct `point_nodes` row), the candidates are the brute-force points with mass weight > 0, so they lie inside the material.
  - NNLS (`scipy.optimize.nnls`) fits nonnegative weights that reproduce the brute-force rule's integrals of every tensor Legendre polynomial of degree ≤ p in the cell coordinates. That is (p + 1)³ moments, so at most that many points (Carathéodory). Elastic and mass weights are fitted separately, and the element keeps the union of the supports. All moments are matched exactly (worst residual 0.0).
  - `drop_gpu.py --compress p` hands the compressed model to `GpuProblem` only. Surface samples, guards, COM and probes keep the brute-force model; COM and probes depend on the node displacements only.
- **Single-state check** (`cuda/check_compress.py`, linbox03; `cuda/results/compress.jsonl`). Brute force: 662,784 points, Hessian assembly 14.98 ms. States: "mild" (2% compression with a twist) and "strong" (25%).

  | p | points | Hessian ms | energy rel (mild / strong) | gradient rel | H·v rel | fit time s |
  |---|---|---|---|---|---|---|
  | 1 | 14,080 | 1.63 | 2.4e-2 / 2.1e-2 | 0.21 / 0.20 | 0.77 / 0.81 | 2.0 |
  | 2 | 47,520 | 2.17 | 2.1e-8 / 6.2e-8 | 2.1e-5 / 2.5e-4 | 9.7e-5 / 1.1e-3 | 5.3 |
  | 3 | 112,640 | 3.31 | 6.3e-10 / 8.4e-8 | 1.6e-8 / 2.4e-6 | 9.6e-8 / 1.2e-5 | 13.6 |

  - p = 1 (8 points per element) is under-integrated: the stiffness is wrong by ~80%. p ≥ 2 is accurate. The volume matches to 1e-15.
- **Trajectories** (gyroid h = 1/16, 60 steps, tol 1e-8; `gy16_cq2.jsonl`, `gy16_cq3.jsonl`, `inter_*.jsonl`). Maximum differences from the brute-force run `gy16_ws4`:

  | run | COM | probes |
  |---|---|---|
  | brute force, repeated (`inter_brute1`, `inter_brute2`) | 4.3e-8, 1.3e-7 | 3.1e-7, 8.1e-7 |
  | p = 3 | 1.4e-7 | 4.0e-7 |
  | p = 2 (three runs) | 4.1e-7 – 4.6e-7 | 2.8e-6 – 2.9e-6 |

  - Repeated brute-force runs are not bit-identical: the atomic assembly changes the rounding, and with it the Newton path. Their difference, ~1e-7 in COM, is the noise floor.
  - p = 3 sits at the noise floor. p = 2 is 3–4× above it, at ~5e-7. The h = 1/16 discretisation error is ~3e-3 to 9e-3 (iterations 168–170), four orders larger. **Both rules are equal in accuracy by the yardstick.** All runs have 0 penetrating.
- **Timing: not established.**
  - linbox03 was idle until ~18:35. Then other users' processes (an editor session and its language server, a `claude` process) raised the load to 4–6.
  - Under load, the same brute-force run took 2.01 and 1.54 s per step against 0.835 s idle, and p = 2 took 1.27, 1.19 and 1.63 s (`inter.out` records the load).
  - Newton counts vary between runs: brute force 818–836, p = 2 850–914, with 5–12 stalled steps against 0–3. Whether compression increases the stalls, or this is noise, needs more idle runs.
  - The parts that are reliable say the quadrature work drops 6.9× (Hessian 14.98 → 2.17 ms). The trace of p = 2 (`gy16_cq2_trace.log`): the first round of each direction, which carries the Hessian, takes a median 12.0 ms against 17.0 ms, but later rounds and the rest were slower than in the idle-host trace of iteration 175 (call 7.6 against 5.3 ms), consistent with the load.
- **Next.**
  - Repeat brute force against p = 2 and p = 3 on an idle host, three runs each, interleaved, reporting the medians. Check whether the stall count depends on the rule.
  - Meanwhile, start (ii): the persistent device step loop needs no idle host to build and check for equality.

## Iteration 177 — (b) idle-gated timings of compressed quadrature: no wall-clock gain at h = 1/16; fused reads; the device eigensolver question (2026-12-17)

- **Questions.**
  - Does moment-fitted quadrature (iteration 176) shorten the h = 1/16 gyroid step on an idle host?
  - Does fusing the Newton iteration's host reads help?
- **Changes** (`gpu.py`, `GpuProblem.solve`, a copy of `Problem.solve` with fewer reads):
  - The slope g·d, the feasible step and the first trial energy come back in one read (`_post_direction`), instead of g·d twice, then the step, then the energy.
  - ‖g‖ is no longer read before the active set; the initial ‖g‖ and energy are read together.
  - Bowl res 4: COM 3.8e-11 against the previous version (`ws5_bowl4.jsonl`), 0.076 s per step against 0.126 s (loaded host).
- **Method.** `cuda/run_gy16_idle3.sh` interleaves brute force, p = 2 and p = 3, three runs each, all on the same code. Each run starts only when the 5-minute load is below 1.5 and no other process holds the GPU. `idle3.out` records the load at every start and end; the starts were at load5 1.41–1.54.
- **Result** (gyroid h = 1/16, 60 steps, tol 1e-8; `cuda/results/idle3_*.jsonl`). Differences are against brute-force `gy16_ws4`:

  | rule | runs: s/step | median s/step | median total s | Newton | stalled | COM diff | probes diff |
  |---|---|---|---|---|---|---|---|
  | brute force (662,784 points) | 0.832, 0.668, 0.719 | 0.719 | 62.7 | 829–835 | 0–3 | 0.9–1.4e-7 | 3.6–7.1e-7 |
  | p = 2 (47,520) | 0.723, 0.690, 0.690 | 0.690 | 62.7 | 835–879 | 5–9 | 3.4–4.6e-7 | 2.9–3.0e-6 |
  | p = 3 (112,640) | 0.719, 0.633, 0.721 | 0.719 | 64.3 | 845–888 | 4–10 | 0.4–1.1e-7 | 2.3–5.2e-7 |

  - **No wall-clock gain from compression at h = 1/16.** The medians are within the run-to-run spread of 0.63–0.83 s.
  - The compressed rules take slightly more Newton iterations and more stalled steps: rounding-floor stops at ratios just above 1e-8. Both rules are equal in accuracy (iteration 176).
  - The 7× cheaper Hessian (15 → 2.2 ms) saves about 13 ms per Newton iteration. Against ~50 ms per iteration that is inside the noise, and the extra iterations take it back.
  - The fused reads changed nothing visible at this size either: brute force is 0.72 s median against 0.835 s in a single run in iteration 175, within the spread.
- **What bounds the hybrid.** About 14 Newton iterations per step and ~50 ms per iteration. Each iteration makes ~3.4 working-set rounds with one upload and one read each (~5 ms per round on linbox03), plus the active set, the post-direction read and the Hessian. The host round trip (~2 ms per transfer on this host, iteration 174) is paid ~8–10 times per iteration. The arithmetic per iteration is a few ms. Neither quadrature nor fusion can remove that floor; only removing the host from the iteration can.
- **The obstacle to a device-resident iteration: small dense eigendecompositions.** Each round's projector and multipliers come from the eigendecomposition of G = A Aᵀ on the touched degrees of freedom (n ≤ 256 at h = 1/16, ≤ 2048 at the 1/32 landing). Measured inside one jitted function, without the call floor (`cuda/eigh_bench.py`, 10 calls per function): default 1.5 / 3.9 / 5.7 ms at n = 64 / 128 / 256, QR 1.8 / 4.1 / 5.9 ms, Jacobi 6.0 / 14.6 / 46 ms. numpy on one thread takes 0.4 / 1.1 / 5.4 ms. A device loop built on these would be slower than today's host-factored rounds.
- **Decision for (b).** The persistent per-step device solver is the remaining lever, and it needs its own small symmetric eigensolver, or an eigensolver-free projector, as a CUDA kernel:
  - **Option 1:** a one-block cyclic-Jacobi or Householder-tridiagonal + QR kernel for n ≤ 256 in shared memory (n = 128 in float64 is 128 KB, so a two-level tiling or registers).
  - **Option 2:** remove the dense factorisation. Rank-revealing pivoted Cholesky of G gives an orthonormal basis of range(A) by triangular solves, with O(n² r) work in one block and no iteration.
  - Option 2 is simpler and deterministic: G is PSD with an exact rank, and the reference's cut of 1e-12 relative maps to a pivot cut.
  - The working-set logic (adds, ratio band, releases, the `seen` sets) then has to move to the device with fixed capacities. That is a CUDA port of `_direction` and `_active_set`, staged like stages 1–2 with equality checks against the host rounds.
- **Next.** Stage 5a: a pivoted-Cholesky projector kernel (`tri_pchol`) for G on the touched dofs, checked against `eigh` (same projector QQᵀ to 1e-12, same min-norm solutions) and timed at n = 64–2048.

## Iteration 178 — (b) stage 5: the device-resident Newton step (`gpu_device.py`, `tri_pchol`); compression now pays; the h = 1/64 p = 2 stall (2026-12-17)

- **Questions.**
  - Following the 2026-12-17 amendment, can the whole working-set Newton iteration run on the device and still reproduce the host rounds?
  - Once the host is out of the loop, what bounds the step?
  - (c) Why does the h = 1/64 gyroid with p = 2 fail at step 15?
- **Changes.** All opt-in, under `src/diff_vbd/solver/implicit/`. `GpuProblem` is unchanged as the reference.
  - **`cuda/tri.cu`, `tri_pchol`.** A rank-revealing pivoted Cholesky of the touched-dof Gram G = LLᵀ, cut at tol·max diag with tol 1e-12. Then the Cholesky of LᵀL = R̃R̃ᵀ, a triangular inverse and two gemms give Q = L R̃⁻ᵀ, an orthonormal basis of range(G), and W = Q R̃⁻¹. So the projector is QQᵀ and G⁺ = WWᵀ.
    - The work is done by one-block kernels: pchol, ltl, chol, trinv and gemm_r.
    - Per-kernel CUDA-event profiling is available through `DIFF_VBD_PCHOL_PROFILE`.
    - All nine FFI handlers now carry `kCmdBufferCompatible`. The basis-pair tables moved from a first-call `cudaMemcpyToSymbol` to `__constant__` initialisers.
  - **`gpu_device.py`, `DeviceProblem(GpuProblem)`.**
    - Stage 5a: the round's direction (`direction`) runs as one `lax.while_loop` over working-set rounds. That covers the projector, the projected PCG, the crossing, adds and releases, and order-independent splitmix64 hashes for the reference's `seen` sets. Its overflow falls back to the host rounds.
    - Stage 5b: `newton_step` runs the whole Newton loop in one jit with fixed capacities. That covers the Hessian, the direction with its targets=False redo, the feasible step, Armijo with the rounding branch, the gradient, the pruned active set (`active_set`) and the ratio and stall logic. Flags 1 and 3 report an active-set or direction overflow: the solve retries from u0 with doubled capacities. Flag 2 (pruning not settled) falls back to `GpuProblem.solve`. After each solve the capacities adapt to pow2(1.5 × used + 32). `DIFF_VBD_IMPLICIT_DEVICE_STEP=0` turns the step off.
  - Research: `cuda/check_pchol.py` and `drop_gpu.py --device`. The env `DIFF_VBD_JAX_PROFILE=first,last,dir` traces a range of solves with `jax.profiler`.
- **Checks.**
  - **`tri_pchol` against `eigh`** (`results/pchol.jsonl`, synthetic contact Grams, t = 64–1024): ranks agree in every case. Orthogonality is ≤ 7e-15, the projector differs by ≤ 7.2e-12, and G⁺ by ≤ 7.1e-11 relative.
  - **Bowl res 4, COM against `ws5_bowl4`:** stage 5a with eigh 8.4e-11 (`dev_bowl4`), with pchol 8.3e-11 (`devp_bowl4`); stage 5b 8.3e-11 (`step_bowl4`). The noise floor is about 1e-10.
  - **Gyroid h = 1/16, 60 steps, tol 1e-8, against brute-force `gy16_ws4`.** The noise floor between repeated brute-force runs is about 1e-7 for COM.
    - Stage 5b: COM 3.1e-8 and probes 1.9e-7 (`step_gy16`). The other builds land at COM 7.3e-8 to 1.8e-7 (base, cb and dc0 in the table below).
    - All runs have 0 penetrating samples.
- **Where the time goes**, after the host left the loop.
  - The first profile (`DIFF_VBD_JAX_PROFILE`, solves 30–33) showed the GPU only 35–48% busy, over 5,700–7,500 kernels per solve. But it overlapped the h = 1/64 trace run on the same GPU.
  - XLA command buffers (`--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL,CONDITIONAL,WHILE`) capture the whole `newton_step`: one `cuGraphLaunch` per solve. Yet step times stayed the same. Over the last 20 steps, without and with command buffers (`gy16_base` and `gy16_cb`, idle GPU): 0.17–0.52 s, steady around 0.2 s in both. Median over 60 steps: 0.359 against 0.377 s. So launch overhead does not bound the step, and command buffers stay off.
  - On an idle GPU (profile of solves 40–43) the GPU is 88% busy: 225–515 ms of kernels per solve.

    | kernel | per call | share of GPU time |
    |---|---|---|
    | `assemble_kernel` with Hessian | 6.5 ms | ~45% (with `point_kernel`) |
    | `point_kernel` (the Hessian's projected C) | 5.2 ms | |
    | `assemble_kernel`, energy only | 0.57 ms | ~20% |
    | `assemble_kernel`, gradient | 0.98 ms | |
    | `pcgp_kernel` | 1.7 ms | 16% |
    | `tri_pchol` (pchol + chol + trinv) | 0.6 ms | 15% |

    Across the whole h = 1/16 run, `tri_pchol` made 6,749 calls with 7.2 s of GPU time out of 95.6 s in solves (`prof_step_gy16.log.gz`). It is not the bottleneck at this size; it matters only in the T = 2048 landing steps (28–57 ms per call at r = 175–275).
  - **The step is now bound by quadrature arithmetic**, which is exactly what compression removes. The verdict of iteration 177 reverses.
- **Result: device step × compressed quadrature** (`cuda/run_devc.sh`; gyroid h = 1/16; idle linbox03 GPU; same code; `results/gy16_dc{0,3,2}.jsonl`):

  | run | quadrature points | median s/step | steady s/step (median of steps 31–60) | total s (60 steps, incl. compiles) | Newton | stalled | COM diff | probes diff |
  |---|---|---|---|---|---|---|---|---|
  | dc0: device, brute force | 662,784 | 0.383 | 0.243 | 52.4 | 831 | 1 | 1.8e-7 | 8.7e-7 |
  | dc3: device, p = 3 | 112,640 | 0.228 | 0.141 | 43.6 | 838 | 4 | 7.4e-8 | 5.2e-7 |
  | dc2: device, p = 2 | 47,520 | 0.221 | 0.134 | 38.7 | 872 | 6 | 3.7e-7 | 2.7e-6 |
  | hybrid `GpuProblem`, brute force (iteration 177) | 662,784 | 0.719 | — | 62.7 | 829–835 | 0–3 | 0.9–1.4e-7 | 3.6–7.1e-7 |

  - **p = 3 on the device step is at the noise floor and 3.2× faster per step than the hybrid** (median 0.228 against 0.719 s; one run each, idle GPU).
  - Against the JAX reference at h = 1/16 (14.47 s per step, iteration 174), that is 63×. p = 2 adds little more speed and is 3–4× above the noise floor, so p = 3 is the rule to carry forward.
  - The medians include the overflow retries and recompiles of the first steps. The steady state shows the arithmetic floor.
- **(c) The h = 1/64 p = 2 failure** (`results/gy64_cq2_trace.log.gz`; the hybrid `GpuProblem`).
  - Step 15 converges normally to ratio ~3e-2 by iteration 10. From there the energy stays at −101.7821 to 7 digits for 490 iterations, and the slope falls to ~2.5e-10.
  - The step alternates between 1 and 9.8e-4. The direction holds 693–698 constraints while the active set keeps 668, out of 876 near.
  - The working-set QP has converged (no descent left), but the KKT residual of the pruned active set stays at 3.0e-2. The direction's held set and the active set's min-norm multipliers disagree on about 25 constraints. This looks like a degenerate or cycling working set rather than a solver accuracy problem.
  - Whether compression causes it is open. The brute-force h = 1/64 run (`ref_gy64`) ran out of GPU memory at start-up while another job held the GPU; the retry in `run_devc.sh` (21:00) failed because that script did not set `DIFF_VBD_IMPLICIT_CUDA_BUILD`. The run is relaunched as `cuda/run_b64.sh` (21:03, installed tree, `tri_build`, no preallocation).
- **Next.**
  - (c) Read the brute-force h = 1/64 outcome. If it also stalls at step 15, the reference algorithm has a degenerate case: compare the held and kept sets at the stall and test a release of held constraints whose min-norm multiplier is ≤ 0.
  - (b) Make p = 3 the default rule for the device step's quadrature in the timing runs. Cut the Hessian cost further: `point_kernel` and the Hessian assemble are 11.7 ms per Newton iteration at brute force. Then time `newton_mk` at equal accuracy on the gyroid at h = 1/16 and 1/32, against the stated reference (brute-force h = 1/32, `ref_gy32`).

## Iteration 179 — (c) the h = 1/64 stall is a cycling working set, not compression; anti-cycling release; (b) a `tri_pchol` speed-up that failed (2026-12-17)

- **Questions.**
  - (c) Is the h = 1/64 gyroid failure caused by p = 2 compression or by the working-set algorithm? If by the algorithm, what fixes it?
  - (b) Can the serial `tri_pchol` kernels be made faster?
- **(b) `tri_pchol`: two variants, both slower, both reverted** (`results/chk_slanes.log`, `results/chk4.log`; `cuda/check_pchol.py` with `DIFF_VBD_PCHOL_PROFILE=1`, idle linbox03).
  - **(i) Several lanes per row in the pivot loop:** S = 2–16 lanes share a row, with a row-major copy of L so their loads coalesce. It is slower at every size, and slower the larger S gets. At T = 64, r = 21: S = 1 0.080 ms, S = 16 0.564 ms. At T = 256, r = 85: S = 1 0.683 ms, S = 16 3.885 ms, against 0.538 ms for the original kernel. The pivot loop is bound by latency, not throughput.
  - **(ii) A fused small-rank kernel:** R̃ in shared memory plus per-row substitution for Q and W. At T = 256, r = 85 it took 0.68 ms against 0.50 ms for chol + trinv.
  - Kept: only the coalesced read of row p of G, which is symmetric. Correctness against eigh is unchanged: ranks agree, the projector differs by ≤ 7.2e-12 and G⁺ by ≤ 7.1e-11. The original timings returned: T = 256, r = 85 pchol 0.538, chol 0.342, trinv 0.159 ms.
  - With p = 3 compression `tri_pchol` is ~25% of GPU time in the device step (profile on a shared GPU), so it is still worth a better design, but not these two.
- **(c) Compression is not the cause.**
  - The brute-force h = 1/64 run, hybrid `GpuProblem` (`cuda/run_b64.sh`, `results/ref_gy64_fail17.log.gz`), fails at step 17 with ratio 6.11e-2.
  - The pattern is the one seen with p = 2 at step 15 (iteration 178). From Newton iteration 16 on, every step is full length, the slope falls from 1e-7 to 4e-20, and the energy is fixed at −99.19387. The ratio stays at 6.11e-2. The direction holds 380–386 points while the active set keeps 374 of 470 near.
  - A rerun with an active-set dump (`cuda/dump_active.py`) failed at step 15 instead, ratio 2.77e-2. So the failing step is not reproducible across runs: floating-point summation order differs between runs.
- **(c) The refuted hypothesis: the multipliers of a degenerate set.** On the dumped stall state (`cuda/analyse_active.py`, `results/analyse64.txt`):

  | quantity | value |
  |---|---|
  | near points | 932 |
  | kept points | 773 |
  | touched dofs | 1,614 |
  | rank(A_near) | 172 |
  | rank(A_keep) | 160 |
  | reference residual / ‖g‖ | 4.16e-2 |
  | exact NNLS residual over the near set / ‖g‖ | 4.07e-2 |

  - The constraint set is extremely degenerate (932 points, rank 172). But the residual is genuine: no nonnegative multipliers fit, so the pruned min-norm rule is not what keeps the ratio up.
  - By Farkas' lemma a descent direction exists that keeps every near point's linearised gap from decreasing. The working-set direction fails to find it.
  - The traces show why: within one direction the set cycles. In the p = 2 trace the set goes 674 → 687 → 688, releases to 681, adds to 683, releases to 669, then +15 … until the round cap. Points released for a negative min-norm multiplier are crossed and re-added by the next round.
- **(c) Release rules tried** (opt-in `DIFF_VBD_IMPLICIT_RELEASE` in `gpu.py`, hybrid `GpuProblem._direction` only; default `minnorm` is the reference).
  - **`nnls`:** keep the support of the nonnegative least-squares multipliers of H d + g on the held set (Lawson-Hanson, host, dense).
    - Bowl res 4: COM 8.8e-11 against `ws5_bowl4`.
    - Gyroid h = 1/16 now **stalls at step 13** (ratio 6.01e-3, held 64 against kept 140; `results/nnls_gyroid16.log.gz`). Rejected.
  - **`noreturn`:** min-norm release as in the reference, but a point released and then re-added within the same direction is not released again (a Bland-style anti-cycling rule).
    - Gyroid h = 1/16: COM 1.57e-6 and probes 4.5e-7 against `gy16_ws4`. 827 Newton iterations against 818; 1 stalled step against 0; 0 penetrating (`results/noret_gyroid16.jsonl`). The difference is above the run-to-run floor (~1e-7), so bounces happen at h = 1/16 too, but it is three orders below the discretisation error (3e-3 to 9e-3).
    - Gyroid h = 1/64: **steps 15, 16 and 17 converge** (38, 16 and 19 Newton iterations; ratios 8.3e-9, 6.1e-9, 2.2e-9; `cuda/run_noret.sh`).
    - **But step 29 fails, with ratio 9.78e-3** (`results/noret_gyroid64_fail29.log.gz`).
      - The energy is fixed at −105.7783 from Newton iteration 5, and the slope falls to ~2e-26 by iteration 59. The ratio stays at 9.78e-3 for 495 iterations.
      - Each direction now ends after 6 rounds instead of cycling to the cap. But every Newton iteration replays the same rounds: kept 1169 → +10 (2 with targets) → release to 1169–1170 → +4 to 7 → release → +4. So the solve sits at a fixed point with d ≈ 0.
      - The rule moves the failure from step 15–17 to step 29; it does not remove it.
      - Steps 27 and 28 converged but report a minimum sample gap of −3.55e-5 and −3.65e-5, against about +5e-7 in the other steps. Samples penetrated just before the failure; that has to be resolved before the rule is used anywhere.
- **Conclusion for (c).** The working-set direction of the reference algorithm (`Problem._direction`; `GpuProblem` and `DeviceProblem` reproduce it) has a robustness defect on the gyroid at h = 1/64. Its contact sets are larger and far more degenerate than at h ≤ 1/32 (rank 172 for 932 points). Three release rules either fail at h = 1/16 (`nnls`) or fail later at h = 1/64 (`minnorm`, `noreturn`). The failing step varies between runs (15, 17 and 29 across four runs), because floating-point summation order changes the path.
- **What a fix would take.** Not another release heuristic, but a QP subsolver that is correct for degenerate sets. Candidates:
  - the dual bound-constrained QP in λ ≥ 0 with H⁻¹ applied by PCG;
  - a primal active-set method with a proper degeneracy treatment (lexicographic or perturbed right-hand sides);
  - an interior or barrier treatment of the near set.
  Each changes the reference algorithm that every equality baseline since iteration 155 rests on.
- **Decision needed (a scope decision, so the loop stops).** For (c):
  - (1) Take brute-force h = 1/32 (`ref_gy32.jsonl`) as the gyroid reference, with an uncertainty estimated from the 1/16 → 1/32 difference (two levels, assumed order).
  - (2) Open a solver-robustness track: a degenerate-safe QP subsolver in the reference, then redo the equality baselines, and then the 1/64 reference.
  - The (b) speed work does not depend on this choice, apart from the reference's uncertainty in the equal-accuracy comparison with `newton_mk`.
- **Next.** Wait for the user's decision on (c). The opt-in `DIFF_VBD_IMPLICIT_RELEASE` rules stay in `gpu.py` as research switches; the default is the reference rule.

## Iteration 180 — (c) solver-robustness track: a degenerate-safe direction QP in the reference (2026-12-17)

- **Question.** The user opened the solver-robustness track (2026-12-17 amendment). Can the working-set direction be made correct for degenerate, linearly dependent contact sets without changing the trajectories that converge today?
- **Change (reference first: `newton.py`; mirrored in `gpu.py`, `gpu_device.py`).**
  - **`Problem._direction_qp`:** a primal active-set QP (Nocedal & Wright, Algorithm 16.3) for min ½dᵀHd + gᵀd subject to aₛᵀd ≥ 0 on the near points (gap < 2 × separation). That is the problem `_direction(targets=False)` addresses. It starts from the feasible point d = 0.
    - The working set W stays linearly independent. A point joins only if its column keeps a fraction `QP_INDEP = 1e-4` of its norm after Gram-Schmidt projection off span(A_W). So the multipliers λ = A_W⁺(Hd + g) are unique.
    - **Each iteration:**
      - The equality QP on W is solved by projected PCG, at a tolerance of at most 1e-4. The solve is skipped when ‖Pb‖² ≤ 1e-20‖b‖², where the projected residual is rounding.
      - A ratio test over the points outside W follows. Blocking needs aᵀp < −`QP_BLOCK` |a||p|, with `QP_BLOCK` = 1e-6. Blockers that the cut calls dependent are skipped and the test is repeated. The earliest independent blockers join W.
      - After a full step the most negative multiplier (scaled by its column norm, threshold −1e-6‖g‖) leaves W. Once a working set repeats, the negative point of smallest index leaves instead (Bland's rule).
    - At most `QP_MAX_ITER` = 400 iterations. Far points are left to the feasible step.
  - **`Problem._active_set_robust`:** the KKT residual and the kept points come from exact NNLS on the near points, because pruned min-norm multipliers can drop a point that a degenerate set needs.
  - **The switch (`ROBUST`, on by default; `DIFF_VBD_IMPLICIT_ROBUST=0` turns it off).** A solve changes to `_direction_qp` and `_active_set_robust` for its remaining iterations when all of these hold:
    - `ROBUST_AFTER` = 5 Newton iterations have not halved the ratio;
    - the ratio is above `stall_ratio`;
    - the direction's slope is negligible: |g·d| < `ROBUST_SLOPE` × max(|e|, 1), with `ROBUST_SLOPE` = 1e-9.

    This is the signature of the degenerate stall (iteration 179): full steps, the energy flat, the slope falling to 1e-20. A truncation-limited landing does not match it.
  - **Mirrors.** `GpuProblem.solve` (hybrid) has the same switch. `DeviceProblem`'s `newton_step` exits with a new flag 4 on the same test, and the host solves that step again with `GpuProblem.solve`.
- **Development notes** (the failures that shaped the parameters).
  - **First trigger (3 iterations, no slope test).** It switched 13 times on the gyroid at h = 1/16 and 2 times on the bowl, during landings at ratio ~1. The h = 1/16 run then failed at step 22, with projected PCG at the 10,000 cap (tolerance 1e-6).
  - **Independence cut of 1e-8 with blocking at 1e-12 (h = 1/64).**
    - Nearly dependent points blocked the step at α = 0 but could not join W. The step stayed at exactly zero (g·d = 0), and the multipliers reached −3.6e5‖g‖.
    - That gave the current cut (1e-4), the matching blocking threshold (1e-6) and the skip-and-repeat ratio test.
  - **Projected solves with b in range(A_W).** These ran to the 10,000 cap at |p| ~ 1e-14, hence the ‖Pb‖ test.
  - **The test file.** `tests/test_implicit.py` failed one float64 check when run outside the repo's `tests/` folder, without its x64 conftest. With `JAX_ENABLE_X64=1`: **19 passed** (linbox03, CPU).
- **Checks: the existing trajectories are unchanged** (switch on, zero switches in all three runs; `results/rob_*.jsonl`):

  | run | against | COM diff | probes diff | Newton (now vs before) | stalled (now vs before) | penetrating |
  |---|---|---|---|---|---|---|
  | bowl res 4, hybrid | `ws5_bowl4` | 8.0e-11 | 5.8e-12 | 295 vs 291 | 6 vs 4 | 0 |
  | gyroid h = 1/16, hybrid | `gy16_ws4` | 7.6e-8 | 2.1e-7 | 817 vs 818 | 1 vs 0 | 0 |
  | gyroid h = 1/16, device | `gy16_ws4` | 1.3e-7 | 6.0e-7 | 840 vs 818 | 2 vs 0 | 0 |

  All are at the run-to-run floor: ~1e-10 on the bowl, ~1e-7 on the gyroid.
- **Check: the QP itself, forced on** (gyroid h = 1/16 with `ROBUST_AFTER=3` and `ROBUST_SLOPE=1e30`, so it switches whenever 3 iterations do not halve the ratio; `results/rob_stress16.log.gz`).
  - 23 switches; all 60 steps converge, worst ratio 1.5e-8.
  - COM 6.7e-8 and probes 1.0e-6 against `gy16_ws4`; 893 Newton iterations; 0 penetrating; Bland's rule never needed.
  - It is slow while active: 296 s in all against ~50 s, with 76 projected solves still at the CG cap. That only matters in the degenerate stalls the switch targets.
- **Change, second part: the dual direction (`Problem._direction_dual`), which replaces `_direction_qp` as the robust direction.**
  - **Why.** At h = 1/64 the primal QP cycled through ~400 add/drop iterations per direction on the degenerate near sets (900+ points, rank ~170). It never finished a direction.
  - **Method.** It solves the same QP through its dual, on an orthonormal basis of the constraint space:
    - Q is an orthonormal basis of range(A_near), from an SVD with cut 1e-10; G = QᵀA.
    - Z = H⁻¹Q (r PCG solves); C = QᵀZ = LLᵀ (Cholesky); w = Qᵀ(H⁻¹g).
    - NNLS: min ‖LᵀGλ − L⁻¹w‖ subject to λ ≥ 0 (`scipy.optimize.nnls`).
    - Direction: d = ZGλ − H⁻¹g.

    This has a finite solution for any rank deficiency, with no working set and so no cycling.
  - **Cost.** About r + 1 PCG solves per direction. If r > `QP_DUAL_MAX` (1024) it falls back to `_direction_qp`.
  - **Held points.** A near point is held when λ > 1e-12 max λ, or when aᵀd ≥ −1e-6 |a| ‖H⁻¹g‖, i.e. it is satisfied to within the solve accuracy. Without the second clause, points at aᵀd ≈ −2.7e-9 |a| cut the line search to α ~ 1e-9. A tolerance relative to |d| failed at step 0.
  - **Solve tolerance.** The PCG tolerance inside the dual is at most 1e-10. At 1e-6 the forced run converged quickly, then sat on a KKT-ratio floor of 1.45e-6 and failed step 6 at 1.42e-6.
  - The switch test, the mirrors and the device flag 4 are unchanged. Only the direction behind them is new. `gpu.py` (hybrid) calls `_direction_dual` through the inherited method.
- **Check: the dual, forced on** (gyroid h = 1/16, `ROBUST_AFTER=3`, `ROBUST_SLOPE=1e30`; linbox03, `run_robust2.sh`; `results/rob_stress16_dual.log.gz`, `results/rob_stress16_dual.jsonl`):
  - 20 switches, 262 dual directions. All 60 steps converge, worst ratio 2.3e-8. One step (36) ends on the stall rule, at ratio 2.3e-8.
  - Against `gy16_ws4`: COM 1.0e-7, probes 1.1e-6, at the run-to-run floor. 886 Newton iterations (818 before); 0 penetrating; 284 s in all.
  - The baseline checks above were not rerun after the dual change. With the default switch none of those runs switched, and the code before the switch is unchanged.
- **Result: the h = 1/64 gyroid now completes** (hybrid `GpuProblem`, brute-force quadrature, default switch; linbox03; `results/rob_gyroid64.log.gz`, `results/rob_gyroid64.jsonl`). The old algorithm failed between steps 15 and 29 (iterations 178–179).
  - 89,875 nodes, 541,696 points, 685,870 contact samples, 1,461,840 guards.
  - 60/60 steps, worst ratio 4.4e-8. 1,520 Newton iterations; 3.49 M CG; 351 truncations; 6 steps end on the stall rule (all below 1e-7). Median 18.2 s per step, 2,505 s in all.
  - **Two switches.**
    - Step 16 at iteration 18 (ratio 4.08e-2): 634 near points, rank 143, all in the support. aᵀd/|a| ≥ −2e-13, and g·d falls −7.9e-4 → −8.4e-6 → −8.3e-9. The step converged to 1.2e-10 in 24 iterations, taking 398 s.
    - Step 26 at iteration 81 (ratio 6.16e-5): the old direction had crawled for ~60 iterations with full steps, the ratio flat and the slope halving each iteration. The switch waits for |g·d| < 1e-9 |e|. That step took 84 iterations and 342 s.

    Each dual direction costs ~120–160 k CG at rtol 1e-10. Both steps together are 740 s of the 2,505 s.
  - **Dense audit (δ = h/16, 11.0 M samples).** One sample is inside a collider at each of steps 27–32: −3.55e-5, then −3.65e-5 five times. That is 0.8 % of d_hat (4.69e-3). The solver's own samples (δ = h/4) keep positive gaps, and steps 33–59 audit clean. The iteration-179 `noreturn` run, with a different release rule, showed the same values at steps 27–28. So this is the h/4 contact sampling or the guards missing a feature at this resolution, not the direction. Not yet located.
- **Result: the nested 16/32/64 gyroid series** (`gy16_ws4`, `ref_gy32`, `rob_gyroid64`; same scene, same algorithm up to the switch):

  | quantity | ‖32 − 16‖ | ‖64 − 32‖ | observed order | max \|64 − 32\| | max \|Richardson − 64\| |
  |---|---|---|---|---|---|
  | COM (60 steps) | 2.94e-2 | 1.70e-2 | 0.79 | 3.38e-3 | 4.63e-3 |
  | final probes (2,000) | 1.84e-1 | 1.83e-1 | 0.01 | 1.32e-2 | — |

  - Early on the series converges. COM differences at steps 5, 10, 15 are 64−32 = −6.2e-5, −2.1e-3, −3.2e-3 against 32−16 = −1.2e-4, −4.1e-3, −5.5e-3, i.e. roughly halving.
  - After step ~30 it does not. At step 35: −1.4e-3 vs −1.3e-3; at step 55: −2.9e-3 vs −2.8e-3. The final probe field changes as much from 32 to 64 as from 16 to 32: rms ~4e-3, max 1.3e-2, on a probe range of 0.15.
  - **Reading.** The late-time gyroid trajectory is not resolved by h = 1/64. The contact sequence on the lattice (stick/slip, which struts touch) changes with resolution. A converged reference for the full 60 steps needs a finer h or a different yardstick:
    - At the observed COM order (0.8), h = 1/128 would bring the COM uncertainty to ~3e-3, at roughly 8× the nodes and 8–16× the 2,500 s.
    - The probes show no order to extrapolate.
- **Next step.** Whether to spend on h = 1/128 or redefine the gyroid yardstick (an early window such as steps 0–20, or COM only) is a scope and resource decision. The loop stops here for it. The step-27 audit point is open; (b) speed work is unaffected.

## Iteration 181 — (c) the gyroid yardstick over steps 0–20, with its uncertainty; (b) equal-accuracy timing in the window, three device-path bugs at h = 1/32, compile cost (2026-12-18)

- **Questions.**
  - (c) The user redefined the gyroid yardstick to steps 0–20 (2026-12-18 amendment). What is the h = 1/64 reference over that window, and how uncertain is it?
  - (b) At equal accuracy in that window, where does the trilinear device path stand against `newton_mk`?
- **Change.**
  - `p2/contact_study.py`: `DIFF_VBD_STUDY_STEPS` (default 60) sets the number of steps, and the rows record `steps`. With 21 the run covers steps 0–20, so the probe field is taken at step 20.
  - `gpu_device.py`:
    - `TCAP_MAX` = 8192 (`DIFF_VBD_IMPLICIT_TCAP_MAX`). Neither a step nor a direction grows the dense factor size past it; a step that needs more is solved on the host.
    - On overflow the capacities grow to max(2×, the measured need), not just 2×.
    - After a step they shrink only when the need falls to a quarter.
    - Fixed the unpack of the direction's `info` in `DeviceProblem._direction`, which has 7 entries since stage 5.
  - `cuda/tri.cu` (`tri_pchol`): the dynamic shared-memory limit is set once, to the opt-in maximum minus the kernel's static shared arrays. Requests above it return a clear error.
- **(c) The reference over steps 0–20** (linbox03; `run_win21.sh`; hybrid `GpuProblem`, brute force, default switch; `results/win21_gy{16,32,64}.jsonl`, `win21_gy64.log.gz`):
  - Each windowed run repeats the first 21 steps of the 60-step run (`gy16_ws4`, `ref_gy32`, `rob_gyroid64`): COM to 5.5e-8, 1.35e-7 and 5.1e-8.
  - No run penetrates. h = 1/64: worst ratio 1.1e-8, 2 robust switches, 1,843 s.

  | quantity | ‖32 − 16‖ | ‖64 − 32‖ | observed order | max \|64 − 32\| | max \|Richardson − 64\| | rms \|Richardson − 64\| |
  |---|---|---|---|---|---|---|
  | COM, steps 0–20 | 1.64e-2 | 9.22e-3 | 0.83 | 3.27e-3 | **4.21e-3** | — |
  | probes at step 20 (2,000; range 0.356) | 5.29e-1 | 2.51e-1 | 1.08 | 2.50e-2 | 2.26e-2 | **2.92e-3** |

  - The per-step COM ratios (32−16)/(64−32) from step 5 on lie between 1.65 and 2.13.
  - **Stated reference:** trilinear h = 1/64, `win21_gy64.jsonl`. The COM uncertainty is 4.2e-3 (max over the window). The step-20 probes are uncertain by 2.9e-3 rms and 2.3e-2 max.
  - **Independent check:** `newton_mk` res 96 (fTetWild, a different discretisation) differs from it by 5.8e-4 (COM max) and 1.6e-3 (probe rms). That is well inside the stated uncertainty, which therefore looks conservative. The Richardson estimate moves away from both (5.8e-4 → 4.7e-3 for res 96).
- **(b) Timings in the window** (idle linbox03 RTX 4090, load < 3, no other GPU apps; `run_win21t.sh`, `run_win21c.sh`; median s per step and total s over steps 1–20):

  | solver | resolution | nodes | median s/step | total s | COM err | probe rms err | probe max err |
  |---|---|---|---|---|---|---|---|
  | `newton_mk` | 16 | 2,782 | 0.0155 / 0.0175 | 0.64 / 0.84 | 1.24e-2 | 1.76e-2 | 1.47e-1 |
  | `newton_mk` | 24 | 8,212 | 0.0261 / 0.0275 | 0.82 / 0.91 | 6.64e-3 | 1.07e-2 | 9.20e-2 |
  | `newton_mk` | 32 | 15,447 | 0.0420 / 0.0450 | 1.20 / 1.32 | 6.89e-3 | 9.14e-3 | 7.61e-2 |
  | `newton_mk` | 48 | 60,237 | 0.152 / 0.154 | 3.48 / 3.63 | 1.89e-3 | 3.26e-3 | 2.80e-2 |
  | `newton_mk` | 64 | 104,672 | 0.277 / 0.276 | 6.88 / 6.75 | 1.99e-3 | 2.61e-3 | 2.24e-2 |
  | `newton_mk` | 96 | 439,452 | 1.51 / 1.50 | 35.4 / 38.0 | 5.77e-4 | 1.60e-3 | 7.68e-3 |
  | trilinear device p = 3, cold | 1/16 | 3,211 | 0.295–0.361 | 28.0–32.5 (4 runs) | 9.03e-3 | 1.00e-2 | 8.43e-2 |
  | trilinear device p = 3, warm cache | 1/16 | 3,211 | 0.363 / 0.325 | 12.2 / 11.8 | 9.03e-3 | 1.00e-2 | 8.43e-2 |
  | trilinear device p = 3, cold | 1/32 | 16,351 | 1.35–1.96 | 94.7–113.3 (5 runs) | 3.27e-3 | 3.24e-3 | 2.50e-2 |
  | trilinear device p = 3, warm cache | 1/32 | 16,351 | 0.981 / 1.067 | 59.4 / 91.7 | 3.27e-3 | 3.24e-3 | 2.50e-2 |

  - **Accuracy.** The device path with p = 3 equals brute force to 1.4e-7 (1/16) and 3.2e-7 (1/32) in COM. Compression costs no accuracy.
  - **Equal-accuracy pairs.**
    - Trilinear 1/16 ≈ `newton_mk` 24 (COM 9.0e-3 vs 6.6e-3; probes 1.00e-2 vs 1.07e-2). Warm: 12 s vs 0.9 s, **~14×**.
    - Trilinear 1/32 ≈ `newton_mk` 48 (COM 3.3e-3 vs 1.9e-3; probes 3.24e-3 vs 3.26e-3). Warm: 59–92 s vs 3.5 s, **17–26×**.
    - Both errors at 1/32 sit at the reference's own uncertainty (4.2e-3 COM, 2.9e-3 probes). Finer pairs cannot be ranked against this reference.
  - **Warm cache.** "Warm" runs use JAX's persistent compilation cache (`JAX_COMPILATION_CACHE_DIR`), filled by one earlier run. It is the analogue of `newton_mk`'s ahead-of-time nvcc build: cold runs spend ~3 s on each new capacity set's `newton_step` compile (steps 0, 1, 5 ×6, and any later capacity change).
- **Where the 1/32 time goes** (warm, `wc_c32_{1,2}.log`). Steps 5 and 6 take 15.9 + 21.9 s of 59.4 s, and 16.8 + 52.9 s of 91.7 s.
  - **Step 5**, the first contact: the near set grows during the step. Each attempt overflows at a count the next attempt passes (5–6 attempts), so the measured-need jump did not remove the reruns.
  - **Step 6**, the landing: 104–123 Newton iterations and ~100 k CG at ~0.3 ms per CG iteration. Its cost varies 2.4× between identical runs, because floating-point atomics in the assembly make the working-set path non-deterministic.
  - The other steps take 0.6–2.4 s each.
- **Three bugs found at 1/32** (the device path had only run at 1/16):
  1. **Unbounded capacity doubling.** tcap reached 16,384, which needs a 6.4 GB work buffer and fails the pivot-array launch.
  2. **The `tri_pchol` launch failed at T = 4,096** ("INTERNAL: invalid argument", then illegal addresses). That is 48 KB of dynamic shared memory plus 768 B of static, and the limit was raised only when the dynamic part alone exceeded 48 KB.
  3. **The flag-4 host fallback crashed on the first robust switch** in a device run (`we_dc3_32_2` before the fix, step 15). The same input did not switch in the other four runs.

  The fixes are in the change list above. After them: 5 + 4 runs at 1/32 and 1/16 complete, with identical accuracy.
- **Checks.** Every number above was read from the jsonl files. The rows are `results/wt_mk_{1,2}.jsonl`, `we_dc3_*`, `wh_dc3_*` and `wc_*`; the drivers are `run_win21{,t,d,f,h,c}.sh`; the failed logs are `wt_dc3_32_1.log.gz` and `we_dc3_32_{1,2}.log.gz`. The CPU test suite was not rerun: `gpu_device.py` and `tri.cu` have no CPU coverage.
- **Next step (b).**
  1. **The CG count in landing steps** (step 6): ~850 projected-PCG iterations per Newton iteration with block-Jacobi. Measure where they go (direction rounds against the final solve), then try a stronger preconditioner on the touched set, or warm starts across rounds.
  2. **First-contact reruns** (step 5): resume an overflowed step from its last feasible iterate instead of from u0.
  3. **The run-to-run variance:** a deterministic assembly (segmented sums instead of atomics) would also make timings repeatable.

## Iteration 182 — (b) warm-started working-set rounds cut CG 2–3.5× but not time; the profile puts the 1/32 landing in `tri_pchol` (2026-12-18)

- **Question.** In the h = 1/32 landing (step 6) the device path spends ~850 projected-PCG iterations per Newton iteration: ~85 per working-set round, 9–20 rounds (hybrid trace, `win21_gy32.log`). Does warm-starting each round from the previous round's direction cut the time?
- **Change (`gpu_device.py`; opt-in `DIFF_VBD_IMPLICIT_WARM=1`, default off).**
  - Each round after the first starts from x0 = P(d_prev − d_p): the previous round's direction, minus this round's particular solution, projected onto the null space of this round's constraints. q is orthonormal, so P = I − Q Qᵀ on the touched dofs.
  - The correction is solved from b − H x0, with the tolerance rescaled by ‖Pb‖/‖P(b − H x0)‖ so the stop test stays relative to the cold right-hand side.
- **Result** (linbox03 idle, compile cache warm, steps 0–20; `run_warm.sh`; `results/ww_*.jsonl`):

  | run | h | median s/step | total s | Newton | CG | COM vs brute force |
  |---|---|---|---|---|---|---|
  | warm rounds, a | 1/32 | 0.854 | 84.8 | 481 | 61,205 | 2.2e-7 |
  | warm rounds, b | 1/32 | 0.958 | 120.0 | 520 | 112,116 | 4.2e-8 |
  | cold rounds, a | 1/32 | 0.933 | 77.9 | 431 | 209,819 | 4.6e-7 |
  | cold rounds, b | 1/32 | 0.962 | 91.7 | 447 | 225,710 | 1.8e-7 |
  | warm rounds | 1/16 | 0.312 | 20.5 | 366 | 26,645 | 9.8e-8 |
  | cold rounds | 1/16 | 0.335 | 12.0 | 356 | 48,192 | 4.1e-8 |

  - CG falls 2–3.5× at 1/32 and 1.8× at 1/16. Accuracy is unchanged: COM 3.27e-3 and 9.03e-3 against the reference, no penetration.
  - **Time does not fall.** In warm run a, step 6 took 46.1 s with only 4,379 CG; in cold run a, 40.8 s with 84,978 CG. CG is not what step 6 pays for.
- **Profile** (`run_prof32.sh`, steps 0–7 at 1/32, warm rounds, `DIFF_VBD_PCHOL_PROFILE=1`). Command buffers were off for this run (`XLA_FLAGS=--xla_gpu_enable_command_buffer=`), because the profiler's host copy is illegal inside a captured graph. The first attempt failed on exactly that. `results/prof32.log.gz`.
  - Steps 5, 6 and 7 took 41.3, 60.5 and 15.0 s.
  - Of these, **`tri_pchol` took 18.9, 49.0 and 10.1 s**, over 1,906, 3,012 and 918 calls: ~24 factorisations per Newton iteration in step 6, from the direction rounds plus the active set's pruning rounds.
  - Per call: ~13.9 ms at T = 4,096 (4,893 calls), ~10.9 ms at T = 1,024 (923 calls).
  - Of the 78 s in `tri_pchol`, the single-block pivoted Cholesky kernel takes 56.0 s; the rest is ltl 3.5, chol 13.2, trinv 3.2, the two GEMMs 2.0.
  - That kernel handles one pivot per `__syncthreads` with a left-looking dot product of length k for every row. Its cost grows as rank² · T on one SM, whatever the GPU's size.
- **Reading.** At h = 1/32 the device path is bound by the dense factorisation of the touched-dof Gram matrix, done once per working-set round and pruning round. Warm starts remove the CG that hid behind it.
  - In this run step 6 used T = 4,096: the step-5 capacities [16384, 16384, 4096] were kept by iteration 181's hysteresis. Since cost grows with T, that hysteresis is now removed (`gpu_device.py`, deployed; capacities follow the measured use again).
  - The warm start stays opt-in until the factor cost is down; it is worth taking up again then.
- **Checks.** The numbers are from `ww_*.jsonl` and `prof32.log` (per-call lines summed with a script on linbox03). An ssh outage to linbox03 (~05:00–05:20 and ~06:05) delayed launches but did not touch the runs.
- **Next step (b).** Make the factorisation cheap, in this order:
  1. **Fewer factorisations.** Consecutive rounds add a few points to the same set. Extend the pivoted factor by the new columns (append pivots to an existing L) instead of refactoring, and let the pruning rounds reuse the direction's last factor.
  2. **A multi-block pivoted Cholesky:** a blocked panel (32–64 pivots) with a GEMM update of the trailing matrix across all SMs, instead of one pivot per block-wide barrier.
  3. Then re-time against `newton_mk` 24/48 in the window.

## Iteration 183 — (b) a blocked multi-block `tri_pchol`; the library route fails in the solver's regime (small rank, large T) (2026-12-18)

- **Question.** Iteration 182 found the h = 1/32 landing bound by `tri_pchol`'s single-block kernels. Does a blocked pivoted Cholesky, or moving the r × r part to cuSOLVER/cuBLAS, remove that cost?
- **Changes** (`cuda/tri.cu`, `gpu_device.py`, `gpu.py`; builds `tri_build8`–`tri_build11` on linbox03):
  1. **Blocked right-looking pivoted Cholesky** (the default in `tri_pchol`; `DIFF_VBD_PCHOL_SINGLE=1` restores the old kernel):
     - a one-block panel kernel takes up to 32 pivots against the trailing Schur complement S, with inner products shorter than 32;
     - a tiled kernel subtracts the panel's outer product from S;
     - S and the state live in the M and X work areas, so the work size and the FFI are unchanged, and a device-side done flag keeps the fixed launch sequence command-buffer compatible.

     The first build failed to launch at T = 1,024 ("too many resources requested"); `__launch_bounds__(1024)` on the panel kernel fixed it. In `tri_build11` the update kernel walks the tiles with a fixed 512-block grid, so launches after the stop test cost almost nothing.
  2. **`tri_pchol_l`** (new FFI target): only the pivoted factor (Lᵀ, rows beyond the rank zero) and the rank. `factors` with `DIFF_VBD_IMPLICIT_PCHOL_LIB=1` does the rest in JAX: `cholesky(LᵀL + pad)`, then `solve_triangular` for Qᵀ = R⁻¹Lᵀ and Wᵀ = R⁻ᵀQᵀ.
     - First on the full T × T matrix.
     - Then on the first rcap = T/4 rows (`DIFF_VBD_IMPLICIT_RCAP_DIV`). A rank above rcap reports as nt = T + 1, so the existing overflow check grows tcap.
- **Factorisation checks** (`check_pchol2.py`; Gram matrices of contact-like rank-deficient A; `results/pchol2.jsonl`). All variants give the eigh rank at every size and the same errors as the single-block kernel: orthogonality ≤ 8.7e-15, projector ≤ 8.3e-12, G⁺ ≤ 6.6e-11.

  | T, rank | single block | blocked | `tri_pchol_l` + cuSOLVER (full T) | eigh |
  |---|---|---|---|---|
  | 512, 170 | 6.7 ms | 5.6 | 6.3 | 10.8 |
  | 1024, 341 | 39.1 | 30.0 | 20.9 | 22.3 |
  | 1024, 600 | 111.7 | 80.2 | 26.6 | 23.2 |
  | 2048, 682 | 196.3 | 115.2 | 70.6 | 65.6 |
  | 4096, 1365 | 1,210.7 | 543.5 | 376.9 | 390.2 |

  **Stage profile of the blocked build at T = 1,024, rank 341** (command buffers off): pivoted 9.9 ms, LᵀL 0.3, r × r Cholesky 15.1, triangular inverse 3.1, two GEMMs 0.4. At T = 2,048, rank 682: 28.9, 0.8, 68.1, 13.2, 3.0. With the pivoting fixed, the single-block r × r Cholesky dominates in this benchmark.
- **In the solver** (device p = 3, compile cache warm, steps 0–20, idle linbox03; total s over steps 1–20; accuracy identical in every run: COM 3.27e-3 / 9.03e-3 against the reference, within 2.5e-7 / 1.6e-7 of brute force, no penetration):

  | variant | 1/32 total s | 1/16 total s | files |
  |---|---|---|---|
  | single block (iteration 181, warm cache) | 59.4 / 91.7 | 12.2 / 11.8 | `wc_c*` |
  | blocked, full-grid update | 62.5 / 61.3 | 12.1 / 11.6 | `wb_*` |
  | blocked + `tri_pchol_l` + cuSOLVER at full T | 275.8 / 258.2 | 26.1 / 25.7 | `wl_*` |
  | blocked + `tri_pchol_l` + cuSOLVER at rcap = T/4 | 76.6 / 72.1 | 13.5 / 13.2 | `wr_*` |
  | **blocked, grid-stride update (the default now)** | **62.0 / 57.6** | **11.2 / 11.0** | `wg_*` |

  - **The library route loses in the solver.** The solver's ranks are small next to the padded T. In `prof32b.log` (blocked build, warm rounds, steps 0–7 at 1/32) the ranks of 5,259 factorisations have median 134, 90th percentile 176 and maximum 734, at T = 1,024–4,096.
    - At full T, cuSOLVER pays T³ whatever the rank.
    - At rcap = T/4 the T × T padding of Q and W and the extra calls still cost more than the hand-written kernels, which touch only rank-sized blocks.
    - The benchmark above, with rank ≈ T/3, misled here. `PCHOL_LIB` stays opt-in (off).
  - **The blocked kernel gains little in the solver**: −5 to −35 % at 1/32 against the cold-cache spread, −8 % at 1/16. In `prof32b.log`, before the grid-stride update, `tri_pchol` still took 50.1 s over 5,259 calls in steps 0–7: pivoting 31.8 s, LᵀL 2.1, r × r Cholesky 12.7, inverse 2.6, GEMMs 1.0.
- **Reading.**
  - At rank ~134 the per-call cost is now set by fixed overheads: ~2 × T/32 launches, and full-T passes in `trinv` and `ltl`.
  - The count of factorisations is the lever: ~24 per Newton iteration in the landing (iteration 182).
  - Against `newton_mk` 48 (3.5 s) the 1/32 path is still ~17×; against `newton_mk` 24 (0.9 s) the 1/16 path is ~12×.
- **Checks.** Every number is from the jsonl files and logs named above, copied to `results/` with the drivers `run_pchol{2,3}.sh`, `run_blk{,2}.sh`, `run_rcap.sh` and `run_prof32b.sh`.
- **Next step (b): fewer factorisations per Newton iteration.**
  1. Measure the split between the direction rounds and the active set's pruning rounds.
  2. Reuse the direction's final factor in the active set when the set is unchanged.
  3. Extend a factor by appended constraint columns instead of refactoring each round. Adding a point adds a rank-one term to the dof Gram; a constraint-space formulation (Gram A Aᵀ) makes appending natural.

## Iteration 184 — (b) reusing the last pruning factor in the active set: 12 % fewer factorisations, no wall-clock gain (2026-12-18)

- **Question.** Iteration 183 named the number of factorisations as the lever. Does reusing the last pruning round's factor for the active set's kept set, instead of factoring it again, cut the landing cost?
- **Change** (`gpu_device.py`, deployed to linbox03 `src5`; `tri_build11` unchanged).
  - `active_set`'s loop now carries the factor (`nt`, `idx`, `q`) of its last solve.
  - When the kept set equals the set just factored, `jax.lax.cond(jnp.all(keep == used), reuse, refactor)` takes it instead of calling `factors()` again.
- **Expectation.** Fewer `tri_pchol` calls in the active set, and so a shorter landing.
- **Result** (idle linbox03, device p = 3, h = 1/32 and 1/16, steps 0–20, compile cache warm; `run_reuse2.sh`; total seconds as in iteration 183).
  - **Call count:** 3,668 calls without reuse (`prof32c.log`) against 3,212 with it (`prof32d.log`), −12 %. Same profile settings, steps 0–7 at 1/32.
  - **Timings and accuracy:**

    | | 1/32 total s | 1/16 total s | Newton (1/32; 1/16) |
    |---|---|---|---|
    | grid-stride default (`wg_g*`, iteration 183) | 62.0 / 57.6 | 11.2 / 11.0 | 451, 440; 356, 355 |
    | + active-set factor reuse (`wa2_c*`) | 64.0 / 63.2 | 10.7 / 10.4 | 464, 460; 339, 335 |

    - Accuracy against the reference is the same as in iteration 183: COM 3.27e-3 at 1/32, 9.03e-3 at 1/16, no penetration.
    - The first timing pair (`wa_a*`: 80.9 / 70.9 s at 1/32, 37.0 / 11.9 s at 1/16) included recompiles for the new trace and is not used.
- **Reading.**
  - At 1/16 the gain is ~5 %. At 1/32 there is none beyond the run-to-run spread.
  - The calls saved are the cheap ones, small kept sets late in a pruning.
  - **The step split** (from `wa2_c32a.log`): steps 5 and 6 take 10.7 s + 29.8 s of the 64.0 s, and 10.0 + 32.5 of 63.2 s in run b.
    - Step 5 (first contact) runs six capacity overflows before it completes.
    - Step 6 (the landing) needs 122 and 124 Newton iterations, against 14–37 in every other step.
  - The landing's Newton count, not the cost per factorisation, now sets the 1/32 time. The reuse stays in, since it is exact and costs nothing.
- **Checks.** Totals, Newton counts and accuracy were recomputed from `results/wa2_c*.jsonl` against `win21_gy64.jsonl`. Per-step times are from `results/wa2_c32{a,b}.log`, and the call counts are the `pchol` line counts of `prof32c/d.log` (copied gzipped). Drivers: `cuda/run_reuse{,2}.sh`, `run_prof32{c,d}.sh`, `run_it184.sh`.
- **Next step.** Find why the landing step takes ~120 Newton iterations.

## Iteration 185 — (b) the landing's Newton count: a near band of 100 × separation cuts the h = 1/32 window by 38 % at unchanged accuracy (2026-12-18)

- **Question.** Iteration 184 found that steps 5 and 6 take ~2/3 of the h = 1/32 window, and that step 6 (the landing) needs ~122 Newton iterations against 14–37 elsewhere. Why, and what removes it?
- **Diagnosis** (hybrid `GpuProblem`, same algorithm, h = 1/32 p = 3, steps 0–6, linbox03).
  - **Per-iteration trace** (`run_land.sh`, `results/land32.log`). Step 6 needs 121 Newton iterations, as on the device. For ~105 of them the step is truncated to 1e-3–1e-2, and the active set grows by only 2–4 points per iteration, 98 → 518.
  - **Which sample limits the step** (new opt-in `DIFF_VBD_IMPLICIT_TRACE_BLOCK`, `run_blkdiag.sh`, `results/blk32.log`):
    - Always a point outside the near band, at gap − sep ≈ 5e-7 to 4e-5.
    - The separation is 1e-4 · d_hat = 4.69e-7, so the near band gap < 2 sep is only 4.7e-7 wide. The landing gyroid has hundreds of samples hovering a few separations above the plane.
  - **The rounds** (same log). In 72 of the ~112 traced iterations the targeted direction, with 150–400 far points moved halfway to the separation, is non-descent (g·d ≥ 0). In the later rounds CG takes 1–3 iterations: the targets nearly fix the direction.
    - The solver then redoes the direction without targets, and one of the hovering far points truncates the step.
    - Only 9 of those iterations reached the 16-round add cap.
- **Remedies that failed** (device p = 3 at 1/32 unless noted; totals include recompiles, so only Newton counts compare).

  | setting (new opt-in env, default unchanged) | step-6 Newton | total Newton | files |
  |---|---|---|---|
  | default (`wa2_c32a/b`) | 122 / 124 | 464 / 460 | iteration 184 |
  | `ADD_BAND` 8 | 131 | 473 | `wn_b8r16` |
  | `ADD_BAND` ∞ | 144 | 585 | `wn_binfr16` |
  | `ADD_ROUNDS` 48 | 104 | 464 | `wn_b2r48` |
  | `ADD_BAND` ∞, `ADD_ROUNDS` 48 | 138 | 621 | `wn_binfr48` |
  | `TARGET_FRAC` 0.9 | 122 | 480 | `wt5_t09` |
  | `TARGET_FRAC` 1.0 | fails at step 5, twice (host fallback: add list 8,548 and 8,702 > 8,192) | — | `wt5_t10{,b}.log` |
  | `TARGET_FRAC` 1.0 at 1/16 | 38 (36 default) | 362 | `wt5_t10c16` |
  | blend of the targeted and the same-set homogeneous direction, slope ≤ ½ g·d0 (`DIFF_VBD_IMPLICIT_BLEND`, hybrid only) | stalls: ratio 1.86, step 0, until max_newton | — | `bl32.log` |

- **Change that works: a wider near band.**
  - **The setting.** `newton.NEAR_MULT` (env `DIFF_VBD_IMPLICIT_NEAR_MULT`, default 2, the old value) replaces the constant 2 in every near test. That covers the active sets and direction rounds of `newton.py`, `gpu.py` and `gpu_device.py`.
  - **What it changes.** Points with gap < NEAR_MULT · sep join the near set. In the direction they are held at their gap (rhs 0) instead of being far targets, and they no longer truncate the step.
  - **The cost.** Contact can then hold at most (NEAR_MULT − 1) · sep above the separation: 4.6e-5 = 0.01 d_hat at 100.
- **Result** (device p = 3, steps 0–20, idle linbox03, no other GPU process at any launch; total seconds as in iterations 183–184; accuracy against the trilinear h = 1/64 reference and against brute-force quadrature at the same h).

  | variant | 1/32 total s | Newton | 1/16 total s | Newton | COM vs ref (1/32; 1/16) | COM vs brute (1/32; 1/16) |
  |---|---|---|---|---|---|---|
  | default band (`wa2_c*`) | 64.0 / 63.2 | 464 / 460 | 10.7 / 10.4 | 339 / 335 | 3.27e-3; 9.03e-3 | 1.4e-7, 2.2e-7; 7.8e-8, 1.1e-7 |
  | NEAR_MULT 10 (`wnb_n10`, compile incl.) | 68.4 | 408 | — | — | 3.27e-3 | 6.8e-6 |
  | NEAR_MULT 30 (`wnb_n30`, compile incl.) | 67.3 | 395 | — | — | 3.25e-3 | 2.0e-5 |
  | **NEAR_MULT 100** (`wnt_n100*`) | **40.5 / 38.3** | 376 / 356 | **9.9 / 10.2** | 324 / 332 | 3.22e-3, 3.21e-3; 8.99e-3, 9.01e-3 | 5.7e-5, 6.8e-5; 4.3e-5, 2.9e-5 |
  | NEAR_MULT 1000 (`wnt_n1000*`; a and c16a compile) | 84.2 / 59.0 | 354 / 352 | 33.2 / 11.3 | 325 / 319 | 2.74e-3; 8.57e-3 | 6.2e-4; 5.0e-4 |

  - **At 100:**
    - **Speed.** The 1/32 window drops 38 % against the default band (39.4 s mean against 63.6 s) and 1/16 drops 5 %.
    - **Accuracy.** The change against brute force (≤ 6.8e-5 COM, ≤ 1.5e-4 probe rms) is 60× below the reference's uncertainty (COM 4.21e-3, probes 2.92e-3). That is equal accuracy under the 2026-12-18 yardstick.
    - **Where the time went.** Step 6 now takes 51 / 42 Newton iterations and 11.7 / 10.5 s, against 29.8 / 32.5 s. Truncations fall from ~100 to 22–24. No penetration, no robust switch, no host fallback.
  - **At 1000** the band starts to move the answer: 6e-4 against brute force, the size of `newton_mk` 96's own agreement with the reference. It is no faster once compiled. 100 is the setting to keep.
- **Against `newton_mk`** (same window, iteration 181).
  - 1/32 at ~39 s against `newton_mk` 48 at 3.5 s gives ~11× (17× before).
  - 1/16 at ~10 s against `newton_mk` 24 at 0.9 s gives ~11× (12× before).
- **Checks.**
  - **Numbers.** Every number above was recomputed from the jsonl files and logs named, all copied to `cuda/results/`, with `band.out`, `tfrac.out`, `near.out` and `neart.out` holding the host lines.
  - **Drivers:** `cuda/run_land.sh`, `run_band.sh`, `run_blkdiag.sh`, `run_tfrac.sh`, `run_blend.sh`, `run_near.sh`, `run_neart.sh`.
  - **Caveats.**
    - The `wnt_*` runs ran without `DIFF_VBD_IMPLICIT_TRACE`; the `wa2_*` baseline ran with it. The trace prints one line per step, which is negligible next to the 24 s difference.
    - The source on linbox03 was refreshed between sweep runs. Each refresh only added opt-in settings at their old defaults, and the hybrid round was refactored into a helper `ws_round`. The refactor runs only on the hybrid path, and no timed device run fell back to it. It was exercised only in the blend run, so the hybrid default path needs a recheck before it is relied on.
- **Next step (b).**
  1. **Make NEAR_MULT = 100 the default** after checking the bowl and drop scenes and the hybrid default path at that setting.
  2. **First contact.** Step 5 still takes ~10 s, with six capacity overflows, each a full rerun of the Newton step. Resume from the last iterate, or size the caps from the predicted contact set before the step.
  3. Then re-time against `newton_mk` 24/48.

## Iteration 186 — a device-path out-of-bounds read fixed (`tri_pcgp` counts); the wide near band slows the bowl, so it stays opt-in (2026-12-18)

- **Question.** Can NEAR_MULT = 100 (iteration 185) become the default? That needs the bowl scene at that setting, and the hybrid default path after iteration 185's `ws_round` refactor.
- **Hybrid default path** (gyroid 1/16 p = 3, steps 0–20; `results/c186_hyb16_n{2,100}.*`).
  - At NEAR_MULT 2 the hybrid run agrees with device `wa2_c16a` to COM 5.8e-8 and probes 1.1e-7, the run-to-run floor. The refactor is clean.
  - At 100 the hybrid run agrees with device `wnt_n100c16a` to 9.2e-6. The device's own a/b spread at 100 is 1.65e-5: with a wide band, points rest anywhere inside it, so trajectories are less reproducible. That is still 250× below the reference's uncertainty.
- **A crash on the bowl, and its cause.**
  - **The crash.** The bowl on the device path at res 16 died at first contact (step 3) with `CUDA_ERROR_ILLEGAL_ADDRESS`. That happened at NEAR_MULT 2 and at 100 (`results/c186_bowl16_n{2,100}.log`). Res 4 and res 32 ran.
  - **Bisect** (`run_bowldbg.sh`, `results/dbg_*`):
    - The single-block `tri_pchol` crashes too.
    - With `DIFF_VBD_IMPLICIT_PCHOL=0` (eigh) the step overflows cleanly to caps [256, 256, 256].
    - `tri_pchol` itself is sound. It gives the eigh rank and orthogonality ≤ 1.1e-13 at full and near-full rank for T = 64–256 (`check_pchol_full.py`). It also handles zero, NaN, inf and indefinite input without a fault (`check_pchol_bad.py`).
    - With command buffers off and blocking launches, the error still names only `jit_newton_step`.
  - **Cause.** `tri_pcgp` takes its row count `T = counts[0]` from `nt`, the number of touched dofs of the round's set, and `nt` is not clamped to tcap.
    - When a round's set touches more dofs than tcap, the kernel reads `idx` and `q` past their tcap rows.
    - That is the overflow case, which is reported through `nt` and redone with larger caps, but only after this call.
    - On the gyroid the first contact always overflowed before reaching a projected solve. The bowl's sphere contact at res 16 is the first case that reached one.
    - The eigh path differs only in the factor, so its set sequence happened not to hit the read.
  - **Fix** (`gpu_device.py`, `solve`). `counts = [min(nt, tcap), min(rank, tcap)]`; the unclamped `nt` still flags the overflow. The hybrid path's `nt` is `len(touched) ≤ t_pad` by construction and needs no change.
  - **After the fix.** Bowl res 16 overflows to [256, 256, 256], then [512, 512, 512], with the eigh path's Newton counts (14, 22, 8 at steps 3–5; `results/dbg_bowl16_fix.log`).
    - The gyroid at 1/32 (`c186b_gy32_clamp`) agrees with `wa2_c32a` to 4.3e-8 and with brute force to 1.0e-7, with COM 3.27e-3 against the reference.
    - Its 88.2 s total includes the recompile the changed program needs.
- **The bowl at NEAR_MULT 2 and 100** (device p = 3, 60 steps, after the fix; `results/c186b_bowl*`; the `b` runs have the compile cache warm).

  | | total s | Newton | stalled steps | penetrating | COM, band 2 vs band 100 |
  |---|---|---|---|---|---|
  | res 16, band 2 | 5.0 | 416 | 13 | 0 | 1.6e-5 |
  | res 16, band 100 (compile incl.) | 18.1 | 416 | 14 | 0 | |
  | res 32, band 2, a / b | 46.0 / 24.0 | 468 / 500 | 10 / 14 | 0 | 1.6e-5 |
  | res 32, band 100, a / b | 56.0 / 30.9 | 481 / 484 | 11 / 10 | 0 | |

  - **Accuracy.** The bowl is deterministic run to run (a against b: COM ≤ 2.4e-11), and the band moves it by 1.6e-5.
  - **Speed.** Band 100 is 29 % slower at res 32 (30.9 s against 24.0 s, warm). The bowl has no lattice hovering above the contact for the band to fix. The wider band only adds held points to every set.
- **Decision.** NEAR_MULT stays opt-in with default 2. It is a 38 % gain on the gyroid and a 29 % loss on the bowl, so it is not one constant for every scene.
- **Checks.**
  - Every number was recomputed from the files named, all copied to `cuda/results/`.
  - Drivers: `run_it186.sh`, `run_it186b.sh`, `run_bowldbg.sh`, `check_pchol_full.py`, `check_pchol_bad.py`.
  - The bowl res 16 crash also affected every earlier device-path build. The fix is the first time the device path completes the bowl at res 16.
- **Next step (b).**
  1. **A band that adapts:** hold only the points that would block the step. In each direction round, a far point whose crossing fraction is below a threshold and whose gap is within ~100 sep becomes a held point (rhs 0) instead of a target or a truncation. Points that are not moving toward the collider stay out of the sets, so the bowl keeps its cost.
  2. **First contact** (step 5, ~10 s): avoid the overflow reruns.
  3. Re-time against `newton_mk`.

## Iteration 187 — NEAR_MULT = 10 is faster on both scenes at equal accuracy; made the default (2026-12-18)

- **Question.** NEAR_MULT 100 helps the gyroid and hurts the bowl (iteration 186). Is there a band that is faster on both?
- **Runs** (device p = 3 after the iteration-186 count clamp, idle linbox03, each setting twice in a row; `run_it187.sh`, `results/c187_*`).
  - The gyroid ran at 1/32, steps 0–20.
  - The bowl ran at res 32 over 60 steps. Its band-2 and band-100 rows are iteration 186's warm runs `c186b_bowl32_n{2,100}b` (same build and source, 25 minutes earlier).
  - "b" is the warm-cache run. For the gyroid every "a" run after the clamp's recompile also had the cache warm, except where noted.

  | band | gyroid total s a / b | Newton | COM vs brute | penetrating | bowl total s b | bowl COM vs band 2 |
  |---|---|---|---|---|---|---|
  | 2 | 57.4 / 58.7 | 446 / 445 | 1.6e-7 / 2.8e-7 | 0 / 0 | 24.0 | — |
  | **10** | 70.4 (compile) / **47.5** | 407 / 405 | 6.7e-6 / 5.9e-6 | 0 / 0 | **21.3** | 6.6e-7 |
  | 30 | 64.4 (compile) / 48.8 | 387 / 394 | 1.8e-5 / 1.9e-5 | **6 / 9** | 23.2 | 3.0e-6 |
  | 100 | 57.6 / 45.1 | 362 / 362 | 6.7e-5 / 5.4e-5 | 0 / 0 | 30.9 | 1.6e-5 |

  - **Accuracy.** COM against the reference is 3.21e-3–3.27e-3 in every gyroid run, against an uncertainty of 4.21e-3.
  - **Spread.** The gyroid at band 100 took 45.1 s here against 40.5 / 38.3 s in iteration 185 (`wnt_n100*`). The run-to-run spread on this host is about ±15 %, so differences below that are not resolved.
  - **Band 30 penetration.** At band 30 the audit found 6 and 9 penetrating audit samples, at most 3.4e-7 (7e-5 d_hat) below the surface.
    - Audit samples lie between the constrained samples and are not themselves constrained. The constrained samples stay at or above the separation.
    - Band 30 in iteration 185 (`wnb_n30`) had none, so this is the same class as the 1/64 audit finding (iteration 180), not a systematic failure. It is recorded here because the audit counts it.
- **Reading.** Band 10 is the only setting faster on both scenes: gyroid −18 % (47.5 s against 58.1 s mean), bowl −11 % (21.3 s against 24.0 s). It changes the answer by ≤ 6.7e-6, 600× below the reference's uncertainty, with no penetration.
  - Band 100 gains more on the gyroid but loses on the bowl.
  - The gain of band 10 on the gyroid is smaller than band 100's 38 %: step 6 takes ~73 Newton iterations at band 10 against ~50 at 100 (iteration 185).
- **Change.** `newton.NEAR_MULT` defaults to 10 (env `DIFF_VBD_IMPLICIT_NEAR_MULT=2` restores the old rule) for every path: the JAX reference, the hybrid and the device.
- **Checks.**
  - Every number was recomputed from `results/c187_*.jsonl`, `c186b_*.jsonl` and `win21_gy{32,64}.jsonl`.
  - **`tests/test_implicit.py` on linbox03: 19 passed with the new default.**
    - A first run failed (1 failure with `-x`, then 15 of 19, the same with `NEAR_MULT=2`).
    - It had been run without `tests/conftest.py`, which enables x64. Values such as 1.0000001192 are float32 rounding.
    - With `conftest.py` copied, the suite passes (89.7 s).
- **Next step (b).**
  1. **First contact** (step 5, ~10 s at 1/32): stop rerunning the whole Newton step after each capacity overflow.
  2. Re-time against `newton_mk` 24/48 in the window.

## Iteration 188 — first contact: capacities sized from the attempted set cut the h = 1/32 window by 14 %; resuming alone does nothing (2026-12-18)

- **Question.** At h = 1/32 the first contact (step 5) took ~10 s with six capacity overflows, each a full rerun of the step's `newton_step`. Can the reruns be avoided?
- **Changes** (`gpu_device.py`, defaults on).
  1. **Resume** (`DIFF_VBD_IMPLICIT_RESUME`, default 1).
     - On an overflow (flags 1 and 3) the next attempt starts from the returned iterate instead of u0. That iterate is the last accepted one: a direction overflow leaves it untouched.
     - The step's original g0 is passed as `prm[1]`, so the KKT ratio keeps the same normaliser.
     - The Newton, CG and truncation counts of overflowed attempts are added to the report.
  2. **Attempted size.** When a working-set round overflows, the direction now reports the size it needed (m + n_add), not the capped m. `solve` already sizes the new capacities as `pow2(1.5 · used + 32)`, so they jump straight to the need instead of doubling from 128.
- **Result** (device p = 3, NEAR_MULT 10, idle linbox03; each case twice, "b" with the compile cache warm; `run_it188.sh` gives `c188_*` with change 1, `run_it188s.sh` gives `c188s_*` with changes 1 + 2).

  | warm run (b) | iteration 187 (`c187_*n10b`) | resume (`c188_*b`) | resume + attempted size (`c188s_*b`) |
  |---|---|---|---|
  | gyroid 1/32, steps 0–20 | 47.5 s | 47.7 s, 420 Newton | **41.1 s**, 390 Newton |
  | gyroid 1/16, steps 0–20 | — | 8.9 s, 327 | 9.0 s, 357 |
  | bowl res 32, 60 steps | 21.3 s | 20.8 s, 455 | 20.3 s, 454 |
  | bowl res 16, 60 steps | — | 5.2 s, 436 | 5.1 s, 422 |

  - **Resume alone changes nothing.**
    - With resume off (`c188_{gy,bowl}16_noresume`): gyroid 1/16 8.9 s, bowl 16 5.3 s.
    - Every first-contact overflow happens inside the first Newton iteration's direction rounds, before any accepted iterate (`c188_gy32a.log`: the same six overflows).
    - It stays on: it is exact and would help an overflow later in a step.
  - **With the attempted size**, gyroid 1/32 overflows twice, not six times. Its capacities go 128 → [16384, 16384, 128] → [32768, 32768, 2048].
    - Step 5 takes 7.2 s, against ~10 s.
    - The oversized capacities last that one step only, since the next step resizes from use: [2048, 2048, 512] at step 6.
    - The bowl and gyroid 1/16 overflow 2–3 times. Their first contact was already cheap, so they do not change beyond noise.
  - **Accuracy is unchanged.**
    - Gyroid: COM 3.26e-3–3.27e-3 (1/32) and 9.03e-3 (1/16) against the reference, and ≤ 7.4e-6 against brute force at each h.
    - Bowl: ≤ 2.6e-11 between variants.
    - No run penetrates.
- **Where the window stands at h = 1/32** (warm, the same yardstick throughout).
  - 62.0 / 57.6 s (iteration 183) → 41.1 s now, −31 %.
  - At 1/16: 11.2 / 11.0 s → 9.0 s.
  - Against `newton_mk` (iteration 181's window times, 3.48 / 3.63 s at 48 and 0.82 / 0.91 s at 24): ~12× at 1/32 and ~10× at 1/16. This is still off the old comparison until `newton_mk` is re-timed in the same session.
- **Checks.** Every number was recomputed from `results/c188*_*.jsonl` and `.log`, with `it188.out` and `it188s.out` holding the host lines. Drivers: `cuda/run_it188.sh`, `run_it188s.sh`.
- **Next step (b).**
  1. **Re-time `newton_mk`** 16/24/32/48 in the window, in the same session as the trilinear device runs, to refresh the equal-accuracy ratios.
  2. **The cost per Newton iteration.** At 1/32 the steps after the landing take ~1 s each for 15–20 Newton iterations: ~24 factorisations and ~85 CG per round. The levers left are an appendable factor across rounds (iteration 183, item 3) and fewer direction rounds per iteration.

## Iteration 189 — same-session re-timing in the steps 0–20 window: the trilinear device path is ~13× slower than `newton_mk` at equal accuracy, at both pairs (2026-12-18)

- **Question.** With iteration 188's code, what are the equal-accuracy ratios against `newton_mk` when both solvers run in the same session on the same idle GPU?
- **Change.** None. Code as in iteration 188: NEAR_MULT 10, resume, attempted size. The compile cache was warm.
- **Run.** `cuda/run_it189.sh` on linbox03 (RTX 4090), 15:50–15:57.
  - Every host line reports `gpu_apps 0` and load ≤ 2.2 (`results/it189.out`).
  - The order was trilinear 1/16, 1/32, then `newton_mk` 16/24/32/48/64; the whole sequence ran twice.
  - Commands:
    - trilinear: `drop_gpu.py --device --compress 3 --scene gyroid --res {16,32}`;
    - tet side: `contact_study.py --scene gyroid --kind newton_mk --res 16 24 32 48 64`, both with `DIFF_VBD_STUDY_STEPS=21`.
  - Errors are against `win21_gy64.jsonl`, computed as in iteration 181: COM max over steps 0–20; probe rms and max over all components at step 20.

  | solver | resolution | total s (rep 1 / 2) | Newton | COM err | probe rms err | probe max err |
  |---|---|---|---|---|---|---|
  | `newton_mk` | 16 | 0.48 / 0.35 | 168 / 169 | 1.24e-2 | 1.76e-2 | 1.47e-1 |
  | `newton_mk` | 24 | 0.68 / 0.62 | 188 / 201 | 6.64e-3 | 1.07e-2 | 9.20e-2 |
  | `newton_mk` | 32 | 1.06 / 1.05 | 172 / 205 | 6.89e-3 | 9.14e-3 | 7.61e-2 |
  | `newton_mk` | 48 | 3.59 / 3.78 | 198 / 213 | 1.89e-3 | 3.26e-3 | 2.80e-2 |
  | `newton_mk` | 64 | 6.63 / 6.58 | 197 / 204 | 1.99e-3 | 2.61e-3 | 2.24e-2 |
  | trilinear device p = 3 | 1/16 | 8.11 / 8.33 | 335 / 341 | 9.03e-3 | 1.00e-2 | 8.43e-2 |
  | trilinear device p = 3 | 1/32 | 47.67 / 48.48 | 411 / 416 | 3.27e-3 | 3.24e-3 | 2.50e-2 |

  - **The `newton_mk` errors equal iteration 181's** to every printed digit, and its times are within 10 % of iteration 181's. The tet side is stable.
  - **The equal-accuracy pairs are unchanged:**
    - trilinear 1/16 against `newton_mk` 24 (probes 1.00e-2 against 1.07e-2);
    - trilinear 1/32 against `newton_mk` 48 (probes 3.24e-3 against 3.26e-3; COM 3.3e-3 against 1.9e-3, both inside the 4.21e-3 uncertainty).
  - **Ratios:**
    - 1/16 against 24: 8.1–8.3 s against 0.62–0.68 s, **12–13×** (iteration 181: ~14×, warm).
    - 1/32 against 48: 47.7–48.5 s against 3.59–3.78 s, **~13×** (iteration 181: 17–26×).
  - **Iteration 188's 41.1 s was a fast draw.**
    - Here 1/32 takes 47.7 / 48.5 s with the same code.
    - Step 6 (the landing) takes 21.9 / 20.3 s: 85 / 79 Newton, 55 k / 71 k CG. Step 5 takes 7.4 s.
    - The landing's Newton count is what varies between runs (iteration 181: atomics in the assembly).
- **Reading.**
  - The gap is ~13× at both equal-accuracy pairs. It is not closing with resolution.
  - At 1/32 the landing step is 44 % of the window, and the other 19 steps average ~1 s, against ~0.15 s per step for `newton_mk` 48. Both need to fall.
- **Checks.** Every number was recomputed from `results/w189_{tri_16,tri_32}_{1,2}.jsonl`, `w189_mk_{1,2}.jsonl` and `win21_gy64.jsonl`; the step lines come from `w189_tri_32_*.log`. `newton_mk` was run unchanged from its build in `newton_mk_build`.
- **Next step (b): the cost per Newton iteration.** At ~24 factorisations and ~85 CG per round, the direction rounds dominate. Measure the rounds per Newton iteration and the time per round in a post-landing step, then try:
  1. an appendable factor across rounds (iteration 183, item 3);
  2. stopping the rounds once the add list is empty.

## Iteration 190 — (b) where a post-landing Newton iteration goes at h = 1/32; warm-started pruning fails; the r × r Cholesky of `tri_pchol` is the outlier (2026-12-18)

- **Question.** After the landing, each step at 1/32 takes ~1 s for 15–20 Newton iterations, against ~0.15 s per step for `newton_mk` 48. What does one Newton iteration spend its time on?
- **Changes** (`gpu_device.py`).
  1. **Work counters,** reported only by `DIFF_VBD_IMPLICIT_TRACE` and only for the step's last attempt: direction rounds, redone (homogeneous) directions, active-set factorisations, line-search evaluations. They are in the stats vector only; no numerical change.
  2. **Warm-started pruning** (`DIFF_VBD_IMPLICIT_PRUNE_WARM`, default 0).
     - An active-set evaluation inside a step starts from the near points the previous evaluation kept, instead of from all of them.
     - Any settled kept set gives a valid upper-bound KKT residual, so the convergence test stays sound.
     - The warm result is used only when it converges or halves the best ratio; otherwise the cold evaluation is run as before.
- **Counts** (`run_it190.sh`, linbox03; gyroid steps 0–20, device p = 3, warm cache "b"; `results/c190_gy{16,32}{a,b}.{jsonl,log}`).

  | steps 7–20 | Newton | direction rounds per Newton iteration | active-set factorisations per Newton iteration |
  |---|---|---|---|
  | 1/32 (`c190_gy32b`) | 256 | 4.7 | 6.2 |
  | 1/16 (`c190_gy16b`) | 227 | 3.4 | 4.7 |

  - The landing (step 6) does 1,175–1,203 rounds and 390–409 factorisations over 76–82 Newton iterations.
  - Total times: 47.0 s at 1/32 and 8.6 s at 1/16. Accuracy as in iteration 189: COM 3.27e-3 and 9.03e-3 against the reference.
- **Warm pruning** (`run_it190w.sh`; each case twice; warm-cache "b" runs shown; `results/c190w_*`).

  | warm cache | default | warm pruning |
  |---|---|---|
  | gyroid 1/32 | 47.0 s (`c190_gy32b`) | 49.6 s |
  | gyroid 1/16 | 8.6 s (`c190_gy16b`) | 9.9 s |
  | bowl res 32 | 20.3 s (`c188s_bowl32b`) | 23.2 s |
  | bowl res 16 | 5.1 s (`c188s_bowl16b`) | 6.3 s |

  - The factorisations after the landing fall to ~3.5–4.5 per Newton iteration (`c190w_gy32a.log`). The landing costs more, because the cold fallback runs there often.
  - **It is slower everywhere**, so it stays off. The answer moves by ≤ 1.6e-6 (gyroid COM) and ≤ 4e-11 (bowl).
  - **The default path is unchanged.** The bowl with the flag off (`c190d_bowl{16,32}`, compiling runs: 15.5 / 55.2 s) matches iteration 188's runs to 1.2e-11.
- **Profile** (`run_prof190.sh`, gyroid 1/32, default settings, command buffers off).
  - **Per-call `tri_pchol` timings** over the window (`DIFF_VBD_PCHOL_PROFILE=1`, `results/p190a.log.gz`; event timing inflates small calls by ~0.1–0.2 ms):
    - The factorisation takes 13.1 of 23.2 s in step 6, and 0.5–0.8 s of 1.3–1.7 s in steps 9–12.
    - At T = 512 and rank 128–191 (1,213 calls) a call costs 1.58 ms for the pivoted factor, 1.67 ms for the r × r Cholesky and 0.51 ms for the triangular inverse.
    - At T = 2048 and rank 576–704 (landing) it costs 26–31 ms, 57–84 ms and 11–16 ms.
    - The r × r Cholesky is left-looking: one k-long dependent dot per row and per diagonal, every thread repeating the diagonal's. It costs more than the pivoted T × T factor it follows.
  - **Device trace of steps 10–12** (`DIFF_VBD_JAX_PROFILE=11,13`; `results/p190b_trace.json.gz`; 48 Newton iterations). Kernel time is 3.77 s within a 5.57 s span:

    | kernel | s | calls | share |
    |---|---|---|---|
    | `pcgp_kernel` (projected PCG) | 1.33 | 195 | 35 % |
    | `chol_kernel` (r × r Cholesky) | 0.68 | 492 | 18 % |
    | `pchol_panel_kernel` | 0.67 | 7,872 | 18 % |
    | `assemble_kernel` | 0.37 | 157 | 10 % |
    | `point_kernel` | 0.23 | 48 | 6 % |
    | `trinv_kernel` | 0.21 | 492 | 6 % |
    | GEMMs, ltl, pchol update | 0.12 | — | 3 % |

    - Projected PCG costs ~66 µs per CG iteration (20,151 iterations). It is latency-bound: ~12 grid synchronisations per iteration, six of them in the three projections.
    - The factorisation as a whole takes 45 %.
- **Reading.** Fewer factorisations do not pay while each one is slow, and at T = 512 the r × r Cholesky and inverse alone are 24 % of kernel time. They are a clean kernel fix with an exact check. After them come the pivoted panel (16 launches per factor) and the PCG's synchronisations.
- **Checks.** Every number was recomputed from the files named. The trace was summed by kernel name over the GPU stream events, the profile per step from `p190a.log`.
- **Next step (b).** Iteration 191: a right-looking r × r Cholesky and a warp-per-column inverse in `tri_pchol`, checked against eigh and the old kernels, then timed in the window.

## Iteration 191 — (b) a right-looking r × r Cholesky and a warp-per-column inverse in `tri_pchol`: the h = 1/32 window falls from 47–48 s to 38 s (2026-12-18)

- **Question.** Iteration 190 found the r × r Cholesky and the triangular inverse inside `tri_pchol` costing more than the pivoted factor itself: 1.7 + 0.5 ms at rank ~150, 57–84 + 11–16 ms at rank 600–700. How much of the window do they cost?
- **Change** (`cuda/tri.cu`, build `tri_build12` on linbox03 with `python -m diff_vbd.solver.implicit.gpu --nvcc …`).
  - `chol2_kernel` (T ≤ 4,096): a right-looking Cholesky.
    - Column k is scaled once into shared memory.
    - The block then updates the trailing lower triangle, a warp per row, coalesced.
    - Two `__syncthreads` per column, instead of the left-looking kernel's k-long dependent dot per row, which every thread also repeated for the diagonal.
  - `trinv2_kernel` (8 T ≤ 48 KB): R⁻¹ by a warp per column. It does forward substitution with each row's dot split over the lanes and the column kept in shared memory.
  - `DIFF_VBD_PCHOL_OLDCHOL=1` restores the old kernels, for checks. Larger T uses them anyway.
- **Kernel check** (`check_pchol2.py`, `check_pchol_full.py` on linbox03; `results/chk191_{old,new}.jsonl`, `chk191_full.txt`).
  - Against eigh, rank, projector error and G⁺ error are equal for the old and new kernels on all ten Gram cases, T = 64–4,096: projector ≤ 8.3e-12, G⁺ ≤ 6.6e-11, at κ up to 1.4e6.
  - `check_pchol_full` (full and near-full rank, T = 64–256): `ALL_OK`.
  - Call times (one jitted call, ~1 ms dispatch included):

    | case | old | new |
    |---|---|---|
    | T = 1,024, rank 341 | 29.9 ms | 14.7 ms |
    | T = 1,024, rank 600 | 80.6 ms | 31.9 ms |
    | T = 2,048, rank 682 | 116.0 ms | 50.9 ms |
    | T = 4,096, rank 1,365 | 545.5 ms | 240.4 ms |

    Below T = 512 the dispatch hides the difference.
- **Window** (`run_it191.sh`, idle linbox03, each case twice, the compile cache warm for both runs since the HLO is unchanged; `results/c191_*`).

  | case | iterations 189–190 (old kernels) | iteration 191 |
  |---|---|---|
  | gyroid 1/32, steps 0–20 | 47.0–48.5 s (`w189_tri_32_*`, `c190_gy32b`) | **37.7 / 38.7 s** |
  | gyroid 1/16 | 8.1–8.6 s | 7.5 / 7.6 s |
  | bowl res 32, 60 steps | 20.3 s (`c188s_bowl32b`) | 18.1 / 20.3 s |
  | bowl res 16 | 5.1 s | 5.3 / 4.9 s |

  - At 1/32 the landing (step 6) takes 16.4 s against 20–22 s, and the first contact (step 5) 4.6 s against 7.4 s (`c191_gy32a.log`).
  - **Accuracy:** gyroid COM 3.27e-3 / 9.03e-3 and probes 3.24e-3 / 1.00e-2 against the reference, as before. The COM moves ≤ 1.2e-6 against the old kernels (≤ 1.2e-11 on the bowl). No penetration.
- **Equal-accuracy ratios now.**
  - 1/32 against `newton_mk` 48: 38 s against 3.6–3.8 s (iteration 189), **~10×**, from ~13×.
  - 1/16 against `newton_mk` 24: 7.5 s against 0.62–0.68 s, **~11–12×**.
- **Checks.** Every number was recomputed from the files named. The kernels have no CPU coverage; the CPU test suite was not affected (no Python change).
- **Next step (b).** Iteration 192: the pivoted panel itself, ~8 µs per pivot with a jj-long dependent global dot per row. A register-resident variant for T ≤ 512 is built (`tri_build13`) and checked (`chk192_*`, `ALL_OK`, errors equal); next it is timed in the window. After it: the projected PCG's synchronisations.

## Iteration 192 — (b) a register-resident pivoted panel for T ≤ 512: correct, timing void (the GPU was shared) (2026-12-18)

- **Question.** Does a pivoted-panel kernel with each thread's panel row in registers cut the post-landing factorisations? The rows are published through shared memory, instead of a jj-long dependent global dot per row.
- **Change** (`cuda/tri.cu`, `pchol_panel2_kernel`, `tri_build13`). Used when T ≤ blockDim ≤ 512; ptxas reports no spills. `DIFF_VBD_PCHOL_OLDPANEL=1` restores the iteration-191 panel.
- **Check.**
  - `check_pchol2` errors are equal to the old panel's on all ten cases (`results/chk192_new.jsonl`); `check_pchol_full`: `ALL_OK` (`chk192_full.txt`).
  - Single-call times cannot resolve T ≤ 512, because of the ~1 ms dispatch.
- **Window** (`run_it192.sh`; `results/c192_*`, `it192.out`).
  - Gyroid 1/32 took 38.2 / 44.1 s, 1/16 7.9 / 9.7 s, bowl 32 22.9 / 24.2 s.
  - The answers equal iteration 191's: bowl COM ≤ 1.7e-11, gyroid errors against the reference unchanged, no penetration.
  - **These times are not valid under the directive.**
    - From 16:42 another user's process held the GPU (12 GB; `gpu_apps 1` in `it192.out` for the "b" runs).
    - A CPU job of theirs kept the load at 2.5–4.7 during the "a" runs too, against 1.1–1.9 for iteration 191.
    - That process was left alone.
- **Next step.** Iteration 193 re-times this panel and the PCG change interleaved, with one build. `run_it193.sh` waits for an idle GPU and load < 2.5 before each run.

## Iteration 193 — (b) the register panel and the lean projected PCG re-timed on an idle linbox01: neither resolves beyond the spread; both stay opt-in (2026-12-19)

- **Question.** Do the register-resident panel (iteration 192) and the projected PCG without the inner projection cut the window?
  - The PCG change computes z = P M r instead of P M P r. In exact arithmetic r stays in the null space, so this drops 3 of ~12 grid synchronisations per CG iteration.
- **Host.** On 2026-12-18 another user's GPU jobs (12 GB, CPU load to 9.7) held linbox03 for ~2.5 of 3 hours, and 3 of 24 runs started there in that time (`results/it193.out`).
  - The loop stopped for a host decision. On 2026-12-19 the user chose linbox01 **while it stays idle**.
  - linbox01's tree matches linbox03's: same `uv.lock`, JAX 0.12.1 CUDA 13 venv, and `newton_mk_build` libraries (md5 equal). Source and scripts were synced and `tri_build14` was built there.
  - Every timing in this entry is from linbox01; none is mixed with linbox03.
- **Change** (`cuda/tri.cu`). The lean PCG is in `pcgp_kernel`. Both changes are now **opt-in**: `DIFF_VBD_PCHOL_PANEL2=1` and `DIFF_VBD_PCGP_LEAN=1`. The default is iteration 191's kernels.
- **Run** (`run_it193b.sh`, linbox01 RTX 4090, 00:35–01:02).
  - Each run started only with no GPU compute apps and load < 2.5. No run had to wait.
  - A 10 s sampler (`results/gpu_samples193b.txt`) saw at most one GPU process, our own, and load ≤ 2.06.
  - The order: three warm-up runs to fill the host's compile cache (discarded), then two passes. Each pass ran `newton_mk` 16–64, then the four variants interleaved, each on gyroid 1/32, bowl 32 and gyroid 1/16.
  - `results/c193_*`.

  | total s (pass 1 / 2) | iteration-191 kernels | + register panel | + lean PCG | both |
  |---|---|---|---|---|
  | gyroid 1/32, steps 0–20 | 37.0 / 34.3 | 33.4 / 35.4 | 40.4 / 36.0 | 38.4 / 39.0 |
  | bowl 32, 60 steps | 21.2 / 16.8 | 19.7 / 18.2 | 20.2 / 18.2 | 17.0 / 19.9 |
  | gyroid 1/16 | 7.29 / 7.24 | 8.00 / 7.39 | 6.83 / 7.15 | 6.67 / 6.24 |

  - Means against the iteration-191 kernels:
    - gyroid 1/32: −4 % (panel), +7 % (lean), +9 % (both);
    - gyroid 1/16: +6 %, −4 %, −11 %;
    - bowl: within ±3 %.
  - The spread between the two passes of one variant is up to 21 % (bowl, iteration-191 kernels). **Nothing is resolved**, so both stay opt-in.
  - **Accuracy.** Against the iteration-191 kernels the COM moves ≤ 2.1e-6 (gyroid) and ≤ 1.9e-11 (bowl). Gyroid errors against the reference are unchanged: COM 3.27e-3 / 9.03e-3, probes 3.24e-3 / 1.00e-2. No penetration.
- **`newton_mk` on linbox01** (`c193_mk_{1,2}.jsonl`, the same errors as iteration 189): res 24 0.57 / 0.52 s, res 48 3.60 / 3.35 s.
- **Equal-accuracy ratios on linbox01** (iteration-191 kernels, mean of two):
  - 1/32 against `newton_mk` 48: 35.7 s against 3.5 s, **~10×**.
  - 1/16 against `newton_mk` 24: 7.3 s against 0.55 s, **~13×**.
- **Checks.** Every number was recomputed from the files named. The opt-in switch is a source change only; `tri_build15` gets the new defaults.
- **Next step (b).** Re-profile one post-landing stretch on linbox01 with the iteration-191 kernels, to see what now leads. Kernel tuning at the 5 % level is below what the timings can resolve; the next lever has to be structural:
  - fewer Newton iterations per step (~16–20 after the landing, against ~10 for `newton_mk`);
  - or fewer direction rounds per iteration (4.7).

## Iteration 194 — (b) why post-landing steps take 16–20 Newton iterations: a linear tail below ratio 1e-3 (2026-12-19)

- **Question.** At 1/32 the steps after the landing take 15–20 Newton iterations; free-flight steps and `newton_mk` take ~10. Where do the extra iterations go?
- **Run.** `run_it194.sh` on linbox01 (`tri_build15`): the hybrid path (`DIFF_VBD_IMPLICIT_DEVICE_STEP=0`, same direction kernels) with `DIFF_VBD_IMPLICIT_TRACE=1`. It prints ratio, step, energy and set sizes per Newton iteration (`results/t194_gy{32,16}.log`).
- **Result.** Over steps 7–20:

  | | Newton iterations | of them with ratio < 1e-3 | truncated (step < 1) | median ratio reduction per iteration below 1e-3 |
  |---|---|---|---|---|
  | 1/32 | 248 | 127 | 37 | 0.35 |
  | 1/16 | 230 | 119 | 25 | 0.29 |

  - **Example, step 10 at 1/32** (`t194_gy32.log`).
    - Full steps from iteration 2 on, with the active set fixed at 633.
    - The energy stops changing at iteration 7 (slope −2e-5).
    - The ratio then goes 5.6e-4 → 1.7e-4 → 9.0e-5 → 5.5e-6 → 1.5e-7 → 2.1e-8 → 6.1e-9. Each iteration costs 340–1,130 CG.
  - **Half the post-landing iterations are a linear tail at a fixed active set.** Truncation (15 % of iterations) is not the main cost.
- **Reading.** With a fixed active set, Newton should converge superlinearly. Two candidates:
  1. the CG forcing (rtol = √ratio);
  2. the Hessian: `tri_assemble` projects every elastic point Hessian onto the PSD cone (`project_snh`), while `newton_mk` uses exact Hessian-vector products and truncates CG at negative curvature.
- **Checks.** Counts and factors were recomputed from the two logs with a script. Accuracy: 1/32 COM 3.27e-3, 1/16 9.03e-3, no penetration.
- **Next step.** Iteration 195 tests the forcing, iteration 196 the Hessian.

## Iteration 195 — (b) a tighter CG forcing does not remove the tail (2026-12-19)

- **Question.** Does the linear tail come from the inexact-Newton forcing?
- **Change** (`newton.py`, `gpu.py`, `gpu_device.py`). `DIFF_VBD_IMPLICIT_FORCING_POW` (default 0.5): the CG relative tolerance is min(forcing_max, ratio^pow) in all three paths. The default is unchanged in value; `ratio ** 0.5` replaces `sqrt(ratio)`.
- **Run.** `run_it195.sh` on linbox01. Exponents 0.5, 0.75 and 1.0; the first, compiling, run of each case (`results/c195_warm_*`).
  - The timed passes were stopped: the Newton counts already answer the question, and cold-run times are not comparable.

  | first run of each | Newton | CG | total s (compiling) |
  |---|---|---|---|
  | gyroid 1/32, pow 0.5 / 0.75 / 1.0 | 416 / 383 / 372 | 175 k / 257 k / 382 k | 46.8 / 49.7 / 58.0 |
  | gyroid 1/16, pow 0.5 / 0.75 | 327 / 301 | 37.0 k / 44.1 k | 14.1 / 14.2 |
  | bowl 32, pow 0.5 / 0.75 | 495 / 449 | 89.5 k / 104.5 k | 30.2 / 31.1 |

  - Quadratic forcing (pow 1) removes only 11 % of the Newton iterations at 1/32, for 2.2× the CG.
  - Post-landing steps still take 15–18 iterations (`c195_warm_p1.0_gy32.log`).
- **Reading.** The tail is not the forcing. The default stays 0.5.
- **Next step.** Iteration 196: the exact elastic Hessian in the products (`DIFF_VBD_IMPLICIT_EXACT_HESS=1`, `gpu.py`).
  - It assembles with `tri_assemble` flag 4, the existing no-projection path.
  - The block-Jacobi preconditioner is built from the projected assembly, so it stays SPD.
  - The projected PCG already stops at p·Ap ≤ 0.

## Iteration 196 — (b) the exact elastic Hessian in the Newton products: superlinear tails, bowl −17 %, gyroid neutral; now the default (2026-12-19)

- **Question.** Does Newton converge superlinearly, in fewer iterations and less time, with the elastic point Hessians unprojected?
  - Until now `tri_assemble` projected every point Hessian onto the PSD cone (`project_snh`). `newton_mk` instead uses exact Hessian-vector products and truncates CG at negative curvature.
- **Change** (`gpu.py`, `GpuProblem.hessian_data`).
  - `DIFF_VBD_IMPLICIT_EXACT_HESS` assembles the products' matrix with `tri_assemble` flag 4, the existing no-projection path.
  - The block-Jacobi preconditioner comes from the projected assembly, so it stays SPD. That is a second assembly per Newton iteration.
  - The projected PCG stops at p·Ap ≤ 0.
  - The JAX reference (`newton.py`) keeps the projected Hessian.
- **Trace** (`results/t196_gy32_exact.log`, hybrid, 1/32).
  - Step 10's tail is now 1.1e-4 → 6.0e-4 → 8.9e-6 → 1.0e-5 → 2.9e-8 → 5.1e-11: superlinear, with the active set fixed (532).
  - Its opening phase (ratio 0.47 → 0.036) now includes three backtracked steps (0.5, 0.0625, 0.0625).
  - Window: 362 Newton and 145 k CG, against 419 and ~170 k with the projected Hessian (`t194_gy32.log`).
- **Timings** (`run_it196.sh`, linbox01).
  - Idle-gated; no run waited. One warm-up per case and setting first (discarded), then two interleaved passes. `results/c196_*`.

  | total s (pass 1 / 2) | projected (`x0`) | exact (`x1`) | Newton x0 → x1 | CG x0 → x1 |
  |---|---|---|---|---|
  | gyroid 1/32 | 38.3 / 34.4 | 34.8 / 36.9 | 416, 407 → 366, 373 | 185 k, 171 k → 142 k, 159 k |
  | bowl 32 | 18.0 / 16.1 | **15.2 / 13.1** | 455, 435 → 353, 330 | 78 k, 73 k → 56 k, 49 k |
  | gyroid 1/16 | 6.75 / 6.75 | 6.72 / 6.60 | 339, 344 → 324, 317 | 42 k, 38 k → 36 k, 34 k |

  - **Bowl:** −17 %, both exact runs faster than both projected ones, with 22 % fewer Newton iterations.
  - **Gyroid:** −1 % at both resolutions, within the spread. The 11 % fewer Newton iterations at 1/32 are paid for by the second assembly and the backtracks.
  - **Accuracy:** gyroid COM 3.27e-3 / 9.03e-3 and probes 3.24e-3 / 1.00e-2 against the reference, unchanged. COM moves ≤ 3.1e-6 (gyroid) and 1.8e-7 (bowl). No penetration.
  - **Smallest audit gap at 1/32:** 2.6e-8, against 2.7e-7 projected. Both are below the separation (4.7e-7) and above zero; the audit samples lie between the constrained ones.
- **Default.** `EXACT_HESS` is now on in the device and hybrid paths; `DIFF_VBD_IMPLICIT_EXACT_HESS=0` restores the projection.
  - `tests/test_implicit.py` on linbox01: 19 passed (48.6 s; `uv run … --extra cuda --extra dev`).
- **Checks.** Every number was recomputed from the files named.
- **Next step.** Iteration 197: one exact assembly, with the preconditioner from its diagonal blocks, eigenvalue-clamped (`tri_jacobi_psd`), instead of the second projected assembly.

## Iteration 197 — (b) one exact assembly with an eigenvalue-clamped block-Jacobi: −9 to −15 % in every case; now the default (2026-12-19)

- **Question.** With the exact Hessian (the default since iteration 196), can a single exact assembly replace the second, projected one that existed only to give an SPD preconditioner?
- **Change.**
  - `tri.cu`: `jacobi_psd_kernel` (FFI `tri_jacobi_psd`). Each 3×3 diagonal block of the exact assembly plus contact is symmetrised and diagonalised (`eig3`). Its eigenvalues are floored at 1e-6·max|λ| and inverted; fixed rows get the identity.
  - `gpu.py`, `GpuProblem.hessian_data`: `DIFF_VBD_IMPLICIT_ONE_ASSEMBLY` makes one `tri_assemble` with flag 2|4 plus contact, and `tri_jacobi_psd`, instead of the projected assembly plus `tri_jacobi` and a second exact assembly.
  - Build `tri_build16`.
- **Expectation.** One assembly (~10 % of the time in the iteration-190 profile) saved per Newton iteration. The Newton and CG counts stay the same if the clamped blocks precondition as well as the projected ones.
- **Timings** (`run_it197.sh`, linbox01).
  - Idle-gated; one run waited a minute for the load to settle (01:42). One warm-up per case and setting first (discarded), then two interleaved passes. `results/c197_*`, `results/it197.out`.

  | total s (pass 1 / 2) | two assemblies (`x0`) | one assembly (`x1`) | mean change | Newton x0 → x1 | CG x0 → x1 |
  |---|---|---|---|---|---|
  | gyroid 1/32 | 35.40 / 37.55 | **33.03 / 33.32** | −9.0 % | 374, 369 → 375, 378 | 152 k, 166 k → 160 k, 159 k |
  | bowl 32 | 12.41 / 14.84 | **11.84 / 11.19** | −15.5 % | 318, 349 → 343, 337 | 46 k, 55 k → 52 k, 50 k |
  | gyroid 1/16 | 7.43 / 6.59 | **6.12 / 6.23** | −11.9 % | 334, 311 → 319, 323 | 42 k, 35 k → 34 k, 36 k |

  - In each case both one-assembly runs are faster than both two-assembly runs.
  - The Newton and CG counts are unchanged within their run-to-run spread, so the gain is the cost per Newton iteration, as expected.
- **Accuracy** against `win21_gy64`.
  - Gyroid 1/32: COM 3.265e-3 / 3.266e-3 and probes rms 3.242e-3. Gyroid 1/16: COM 9.03e-3 and probes rms 1.001e-2. All unchanged from iteration 196.
  - COM moves at most 2.5e-7 (gyroid 1/32), 1.2e-7 (bowl) and 6.1e-7 (gyroid 1/16) between settings, pass 1.
  - No penetration. Smallest audit gaps: 1/32 9.1e-8 (`x0`) and 3.6e-7 (`x1`); 1/16 3.5e-7; bowl 5.0e-7. All above zero.
- **Equal-accuracy ratios** on linbox01, using the `newton_mk` times of iteration 193 on the same host (mk 48 3.5 s, mk 24 0.55 s):
  - 1/32 against mk 48: 33.2 s, **~9.5×** (35.7 s in iteration 193);
  - 1/16 against mk 24: 6.2 s, **~11×** (7.3 s).
- **Default.** `ONE_ASSEMBLY` is now on; `DIFF_VBD_IMPLICIT_ONE_ASSEMBLY=0` restores the two assemblies.
  - `tests/test_implicit.py` on linbox01 with `tri_build16`: 19 passed (49.4 s).
- **Checks.** Every number was recomputed from the `c197_*.jsonl` files with the iteration-196 metric. That metric reproduces iteration 196's `c196_x0_gy32_1` (COM 3.264e-3, probes 3.241e-3).
- **Next step.** Iteration 198: re-profile 1/32 with both defaults (exact Hessian, one assembly) to see where the time now goes. Then attack the largest share, which was the active-set factorisation (45 %) in iteration 190.

## Iteration 198 — (b) re-profile with the exact Hessian and one assembly: the landing step is half the window, and it factorises at T = 2048 with rank ≤ 211 (2026-12-19)

- **Question.** With both defaults (the exact Hessian since iteration 196, one assembly since 197), where does the h = 1/32 window's time go now?
- **Profile** (`run_prof198.sh`, linbox01, idle, gyroid 1/32, warm cache, command buffers off). It is `run_prof190.sh` with `tri_build16`. `results/p198a.log.gz`, `p198b.log`, `p198b_trace.json.gz`, `prof198.out`.
- **Per step, timed runs** (`c197_x1_gy32_{1,2}.log`, no profiling).
  - Step 6 (the landing) takes 16.69 / 15.19 s and step 5 4.12 / 4.23 s, of 33.5 s summed over steps 0–20. Together that is 61 %.
  - Steps 7–20 take 0.4–2.4 s each.
- **Per-call `tri_pchol`** (`p198a.log`).
  - Factorisation totals 14.7 s over the window: pivoted factor 11.4 s, r × r Cholesky 1.2 s (8.5 s in `p190a`), inverse 0.7 s (2.0 s), L·Lᵀ and GEMMs 1.4 s. Iteration 191's kernels removed most of the Cholesky and inverse; the pivoted factor is what is left.
  - Step 6 makes 1,490 factorisations, all at T = 2048, costing 8.8 s, against 16.0 s for the step under profiling. Their rank is 64–211, median 117.
  - Step 7 manages with T = 512 (rank 135–203), at 2.5 ms per call against 5.9 ms at T = 2048.
  - Step 5 overflowed twice, to T = 2048, during its opening, when its rank reached 756. Its first 20 % of calls carry 59 % of its 2.45 s factorisation time.
  - **Cause:** the next step's capacities come from the maximum use over the whole step (`usage`, the stats [13:16]). So step 5's opening peak sizes all of step 6, and the T = 2048 factor costs 2.4× the T = 512 one at the same rank.
- **Device trace of steps 10–12** (43 Newton iterations, 16,777 CG). Kernel time is 2.63 s within a 2.89 s span; in iteration 190 it was 3.77 s for 48 iterations.

  | kernel | s | calls | share |
  |---|---|---|---|
  | `pcgp_kernel` (projected PCG) | 1.10 | 245 | 42 % |
  | `pchol_panel_kernel` | 0.64 | 7,712 | 24 % |
  | `assemble_kernel` | 0.33 | 153 | 12.5 % |
  | `chol2_kernel` | 0.15 | 482 | 5.6 % |
  | `trinv2_kernel` | 0.10 | 482 | 3.6 % |
  | GEMMs, L·Lᵀ, pchol update | 0.11 | — | 4 % |

  - The PCG still costs ~65 µs per CG iteration, latency-bound as in iteration 190.
  - The factorisation as a whole is 38 % (45 % in iteration 190).
- **Reading.** The cheapest large gain is not a kernel. Sizing step 6 from what step 5 needed at its end, rather than at its peak, should save most of the T = 2048 premium, about 5 s of step 6's 8.8 s factorisation. A step that needs more overflows and resumes with larger capacities, as it does today.
- **Checks.** Every number was recomputed from the files named: the trace summed by kernel name over the GPU events, the profile per step and per call from `p198a.log`.
- **Next step.** Iteration 199: `DIFF_VBD_IMPLICIT_CAPS_LAST`, next-step capacities from the step's last Newton iteration, timed against the default.

## Iteration 199 — (b) next-step capacities from the last Newton iteration: no gain; the landing needs the large set capacity, only the factor capacity is oversized (2026-12-19)

- **Question.** Does sizing each step from its last Newton iteration, rather than from its maximum, remove step 6's T = 2048 premium (iteration 198)?
- **Change** (`gpu_device.py`, opt-in).
  - The `newton_step` stats gain [20:23]: the set size, near count and touched dofs of the last iteration. `usage` now holds the step maximum in [0:3] and the last iteration in [3:6].
  - `DIFF_VBD_IMPLICIT_CAPS_LAST=1` sizes the next step's `mcap`, `ncap` and `tcap` from [20:23] instead of [13:16].
  - The overflow path is unchanged: an overflowing step resumes with capacities jumped to its measured need.
- **Expectation.** Step 6 runs at T = 512, saving ~5 s, with at most one overflow and resume.
- **Timings** (`run_it199.sh`, linbox01).
  - Idle-gated; no run waited. One warm-up per case and setting first (discarded), then two interleaved passes. `results/c199_*`, `results/it199.out`.

  | total s (pass 1 / 2) | step maximum (`x0`) | last iteration (`x1`) | Newton x0 → x1 |
  |---|---|---|---|
  | gyroid 1/32 | 33.17 / 30.88 | 34.82 / 30.93 | 384, 361 → 370, 365 |
  | bowl 32 | 10.55 / 10.64 | 10.16 / 10.49 | 324, 325 → 320, 329 |
  | gyroid 1/16 | 6.43 / 6.89 | 6.81 / 6.42 | 318, 335 → 305, 327 |

  - No case resolves beyond the spread (gyroid 1/32 +2.6 %, bowl −2.5 %, gyroid 1/16 −0.7 % in the means).
- **Why** (`c199_x1_gy32_{1,2}.log`).
  - Step 5 now ends with capacities [256, 256, 256], so step 6 overflows three times: [512, 512, 512] → [1024, 1024, 1024] → [2048, 2048, 2048]. It finishes at T = 2048 as before, and the overflowed attempts are extra work.
  - In pass 2, one step was re-solved on the host (flag 4).
  - The overflow rule doubles all three capacities, and at 1024 it still overflows: step 6's opening needs a set capacity of ~2048 (`x0` reports 2048 after step 6). Its factor need is ≤ 320 touched dofs (`x0` sizes step 7 at T = 512 from step 6's maximum).
  - So iteration 198's reading needs a correction. The set capacity inherited from step 5 is needed; only the factor capacity is oversized.
- **Accuracy.** Unchanged: gyroid 1/32 COM 3.265e-3 to 3.266e-3, gyroid 1/16 9.03e-3, COM moves ≤ 9.0e-7. No penetration.
- **Checks.** Every number was recomputed from the `c199_*` files.
- **Next step.** Iteration 200: `DIFF_VBD_IMPLICIT_CAPS_LAST=2` takes only `tcap` from the last iteration and keeps `mcap` and `ncap` from the step maximum.

## Iteration 200 — (b) only the factor capacity from the last Newton iteration: gyroid 1/32 −23 %, 1/16 −11 %, bowl +7 %; now the default (2026-12-19)

- **Question.** With the set and near capacities kept from the step maximum, does taking only the factor capacity `tcap` from the last Newton iteration remove step 6's T = 2048 premium?
- **Change** (`gpu_device.py`). `DIFF_VBD_IMPLICIT_CAPS_LAST=2`: the next step's `tcap` comes from the last iteration's touched dofs (stats [22]). `mcap` and `ncap` come from the step maximum, as before.
- **Timings** (`run_it200.sh`, linbox01).
  - Idle-gated; no run waited. One warm-up per case and setting first (discarded), then two interleaved passes. `results/c200_*`, `results/it200.out`.

  | total s (pass 1 / 2) | step maximum (`x0`) | `tcap` from last iteration (`x2`) | mean change | Newton x0 → x2 |
  |---|---|---|---|---|
  | gyroid 1/32 | 31.73 / 32.08 | **25.22 / 24.07** | −22.8 % | 371, 365 → 381, 379 |
  | bowl 32 | 9.83 / 10.24 | 10.73 / 10.75 | +7.0 % | 318, 311 → 317, 317 |
  | gyroid 1/16 | 6.44 / 6.58 | **5.73 / 5.84** | −11.1 % | 335, 334 → 312, 323 |

- **Gyroid 1/32** (`c200_x2_gy32_1.log`).
  - Step 5 ends with capacities [16384, 16384, 256]. Step 6 then runs entirely at T = 256 with no overflow: 85 Newton iterations and 418 factorisations in 7.66 s.
  - With the step maximum, step 6 took 15.34 / 14.17 s at T = 2048. Step 6 halves, and every other step is unchanged.
- **Gyroid 1/16.** Step 6 takes 0.70 / 0.94 s against 1.29 / 1.32 s.
- **Bowl 32.**
  - Both `x2` runs are slower than both `x0` runs, by 0.5–0.9 s over 60 steps.
  - There is one more overflow (4 against 3, at steps 3–4). The extra time is spread at +0.1–0.2 s over a few early steps (5, 7, 8, 9, 37), with T ≤ 512 throughout.
  - Likely cause: an extra overflowed attempt plus loads of capacity shapes the `x0` path does not use. Not yet shown.
- **Accuracy.** Unchanged: gyroid 1/32 COM 3.265e-3 to 3.267e-3 and probes rms 3.242e-3; gyroid 1/16 COM 9.03e-3 and probes rms 1.001e-2. COM moves ≤ 4.5e-7 (gyroid 1/32), 2.1e-7 (gyroid 1/16) and 3e-12 (bowl). No penetration; smallest audit gap 3.6e-7 (`x2`, 1/32).
- **Default.** `CAPS_LAST=2` is now on; `DIFF_VBD_IMPLICIT_CAPS_LAST=0` restores the step maximum.
  - `tests/test_implicit.py` on linbox01 with `tri_build16`: 19 passed (49.6 s).
- **Equal-accuracy ratios** on linbox01, using iteration 193's `newton_mk` times on the same host:
  - 1/32 against mk 48: 24.6 s against 3.5 s, **~7.0×** (9.5× in iteration 197);
  - 1/16 against mk 24: 5.8 s against 0.55 s, **~10.5×** (11×).
- **Checks.** Every number was recomputed from the `c200_*` files with the iteration-196 metric.
- **Next step.**
  - The bowl's +7 %: separate the extra overflow from the capacity-shape loads.
  - Then step 6 itself: still 85 Newton iterations and 1,298 direction rounds, now 31 % of the 1/32 window.
  - Re-time `newton_mk` on linbox01 for the ratio table when the next change lands.

## Iteration 201 — (b) shrink the factor capacity only on a 4× drop: best in every case (gyroid 1/32 −29 %, 1/16 −9 %, bowl −1 %); now the default (2026-12-19)

- **Question.** Can the factor-capacity rule keep the landing's 2048 → 256 drop (iteration 200) without the bowl's +7 %?
- **Diagnosis of the bowl** (`c200_*_bowl32_1.log`).
  - The first step that runs on a capacity shape new to the process costs ~0.2 s more: 0.37–0.45 s against 0.12–0.15 s on the same steps.
  - Mode 2 adds two such shapes (11 against 9), from small shrinks: [256, 256, 512] → [256, 256, 256] at step 7, then T = 256 → 128 at step 9. Those two steps are the +0.22 s each.
- **Change** (`gpu_device.py`). `DIFF_VBD_IMPLICIT_CAPS_LAST=3` takes `tcap` from the last iteration only when that is at least 4× below the step maximum's `tcap`. Otherwise `tcap` comes from the maximum.
- **Timings** (`run_it201.sh`, linbox01).
  - Idle-gated; no run waited. One warm-up per case and setting first (discarded), then two interleaved passes over the three settings. `results/c201_*`, `results/it201.out`.

  | total s (pass 1 / 2), mean | maximum (`x0`) | mode 2 (`x2`) | mode 3 (`x3`) |
  |---|---|---|---|
  | gyroid 1/32 | 32.47 / 35.90, 34.19 | 23.98 / 25.50, 24.74 | **22.83 / 25.84, 24.34** |
  | bowl 32 | 10.37 / 10.70, 10.53 | 11.36 / 11.61, 11.49 | **10.64 / 10.11, 10.38** |
  | gyroid 1/16 | 6.48 / 6.83, 6.65 | 7.42 / 5.81, 6.61 | **5.92 / 6.11, 6.02** |

  - Against `x0`, mode 3 is −28.8 % on gyroid 1/32, −1.4 % on bowl and −9.5 % on gyroid 1/16. Mode 2 is −27.6 %, +9.1 % and −0.6 %.
  - Mode 2's 7.42 s at 1/16 includes a host re-solve of step 11 (flag 4, 1.64 s).
  - Mode 3's step 6 at 1/32 runs at T = 256: 5.59 / 8.27 s.
- **Host re-solves (flag 4)** occur sporadically in every setting: `c201_x0_gy32_2`, `c201_x2_gy16_1`, `c201_x3_gy32_1` (step 8), and earlier `c196_x0_gy32_1` and `c199_x1_gy32_2`. They are not specific to the capacity rule.
- **Accuracy.** Unchanged: gyroid 1/32 COM 3.264e-3 to 3.268e-3 and probes rms 3.241e-3 to 3.242e-3; gyroid 1/16 COM 9.03e-3 and probes rms 1.001e-2. COM moves ≤ 1.6e-6 against `x0`. No penetration; smallest audit gap 2.5e-7.
- **Default.** `CAPS_LAST=3` is now on (0: the step maximum; 2: always from the last iteration).
  - `tests/test_implicit.py` on linbox01 with `tri_build16`: 19 passed (49.7 s).
- **Equal-accuracy ratios** on linbox01, using iteration 193's `newton_mk` times: 1/32 against mk 48 24.3 s against 3.5 s, **~7×**; 1/16 against mk 24 6.0 s against 0.55 s, **~11×**.
- **Checks.** Every number was recomputed from the `c201_*` files.
- **Next step.**
  - Iteration 202: re-time `newton_mk` 24 and 48 interleaved with the device solver on linbox01, to refresh the ratio table with today's defaults on one host and day.
  - Then the capacity-shape loads (~0.2 s each, 7–10 per run) and the landing step's Newton count.

## Iteration 202 — (b) the equal-accuracy ratio table with today's defaults, one host and one session: ~8× at 1/32, ~11× at 1/16 (2026-12-19)

- **Question.** With the defaults of iterations 196–201 (exact Hessian, one assembly, `CAPS_LAST=3`), what are the equal-accuracy ratios against `newton_mk` when both are timed interleaved on the same idle GPU?
- **Runs** (`run_it202.sh`, linbox01, `tri_build16`).
  - Idle-gated; no run waited.
  - One warm-up per device case first, then three passes of device 1/32, device 1/16, and `newton_mk` (res 16–64, `contact_study.py` with `DIFF_VBD_NEWTON_MK_BUILD`).
  - `results/c202_*`, `results/it202.out`.
- **Results** (steps 0–20; errors against `win21_gy64`, whose own uncertainty is COM 4.21e-3 and probes rms 2.92e-3):

  | solver | total s (3 passes) | mean | COM error | probes rms |
  |---|---|---|---|---|
  | trilinear 1/32 | 25.52 / 28.34 / 27.56 | 27.14 | 3.265e-3 to 3.267e-3 | 3.241e-3 to 3.242e-3 |
  | `newton_mk` 48 | 3.411 / 3.284 / 3.395 | 3.36 | 1.890e-3 | 3.264e-3 |
  | trilinear 1/16 | 6.08 / 6.39 / 6.01 | 6.16 | 9.03e-3 | 1.001e-2 |
  | `newton_mk` 24 | 0.577 / 0.547 / 0.571 | 0.565 | 6.641e-3 | 1.074e-2 |

  - **1/32 against mk 48: ~8.1×.** It was ~10× on linbox01 in iteration 193, and ~13× on linbox03 in iteration 189.
  - **1/16 against mk 24: ~10.9×** (~13× in iteration 193).
  - The pairs stay matched on probes rms (3.24e-3 against 3.26e-3; 1.00e-2 against 1.07e-2). Both COM errors of the 1/32 pair are within the reference's uncertainty.
  - The `newton_mk` times reproduce iteration 193's (mk 48 3.60 / 3.35 s, mk 24 0.57 / 0.52 s), so the host is comparable across the day.
  - The device 1/32 times sit at the upper end of iteration 201's mode-3 runs (22.8 / 25.8 s): the run-to-run spread is ~±10 %.
- **Checks.** Every number was recomputed from the `c202_*` files; each `newton_mk` line is parsed per resolution from its jsonl.
- **Next step.** Iteration 203: the capacity-shape loads. A run uses 7–10 shapes at ~0.2 s each, ~1.5–2 s of the 1/32 window and more on the bowl. Options: pre-load the shapes the step is likely to need on a background thread, or snap capacities to fewer sizes. After that, the landing step's ~75–85 Newton iterations.

## Iteration 203 — (b) each new capacity shape retraces `newton_step` (~0.25 s); shrinking the set capacity only on 4× drops: gyroid 1/16 −13 %, bowl −4 %; now the default (2026-12-19)

- **Question.** What does a capacity shape new to the process cost, and can fewer shapes recover it?
- **Diagnosis** (`d203_lc16.{log,jsonl}`, gyroid 1/16, defaults, `JAX_LOG_COMPILES=1`, linbox01, idle).
  - Each new (mcap, ncap, tcap) shape costs 0.09–0.16 s tracing `newton_step`, ~0.09 s lowering to MLIR, and 0.035 s loading the executable from the persistent cache.
  - The cache skips only the compilation. Tracing and lowering are Python work on the critical path.
  - In this 5.86 s run, `newton_step`'s trace-lower-load path took 1.59 s in steps 0–20, and other small jits 0.32 s.
  - The capacity sequences (`d203_lc16.log`, `c201_x3_gy32_1.log`) show the set capacity halving after the landing: 2048 → 1024 → 512 → 256 at 1/32, 4096 → 1024 → 512 → 256 at 1/16. Each halving is a new shape.
- **Change** (`gpu_device.py`). `DIFF_VBD_IMPLICIT_CAPS_HYST`: the next step's set and near capacity shrinks only when the need falls to ≤ 1/4 of the current one. Growth and overflow are unchanged, and `tcap` keeps the mode-3 rule of iteration 201. A larger set capacity only sizes index arrays, not the factorisation.
- **Timings** (`run_it203.sh`, linbox01).
  - Idle-gated; no run waited. One warm-up per case and setting first (discarded), then two interleaved passes. `results/c203_*`, `results/it203.out`.

  | total s (pass 1 / 2), mean | default (`x0`) | hysteresis (`x1`) | mean change | distinct shapes x0 → x1 |
  |---|---|---|---|---|
  | gyroid 1/32 | 23.86 / 24.52, 24.19 | 25.66 / 24.19, 24.93 | +3.1 % (spread) | 9 → 7 |
  | bowl 32 | 10.48 / 10.34, 10.41 | **9.95 / 10.11, 10.03** | −3.6 % | 8 → 8 |
  | gyroid 1/16 | 6.29 / 6.23, 6.26 | **5.25 / 5.56, 5.41** | −13.6 % | 7 → 5 |

  - At 1/16, both hysteresis runs are faster than both default runs, by more than the two saved shapes (~0.5 s) alone. They also took fewer Newton iterations (309, 314 against 322, 320), within the usual spread of counts.
  - On the bowl, both hysteresis runs are faster, but by less than the spread.
- **Accuracy.** Unchanged: gyroid 1/32 COM 3.265e-3 and probes rms 3.241e-3 to 3.242e-3; gyroid 1/16 COM 9.03e-3 and probes rms 1.001e-2. COM moves ≤ 3.9e-7.
- **One penetrating audit sample** (`c203_x1_gy32_1`).
  - Step 7 has a minimum audit gap of −3.35e-8, 7e-6 d_hat below the surface. The other hysteresis run's minimum is +4.6e-7; the default runs' minima are 1.4e-7 and 1.9e-7.
  - Over the 100 earlier gyroid 1/32 runs at band 10 (`c18x`–`c20x`), the smallest audit gaps were +2.6e-8 (`c196_x1_gy32_2`) and +4.3e-8. Penetration occurred only at band 30 (`c187_gy32_n30{a,b}`, 6 and 9 samples, to −3.4e-7).
  - The capacities only size arrays: the same set, factors and steps are computed, and the run-to-run spread of COM is of the same order (2e-7).
  - **Reading:** the minimum audit gap at 1/32 has a tail near zero, and this run crossed it. Audit samples lie between the constrained samples and are not themselves constrained (as in iterations 180 and 187). This is recorded as an open robustness item, not attributed to the change.
- **Default.** `CAPS_HYST` is now on; `DIFF_VBD_IMPLICIT_CAPS_HYST=0` restores the plain rule.
  - `tests/test_implicit.py` on linbox01: 19 passed (49.8 s).
- **Checks.** Every number was recomputed from the `c203_*` files and `d203_lc16.log`.
- **Next step.**
  - The audit tail: measure how often and how deep the minimum audit gap at 1/32 crosses zero over repeated runs. If it recurs, consider a margin on the constrained separation, or audit-driven sample refinement.
  - Then the remaining trace cost (~1.3 s per 1/16 run): background tracing of the likely next shape, or fewer static shapes.

## Iteration 204 — (b) the landing under today's defaults, per Newton iteration: two failure modes, neither caused by the exact Hessian; `TARGET_FRAC` 0.5 is still best (2026-12-19)

- **Question.** Why does the h = 1/32 landing (step 6) still take ~75–85 Newton iterations, and does the exact Hessian (iteration 196) play a part?
- **Change** (`gpu_device.py`, opt-in, no numerical change). `DIFF_VBD_IMPLICIT_TRACE_ITER` prints, per Newton iteration on the device (`jax.debug.print`): the ratio before and after, the feasible and accepted step, the line-search count, the redo flag, the direction rounds, CG, and the set size.
- **Runs** (linbox01, idle, gyroid 1/32, steps 0–7, defaults unless noted; `results/t204_gy32*.{log,jsonl}`).
  - **Default** (`t204_gy32.log`): step 6 makes 83 Newton iterations (76 in the final attempt, after one overflow).
  - Of the final attempt's 76 iterations, the classification script (``results/land204.py`) counts:
    - **(A) 46:** the targeted direction is non-descent and is redone without targets. The redone direction is then truncated by feasibility to a step of 0.003–0.07, cutting the ratio by ~1 % per iteration. This is the mechanism of iteration 185: far points outside the near band are not in the redone direction's set and stop it.
    - **(B) 19:** the targeted direction is descent with a feasible full step, but Armijo backtracks 8–12 times, to a step of 5e-4 to 8e-3, with no progress.
  - The line search makes 239 energy evaluations in 76 iterations; there are 1,196 direction rounds and 59 k CG.
  - **Projected Hessian** (`DIFF_VBD_IMPLICIT_EXACT_HESS=0`, `t204_gy32_proj.log`): step 6 makes 81 Newton iterations, with the same two modes (A 47, B 21 over its two attempts). So neither mode comes from the exact Hessian.
  - **`TARGET_FRAC`**, the fraction of its gap to the separation an added far point is moved (`t204_gy32_tf*.log`):

    | `TARGET_FRAC` | step 5 Newton | step 6 Newton | step 7 Newton |
    |---|---|---|---|
    | 0.25 | 34 | 95 | 25 |
    | **0.5 (default)** | 33 | **83** | 21 |
    | 0.75 | 32 | 83 | 19 |
    | 1.0 | 58 | 103 | 18 |

    1.0 now runs without the capacity failure of iteration 185 (fixed by iteration 188) but is slower. 0.5 stays.
- **Reading.** Both modes are features of the working-set treatment of far points, under either Hessian. The near band, which decides which points are held rather than targeted, is the lever that moved them before (iteration 185: band 100 took step 6 from 122 to ~50 Newton iterations).
  - Band 100 was rejected in iteration 187 because the bowl slowed by 29 %. That was before the factor-capacity rules (iterations 200–203), which may have been where the bowl's time went.
- **Checks.** Iteration counts were taken from the `step` lines and the per-iteration lines of the files named.
- **Next step.** Iteration 205: re-time `NEAR_MULT` 10 against 100 (and 30, for its audit gaps) with today's defaults on the gyroid 1/32 and 1/16 and the bowl. Check accuracy against the reference and the bowl's band-10 answer.

## Iteration 205 — (b) the near band re-timed with today's defaults: 100 still trades the bowl (+35 %) for the gyroid (−26 %); 10 stays (2026-12-19)

- **Question.** With the defaults of iterations 196–203, is a wider near band (iteration 185) now faster on both scenes at equal accuracy?
- **Runs** (`run_it205.sh`, linbox01).
  - `DIFF_VBD_IMPLICIT_NEAR_MULT` 10, 30, 100. Idle-gated; no run waited. One warm-up per case and setting first (discarded), then two interleaved passes. `results/c205_*`, `results/it205.out`.

  | total s (pass 1 / 2), mean | band 10 (default) | band 30 | band 100 |
  |---|---|---|---|
  | gyroid 1/32 | 24.25 / 26.46, 25.36 | 20.95 / 22.95, 21.95 (−13 %) | **18.77 / 18.62, 18.69 (−26 %)** |
  | bowl 32 | **10.12 / 9.51, 9.81** | 11.77 / 11.51, 11.64 (+19 %) | 13.89 / 12.58, 13.24 (+35 %) |
  | gyroid 1/16 | 6.07 / 5.85, 5.96 | 5.35 / 5.66, 5.50 (−8 %) | 5.48 / 5.16, 5.32 (−11 %) |

- **Accuracy.**
  - Gyroid 1/32 COM against the reference: 3.266e-3 (band 10), 3.254e-3 (30), 3.218e-3 (100). Probes rms: 3.241e-3, 3.243e-3, 3.255e-3–3.259e-3. All are within the reference's uncertainty (4.21e-3 / 2.92e-3).
  - COM moves against band 10: ≤ 1.4e-5 (30) and 5.6e-5 (100) at 1/32; 1.5e-5 on the bowl at band 100.
  - **Band 30 again has one penetrating audit sample** (`c205_x30_gy32_2`, −1.4e-7), as in iteration 187. Bands 10 and 100 have none in these runs.
- **Why the bowl slows** (`c205_x{10,100}_bowl32_1.log`).
  - Newton counts are about the same (312 / 293 against 319 / 311).
  - Every step from the landing on makes 3–5× more active-set factorisations at band 100: 12–22 against 4–10 at rest. Pruning the multipliers runs over a near set that holds every point within 100 separations of the bowl.
  - The factor-capacity rules of iterations 200–203 did not change this.
- **Decision.** Band 10 stays the default. Band 100 would buy the yardstick scene with the other scene.
- **Checks.** Every number was recomputed from the `c205_*` files.

## Iteration 206 — (b) a separate, wider near band for the direction rounds alone: the device stalls; failed (2026-12-19)

- **Question.** Can the landing's gain from the wide band (it removes mode A, iteration 204) be had without the bowl's pruning cost? The idea is a wide band only in the direction rounds, keeping band 10 for the active set and its multipliers.
- **Change** (`gpu_device.py`, opt-in, default off). `DIFF_VBD_IMPLICIT_DIR_NEAR_MULT` replaces `NEAR_MULT` in the direction's crossing test and in its rhs choice (held at the gap, rather than targeted). `active_set` keeps `NEAR_MULT`.
- **Runs** (linbox01, idle, gyroid 1/32, steps 0–7, defaults otherwise; `results/t206_dn{100,30}.{log.gz,jsonl}`).
  - Band 100 in the direction: steps 5, 6 and 7 each end with flag 4 (no progress) and are re-solved on the host: 17.6, 46.2 and 41.2 s.
  - Band 30: the same, with 10.6, 38.9 and 57.7 s.
- **Reading.** Points held in the direction but absent from the active set make the two disagree about which constraints bind. The Newton iteration then stops making progress. The switch is kept, default off, as a record.
- **Next step.**
  - The landing needs a structural change rather than a band.
  - Option 1: carry the previous Newton iteration's held set into the next direction's starting set, so the rounds do not rebuild it.
  - Option 2: make the bowl's pruning cheaper, so that band 100 pays on both scenes. The pruning factorisations at band 100 are rank-deficient least squares over a large, mostly slack near set; dropping slack points by their gap before pruning would shrink it.
  - Option 2 is the measurable one. Iteration 207 counts the bowl's pruning rounds and set sizes at band 100.

## Iteration 207 — (b) slack points left out of the pruning at band 100: the device stalls; failed, run stopped early (2026-12-19)

- **Question.** At band 100 the bowl's pruning re-examines hundreds of slack points every Newton iteration (iteration 205). Can starting them dead keep band 100's gyroid gain without the bowl's cost?
- **Change** (`gpu_device.py`, opt-in, default off). With `DIFF_VBD_IMPLICIT_PRUNE_SLACK=k`, the points the previous active-set evaluation dropped whose gap is ≥ k · sep start the next pruning dead, through `active_set`'s `excl`. There is no cold fallback (the warm pruning of iteration 190 lost its time there). Points nearer than k · sep are always re-examined.
- **Runs** (`run_it207.sh`, linbox01, idle). Warm-ups of band 10, band 100, and band 100 with `PRUNE_SLACK=10`. `results/c207_warm_*`, `results/it207.out`.
  - **Band 100 + slack 10, gyroid 1/32** (`c207_warm_b100s_gy32`): 16 of the 21 steps end with flag 4 (no progress) and are re-solved on the host. Total 53.21 s, against 19.31 s for band 100 and 23.92 s for band 10 in the same warm-up pass.
  - The KKT residual, computed without the excluded points, does not fall to the tolerance. The stall test then fires.
- **Stopped early.** Band 10 against band 100 was already timed in iteration 205, so the rest of the run would add nothing. I stopped my own script and its last run (`c207_warm_b100s_gy16`, partial, deleted) at 04:33. No other user's process was touched, and the GPU was left idle.
- **Reading.** Two attempts to separate the wide band's effect on the direction from its effect on the active set (iterations 206 and 207) both make the device stall. The landing's mode A and the pruning cost are coupled through which points the active set holds.
- **Next step.**
  - Stop tuning the band.
  - The remaining per-step costs at band 10 are the PCG (~42 % of kernel time after the landing, ~65 µs per CG iteration, latency-bound; iterations 190 and 198) and the pivoted factor.
  - Iteration 208: profile one post-landing Newton iteration's launch count and synchronisations, to size a fused, persistent PCG kernel. `newton_mk`'s megakernel is the model.

## Iteration 208 — (b) projected PCG with 9 grid syncs per iteration instead of 12: 66 against 77 µs per CG iteration; now the default (`tri_build18`) (2026-12-19)

- **Question.** The projected PCG is ~42–47 % of kernel time after the landing, and latency-bound at ~12 grid syncs per CG iteration (iterations 190 and 198). Can syncs be removed without changing the iterates?
- **Change** (`cuda/tri.cu`, `pcgp_kernel`).
  - **H p is no longer projected.** The residual enters only through P r: z = P M P r, and r·z = (P r)·z because z lies in the null space. So r can carry its range component, with the stop test on |P r| (`tmp` after its projection). This saves two syncs.
  - **p·Hp is summed in the product loop.** Each thread owns its rows, so no sync is needed between the product and the dot. This saves one sync.
  - The result is 9 syncs per iteration, with the same iterates in exact arithmetic.
  - Built as opt-in `DIFF_VBD_PCGP_NOAP` in `tri_build17`, then made the default in `tri_build18`; `DIFF_VBD_PCGP_FULLAP=1` restores the projection.
- **Tests** (linbox01). `tests/test_implicit.py`: 19 passed with `tri_build17`, both off and on (56.8 / 56.5 s), and 19 passed with `tri_build18` (53.1 s).
- **Window timings** (`run_it208.sh`, linbox01, `tri_build17`).
  - Idle-gated; no run waited. One warm-up per case and setting first (discarded), then two interleaved passes. `results/c208_*`, `results/it208.out`.

  | total s (pass 1 / 2), mean | 12 syncs (`p12`) | 9 syncs (`p9`) | CG p12 → p9 |
  |---|---|---|---|
  | gyroid 1/32 | 26.67 / 27.83, 27.25 | 25.32 / 23.28, 24.30 (−10.8 %) | 155 k, 158 k → 150 k, 150 k |
  | bowl 32 | 10.36 / 10.50, 10.43 | 10.52 / 10.88, 10.70 (+2.6 %) | 44 k, 45 k → 45 k, 46 k |
  | gyroid 1/16 | 6.77 / 5.67, 6.22 | 5.84 / 5.77, 5.80 (−6.6 %) | 42 k, 36 k → 36 k, 35 k |

  - `c208_p12_gy32_2` includes a host re-solve (flag 4), so the 1/32 difference is partly that.
  - The bowl difference is within the spread. The window timings alone do not resolve the change.
- **Per CG iteration** (device traces of steps 10–12, gyroid 1/32, `tri_build17`; `results/p208_{p12,p9}_trace.json.gz`, `p208_*.log.gz`).
  - `pcgp_kernel`: 1.147 s over 14,864 CG iterations (77 µs each) with 12 syncs, against 1.505 s over 22,855 (66 µs each) with 9. That is **−15 % per CG iteration**.
  - The two traces follow different trajectories (more CG in the 9-sync run), so only the per-iteration cost compares.
- **Accuracy.** Unchanged: gyroid 1/32 COM 3.264e-3 to 3.266e-3 and probes rms 3.241e-3; gyroid 1/16 COM 9.03e-3 and probes rms 1.001e-2. COM moves ≤ 1.7e-6. No penetration.
- **Checks.** Every number was recomputed from the `c208_*` and `p208_*` files. CG totals are summed from the `step` lines.
- **Next step.**
  - The PCG still costs ~66 µs per iteration at 9 syncs; a sync costs ~5 µs here.
  - Iteration 209: a pipelined (Ghysels–Vanroose-type) projected PCG, with one combined reduction per iteration, would roughly halve the remaining syncs. Check it against the current kernel by the per-iteration trace and by accuracy.

## Iteration 209 — (b) a tighter inexact-Newton forcing cap: fewer Newton iterations on the gyroid, but host re-solves and penetrating audit samples on the bowl; 0.5 stays (2026-12-19)

- **Question.** Each step opens with full Newton steps that only halve the ratio, while CG stops after 2–9 iterations under the cap `forcing_max` = 0.5 (`t204_gy32.log`). A contact Newton iteration costs ~900 CG iterations. Does a tighter cap pay? Iteration 195 changed only the exponent, not the cap.
- **Change** (`newton.py`). `NewtonOptions.forcing_max` reads `DIFF_VBD_IMPLICIT_FORCING_MAX` (default 0.5, unchanged), for all three paths.
- **Runs** (`run_it209.sh`, linbox01, `tri_build18`).
  - Caps 0.5, 0.1 and 0.01. One warm-up per case and setting first (discarded), then two interleaved passes. One warm-up waited 2 minutes for a load burst from another user's processes (no GPU use).
  - `results/c209_*`, `results/it209.out`.

  | total s (pass 1 / 2) / Newton | cap 0.5 (default) | cap 0.1 | cap 0.01 |
  |---|---|---|---|
  | gyroid 1/32 | 37.46 / 26.29 (370, 365) | 28.95 / 19.74 (338, 271) | 29.56 / 33.07 (222, 301) |
  | bowl 32 | **10.10 / 10.37** (314, 315) | 63.06 / 66.57 (380, 377) | 15.46 / 17.35 (252, 259) |
  | gyroid 1/16 | 5.42 / 5.57 (318, 315) | 5.60 / 5.33 (282, 270) | 5.60 / 5.42 (213, 210) |

  - `c209_f05_gy32_1` includes a host re-solve (flag 4), which accounts for its 37.46 s.
- **Robustness.**
  - **Cap 0.1 on the bowl:** 15 steps end with flag 4 and are re-solved on the host, in both runs. Every run has 160 penetrating audit samples, minimum gap −5.82e-6 (1.2e-3 d_hat), from step 4 (first contact) on.
  - **Cap 0.01:** the bowl has 2 host re-solves per run and 56 penetrating samples (−2.79e-6). One gyroid 1/32 run has 16 penetrating samples (−1.97e-7). One cap-0.1 gyroid 1/32 run has 1 (−5.6e-8).
  - Cap 0.5 has none in these runs.
- **Accuracy where nothing penetrates.** Gyroid COM against the reference is unchanged (3.264e-3 to 3.267e-3 at 1/32; 9.03e-3 at 1/16).
- **Decision.** 0.5 stays.
- **Open robustness item.**
  - At cap 0.1, the bowl's first-contact step is re-solved on the host, and the samples between the constrained ones then sit up to 5.8e-6 below the surface for the rest of the run.
  - So the depth of audit penetration depends on the inexact solve, not only on the sample spacing. That belongs with the audit tail of iteration 203, for the P4 bounds.
- **Checks.** Every number was recomputed from the `c209_*` files.
- **Next step.** The single-scene tuning levers (band, forcing, targets) are exhausted at equal robustness. The remaining (b) work is kernel-level: the PCG's 9 syncs and the pivoted panel. Iteration 210: one combined reduction per projected-PCG iteration.

## Iteration 210 — (b) a 5-sync projected PCG: −3 % per CG iteration; the PCG is bandwidth-bound, not sync-bound (2026-12-19)

- **Question.** Does cutting the projected PCG from 9 grid syncs per iteration to 5 make CG iterations proportionally cheaper?
- **Change** (`cuda/tri.cu`, `pcgp5_kernel`, opt-in `DIFF_VBD_PCGP_SYNC5`; `gpu.py` workspace 15n+16+Rp → 20n+16+2Rp). The same iterates as the 9-sync kernel in exact arithmetic, reorganised into five phases:
  - **A:** update x and the next residual into a second buffer, and form Q^T (r − α Hp)[idx] from the old buffer, with no sync in between.
  - **B:** per node, P r through a dof → row inverse map, |P r|², and the block-Jacobi product.
  - **C:** Q^T z[idx].
  - **D:** finish z and form r·z.
  - **E:** compute H z, then p = z + βp, Hp = Hz + βHp by recurrence, and p·Hp.
  - The first build (`tri_build19`) applied the projection correction per thread, with uncoalesced reads of q's rows. The second (`tri_build20`) has the warp compute each touched dof's correction cooperatively (lane-strided rows, shuffle reduction).
- **Tests.** `tests/test_implicit.py` on linbox01: 19 passed with `tri_build19`, both off and on, and with `tri_build20` on.
- **Per CG iteration** (device traces of steps 10–12, gyroid 1/32, linbox01, idle; `results/p210_*`, `p210b_*`).

  | build | 9 syncs (`pcgp_kernel`) | 5 syncs (`pcgp5_kernel`) |
  |---|---|---|
  | `tri_build19` (per-thread correction) | 1.684 s / 25,547 CG = 65.9 µs | 1.023 s / 14,484 CG = 70.6 µs |
  | `tri_build20` (warp correction) | 1.150 s / 17,353 CG = 66.3 µs | 1.045 s / 16,301 CG = 64.1 µs |

  - The coalesced 5-sync kernel is 3 % cheaper per iteration; the uncoalesced one was 7 % dearer.
  - Accuracy is unchanged: COM 3.265e-3 to 3.266e-3 against the reference, no penetration. The 21-step totals in these profiled runs are 29.40 s (9 syncs) and 28.38 s (5 syncs), each with one profiled window.
- **Reading.** Grid syncs on this GPU (RTX 4090) cost well under the ~5 µs assumed in iteration 208.
  - A CG iteration's time is the 3×3-block matrix read: ~16 k nodes × ~27 blocks × 72 bytes ≈ 31 MB of doubles per product at ~1 TB/s, ≈ 30 µs, plus the vectors.
  - The PCG is bandwidth-bound. The 5-sync kernel stays opt-in.
- **Checks.** Kernel times are summed by name over the traces' GPU events; CG counts are summed from the `step` lines (field 6).
- **Next step.** Iteration 211: the CG products from a float32 copy of the matrix values, with double vectors and accumulation. That halves the dominant traffic.
  - The Newton gradient and its convergence test stay in double, so only the inexact direction changes. Its relative tolerance is ratio^0.5 ≥ 1e-6 in practice.

## Iteration 211 — (b) float32 block values for the CG products: no faster per CG iteration; the PCG is not bandwidth-bound either (2026-12-19)

- **Question.** If a CG iteration is the matrix read (iteration 210), do float32 block values with double vectors and accumulation make it cheaper?
- **Change** (`cuda/tri.cu`, `gpu.py`, opt-in `DIFF_VBD_IMPLICIT_PCGP_F32`; build `tri_build21`).
  - `row_product` is templated on the value type. `tri_pcgp` takes a float32 copy of the values (`vals.astype(float32)`, or an empty buffer when off), and both PCG kernels read it when present.
- **Tests.** `tests/test_implicit.py` on linbox01 with `tri_build21`: 19 passed, both off and on.
- **Per CG iteration** (device traces of steps 10–12, gyroid 1/32, linbox01, idle; `results/p211_{d,f}*`).
  - Double: 1.231 s over 18,413 CG iterations, 66.9 µs each.
  - Float32: 1.217 s over 15,270, 79.7 µs each.
  - 21-step totals: 36.85 / 36.94 s, both runs profiled.
  - Accuracy: COM 3.265e-3 / 3.266e-3 and probes rms 3.241e-3 against the reference; no penetration.
- **Reading.** Halving the matrix bytes does not make a CG iteration cheaper, so iteration 210's "bandwidth-bound" reading was wrong. What fits both results is the projection's first phase, w = Q^T v[idx]:
  - It runs as one thread per constraint column r, each looping serially over all T touched dofs. With R ≈ 100–200 and T ≈ 256–512 after the landing, that is a few hundred dependent loads on ~R threads, 2–3 times per CG iteration.
  - It is latency-bound, and neither fewer syncs nor fewer matrix bytes touch it. The float32 switch stays opt-in.
- **Next step.** Iteration 212 (`tri_build22`, opt-in `DIFF_VBD_PCGP_WPROJ`): warp-per-column phase 1 (lanes over t, shuffle-reduced), with T/32 serial steps instead of T. Measured by the same per-iteration trace.

## Iteration 212 — (b) warp-per-column projection phase 1: −27 % per CG iteration, window −4 to −9 %; made the default (2026-12-19)

- **Question.** Is the projection's serial phase 1 (iteration 211's hypothesis) what a CG iteration waits on? If so, does one warp per column instead of one thread make the PCG cheaper?
- **Change** (`cuda/tri.cu`, `project_v`; build `tri_build22`, opt-in `DIFF_VBD_PCGP_WPROJ`).
  - In w = Q^T v[idx], each constraint column is now reduced by a warp: lanes stride over the T touched dofs and a shuffle sums the result. That is T/32 dependent steps instead of T.
- **Tests.** `tests/test_implicit.py` on linbox01 with `tri_build22` and WPROJ=1: 19 passed.
- **Per CG iteration** (device traces of steps 10–12, gyroid 1/32, linbox01, idle; `results/p212_{d,w}*`).
  - Default: `pcgp_kernel` 0.755 s over 13,848 CG iterations, 54.5 µs each.
  - Warp phase 1: 1.007 s over 25,332, 39.8 µs each, **−27 %**.
  - Accuracy in both: COM 3.265e-3 against the reference, no penetration.
  - The default's 54.5 µs is below iteration 211's 66.9 µs. The profiled windows take different paths (T and R differ), so only the within-pair ratio counts.
- **Window timing** (`cuda/run_it212.sh`, linbox01, idle throughout with no WAIT lines; a warm-up per case and setting, then 2 interleaved passes; `results/c212_*`). The table gives the mean total, with the two passes in parentheses.

  | case | default | warp phase 1 | change |
  |---|---|---|---|
  | gyroid 1/32, 21 steps | 24.05 s (23.86, 24.25) | 23.03 s (22.32, 23.74) | −4.2 % |
  | bowl 1/32, 60 steps | 10.39 s (10.84, 9.93) | 9.67 s (10.02, 9.33) | −6.9 % |
  | gyroid 1/16, 21 steps | 5.62 s (5.80, 5.44) | 5.11 s (5.08, 5.15) | −9.1 % |

  - Every warp pass beats both default passes on gyroid 1/16. On the other two cases each warp pass beats its paired default pass.
  - On gyroid 1/32 the warp runs took more CG iterations (163–168 k against 148–155 k). That is path variation from the inexact solve, so the per-iteration gain shows only partly in the total.
  - Accuracy: COM 3.265e-3 to 3.267e-3 at 1/32 and 9.03e-3 at 1/16, unchanged. dCOM between settings is ≤ 2.4e-6. No penetration, and min gaps lie between 2.7e-7 and 2.1e-6.
- **Reading.** Iteration 211's hypothesis holds: the serial column reduction was the largest latency term in a CG iteration. The window gain is smaller than the per-iteration gain because PCG is about 35 % of kernel time in the window; the panel Cholesky (~27 %) and assembly (~14 %) make up most of the rest.
- **Decision.** Warp phase 1 is the default: `tri.cu` reads `DIFF_VBD_PCGP_SERIALPROJ=1` to restore the serial loop. It is rebuilt as `tri_build23`. `tests/test_implicit.py` on linbox01 with `tri_build23`: 19 passed (53 s).
- **Checks.** Totals, Newton and CG counts, gaps, penetration and accuracy come from the `.jsonl` summaries via the analysis script. Per-iteration times come from the trace kernel sums and the `step 1[0-2]` lines (field 6).
- **Next step.** The panel Cholesky (`pchol_panel_kernel`, ~27 % of kernel time, 7–8 k launches in three steps) is now the second-largest term. Profile whether its launch count or its per-launch time dominates.

## Iteration 213 — (b) grid-wide panel Cholesky: −65 % per panel call; window −11 % at gyroid 1/32, −7 % at 1/16, bowl unchanged; made the default (2026-12-19)

- **Question.** After iteration 212 the panel Cholesky is the second-largest kernel term. Is that launch count or per-launch time? If the time is in the one-block panel, does spreading the panel over the grid remove it?
- **Diagnosis** (the iteration-212 traces, `results/p212_{d,w}_trace.json.gz`, per-launch durations).
  - The ~13 k launches that return at once after the stop test cost ~0.025 s in total, so the launch count is not the problem.
  - ~976 panel launches of ~310 µs each (32 pivots, ~9.7 µs per pivot) carry ~0.30 s of the ~0.33 s of device panel time. All of it runs on one SM, as one block of up to 1024 threads.
- **Change** (`cuda/tri.cu`, `pchol_gpanel_kernel`; build `tri_build24`, opt-in `DIFF_VBD_PCHOL_GPANEL`).
  - A cooperative kernel replaces each one-block panel launch, with the same launch sequence, pivot rule and stop test.
  - One row per thread, 64 rows per block (T = 2048 → 32 blocks). Each row's panel entries sit in registers, as in `pchol_panel2_kernel`.
  - Per pivot: a block argmax writes double-buffered partials to device memory. One grid sync follows, then every block reduces the partials in the same order (same pivot and stop decision everywhere). Row p of L is read into shared memory with `__ldcg`.
  - The partials live in the factorisation's X workspace, after the state.
  - The `tri_pchol_l` path keeps the one-block panel.
- **Tests.** `tests/test_implicit.py` on linbox01 with `tri_build24` and GPANEL=1: 19 passed.
- **Per call** (device traces of steps 10–12, gyroid 1/32, linbox01, idle; `cuda/run_prof213.sh`, `results/p213_{d,g}*`).
  - One-block panel: 0.624 s over 7,520 calls, 83.0 µs each, 28.5 % of kernel time.
  - Grid panel: 0.194 s over 6,768 calls, 28.7 µs each, 11.8 %, **−65 % per call**.
  - Kernel time for the three steps: 2.187 → 1.649 s.
  - The profiled totals (32.41 / 22.44 s) are not comparable: the first run compiled the new build (step 0 took 1.84 s against 0.46 s).
  - Accuracy: COM 3.265e-3 / 3.267e-3.
  - **The one-block (default) profiled run had one penetrating audit sample, at step 7 (gap −1.58e-8).** This is the audit-gap tail of iteration 203 again, under the default solver. It stays an open robustness item for P4.
- **Window timing** (`cuda/run_it213.sh`, linbox01, idle throughout with no WAIT lines, 18 of 18 RUN_OK; a warm-up per case and setting, then 2 interleaved passes; `results/c213_*`). The table gives the mean total, with the two passes in parentheses.

  | case | one-block panel | grid panel | change |
  |---|---|---|---|
  | gyroid 1/32, 21 steps | 20.66 s (21.24, 20.09) | 18.36 s (18.33, 18.39) | −11.2 % |
  | bowl 1/32, 60 steps | 9.94 s (9.86, 10.02) | 9.96 s (9.93, 9.98) | +0.2 % |
  | gyroid 1/16, 21 steps | 5.33 s (5.58, 5.08) | 4.97 s (5.30, 4.63) | −6.8 % |

  - At gyroid 1/32 both grid passes beat both one-block passes, despite 154–161 k CG iterations against 142–147 k (path variation). At 1/16 each grid pass beats its paired pass.
  - The bowl has no large factorisations, so it is unchanged.
  - Accuracy: COM 3.265e-3 to 3.266e-3 at 1/32 and 9.03e-3 at 1/16. dCOM between settings is ≤ 9.3e-7. No penetration in any timed run, and min gaps lie between 1.2e-7 and 1.2e-6.
  - The one-block gyroid 1/32 mean here (20.66 s) is below the same default's 24.05 s in iteration 212, a day-scale drift larger than the ±10 % spread. Only within-pair ratios count. The `newton_mk` ratio is re-timed below in one session.
- **Decision.** The grid panel is the default: `DIFF_VBD_PCHOL_ONEPANEL=1` restores the one-block panel. It is rebuilt as `tri_build25`. `tests/test_implicit.py` on linbox01 with `tri_build25`: 19 passed (53 s).
- **Checks.** Totals, counts, gaps, penetration and accuracy come from the `.jsonl` summaries via the analysis script. Per-call times come from the trace kernel sums by name.
- **Next step.** Re-time the equal-accuracy ratio against `newton_mk` on linbox01 with `tri_build25`: trilinear 1/32 against `newton_mk` 48, and 1/16 against 24, interleaved as in iteration 202. After that, the PCG (now ~42 % of kernel time) and assembly (~17 %) are the largest terms.

## Iteration 214 — (b) the equal-accuracy ratio after iterations 212–213, one host and one session: ~5.1× at 1/32, ~8.5× at 1/16 (2026-12-19)

- **Question.** With the warp projection and the grid panel as defaults (`tri_build25`), what are the equal-accuracy ratios against `newton_mk` when both are timed interleaved on the same idle GPU?
- **Method** (`cuda/run_it214.sh`, the iteration-202 script with `tri_build25`; linbox01, idle throughout with no WAIT lines, 11 of 11 RUN_OK; `results/c214_*`).
  - One warm-up per device case, then three passes of device 1/32, device 1/16, and `newton_mk` (res 16–64, `contact_study.py` with `DIFF_VBD_NEWTON_MK_BUILD`).
- **Results** (steps 0–20; errors against `win21_gy64`, whose own uncertainty is COM 4.21e-3 and probes rms 2.92e-3):

  | solver | total s (3 passes) | mean | COM error | probes rms |
  |---|---|---|---|---|
  | trilinear 1/32 | 17.17 / 17.35 / 19.30 | 17.94 | 3.264e-3 to 3.266e-3 | 3.241e-3 to 3.242e-3 |
  | `newton_mk` 48 | 3.715 / 3.430 / 3.471 | 3.539 | 1.890e-3 | 3.264e-3 |
  | trilinear 1/16 | 4.95 / 4.90 / 4.60 | 4.82 | 9.029e-3 to 9.030e-3 | 1.001e-2 |
  | `newton_mk` 24 | 0.560 / 0.590 / 0.553 | 0.568 | 6.641e-3 | 1.074e-2 |

  - **1/32 against mk 48: ~5.1×** (8.1× in iteration 202, the same morning on the same host).
  - **1/16 against mk 24: ~8.5×** (10.9× in iteration 202).
  - The `newton_mk` times reproduce iteration 202's (3.36 s and 0.565 s means), so the change is on the device side.
  - Device 1/32 fell from 27.14 to 17.94 s (−34 %) over iterations 203–213, of which iterations 212–213 are the CUDA kernel changes. Device 1/16 fell from 6.16 to 4.82 s (−22 %).
  - No penetration in any device run. Min gaps lie between 2.2e-7 and 1.5e-6.
- **Checks.** Every number was recomputed from the `c214_*` files; each `newton_mk` line is parsed per resolution from its jsonl.
- **Next step.** Iteration 215: a fresh time budget of the 1/32 window with `tri_build25` (a device trace of all 21 steps, command buffers off). It splits device kernel time, host gaps and retracing per step, to choose the next target among PCG (~42 % of kernel time in steps 10–12), assembly (~17 %), and whatever the landing step now costs.

## Iteration 215 — (b) the 1/32 time budget after iteration 213: the landing (steps 5–7) is ~58 % of the window, and mode A (redo, then truncation by far points) still sets its length (2026-12-19)

- **Question.** With `tri_build25`, where does the gyroid 1/32 window go, and what sets the landing's cost now?
- **Per step** (the step lines of the iteration-214 timed runs, `results/c214_gy32_{1,2,3}.log.gz`).
  - Pass 1, steps 5–7: 2.75 + 5.42 + 1.78 = 9.95 s of 17.17 s (58 %).
  - Step 6 takes 5.42 / 5.85 / 6.73 s over the three passes, with 72 / 83 / 84 Newton and 60.0 / 64.9 / 59.8 k CG iterations.
  - Steps 0–4 take 0.11–0.48 s each. Steps 8–20 take 0.33–0.83 s each, against ~0.17 s per step for the whole `newton_mk` 48 run (3.54 s / 21).
- **Landing trace** (`cuda/run_prof215.sh`: device trace of solve calls 6–8 with `DIFF_VBD_IMPLICIT_TRACE_ITER=1`; linbox01, idle, `tri_build25`; `results/p215_d*`).
  - This run's step 5 overflowed twice (flag 3, caps up to 32768) and step 7 includes the trace dump (49 s), so its step times are not timings.
  - Kernel time over the window: 8.94 s. By share:
    - PCG: 37.5 %.
    - The working-set factorisations (`chol2`, panel, update, `trinv2`, `gemm_r`, `ltl`): 1.17 + 0.98 + 0.32 + 0.43 + 0.19 + 0.17 = 3.26 s, 36.5 %.
    - Assembly: 12.6 %.
  - Step 6 (78 Newton, 1,226 direction rounds, 389 active-set factorisations, 250 line-search evaluations; `p215_d.log.gz`):
    - The ratio falls only from 0.977 to 0.755 over iterations 0–39.
    - 48 of the 78 iterations are redone directions, with accepted steps 0.0026–0.026 and 16–25 rounds each.
    - The set grows a few pairs per iteration: 96 → 210 by iteration 39, and 560 active at the end.
- **Mechanism** (`gpu_device.py`, `crossing()` and the `redo` branch).
  - The first direction admits far crossing points (gap ≥ `NEAR_MULT`·sep) as targets with r = `TARGET_FRAC`·(sep − gap). When that direction is not a descent direction (slope ≥ 0), it is redone with targets off: only near-band points can enter.
  - `max_step` then truncates the redone direction at the first far point it would cross. That is iteration 204's mode A, and it still sets the landing's Newton count.
  - Iteration 206 held the far points instead (`DIR_NEAR_MULT`), and the device stalled.
- **Checks.** Step times and counts are read from the step lines. Kernel shares come from the trace's kernel sums by name, and the per-iteration figures from the `it` lines of `p215_d.log`.
- **Next step.** Iteration 216: a middle rung for the redo (opt-in). When the targeted direction is not a descent direction, retry with the far targets at a smaller fraction (e.g. 0.125 of the gap) before dropping them. The far points then still enter the set and move part way, and the step is not cut at the first of them. Measure step 6's Newton count and the window.

## Iteration 216 — (b) a middle rung for the redo: halves the landing's CG work but not its time; FAILED (2026-12-19)

- **Question.** When the targeted direction does not descend, does retrying with the far targets at a smaller fraction, before dropping them, shorten the landing (iteration 215's mode A)?
- **Change** (`gpu_device.py`, opt-in `DIFF_VBD_IMPLICIT_REDO_FRAC`, default 0 = off).
  - The device `direction()` now takes the target fraction as a traced float instead of a bool (`TARGET_FRAC` for the first direction, 0 for the target-free one).
  - With `REDO_FRAC` > 0 the redo first tries far targets at that fraction. It falls back to the target-free direction only if that is not a descent direction either. Rounds and CG of all attempts are counted.
- **Tests.** `tests/test_implicit.py` on linbox01 with `tri_build25`: 19 passed with the default, and 19 passed with `REDO_FRAC=0.125`.
- **Window timing** (`cuda/run_it216.sh`, linbox01, idle throughout with no WAIT lines, 27 of 27 RUN_OK; a warm-up per case and setting, then 2 interleaved passes; `results/c216_*`). The table gives the mean total, with the two passes in parentheses.

  | case | default | `REDO_FRAC` 0.125 | `REDO_FRAC` 0.25 |
  |---|---|---|---|
  | gyroid 1/32 | 18.72 s (18.03, 19.41) | 20.34 s (20.18, 20.50), +8.6 % | 26.89 s (31.66, 22.12), +43.6 % |
  | bowl 1/32 | 9.70 s (9.68, 9.72) | 9.57 s (9.65, 9.49), −1.3 % | 12.18 s (11.79, 12.57), +25.6 % |
  | gyroid 1/16 | 4.91 s (5.02, 4.80) | 5.32 s (5.15, 5.48), +8.3 % | 5.23 s (5.23, 5.23), +6.5 % |

  - At 0.125 the gyroid 1/32 window does 110–129 k CG iterations against 149–170 k, with 24–34 truncations against 63–64. Step 6's CG falls from 62.5 k to 32.2 k (pass 1).
  - The time does not fall. Pass 1, step 6: 6.69 s against 6.99 s, with 755 against 797 direction rounds and 308 against 290 active-set factorisations.
  - Accuracy is unchanged (COM 3.264e-3 to 3.266e-3; 9.03e-3 at 1/16) and nothing penetrates.
- **Reading.** The landing pays per direction round (~8.9 ms each in step 6: 6.69 s over 755 rounds), not per CG iteration. Fewer CG iterations per round do not help while the rounds stay. `REDO_FRAC` stays off, as a record.
- **Checks.** Totals and counts come from the `.jsonl` summaries via the analysis script. The step-6 figures come from the `device step` and `step` lines of `c216_{d,r1}_gy32_1.log.gz`.
- **Next step.** Iteration 217: what a direction round costs in step 6, by kernel class (the set factorisation, the projected PCG, the crossing test, host gaps). It is read from the iteration-215 trace restricted to step 6, to decide whether to cut the number of rounds or their unit cost.

## Iteration 217 — (b) what a direction round costs in the landing: ~4.6 ms of kernels, of which the projected PCG is 45 % (2026-12-19)

- **Question.** In step 6 at gyroid 1/32, how is a direction round's cost split between the set factorisation, the projected PCG, the small XLA kernels and host gaps? This decides between fewer rounds and cheaper rounds.
- **Method.** The iteration-215 trace (`results/p215_d_trace.json.gz`, `tri_build25`, linbox01). GPU kernels are summed inside each `gpu_device.py solve` host span, by class. No new run.
- **Step 6** (solve span 7.767 s, 78 Newton, 1,226 direction rounds):
  - ~1.7 s before the device call is tracing and compiling a new capacity shape. This profiled run's persistent cache lacked it, while the timed runs load it.
  - The device call (`Execute`) takes 6.064 s, of which GPU kernels are 5.619 s, 93 % busy.

  | class | s | launches | per round |
  |---|---|---|---|
  | projected PCG (`pcgp_kernel`) | 2.542 | 1,226 | 2.07 ms (52 CG iterations at ~40 µs) |
  | set factorisation (`pchol_*`, `chol2`, `trinv2`, `gemm_r`, `ltl`) | 1.619 | 35,530 | 1.32 ms (~29 launches) |
  | small XLA kernels (set updates, crossing test, scatters) | 0.695 | 125,557 | 0.57 ms (~102 launches of ~5.5 µs) |
  | assembly | 0.677 | 408 | per Newton iteration, 8.7 ms each |
  | `matvec` | 0.086 | 2,452 | 2 per round |

  - Steps 5 and 7 split similarly, with the factorisation larger in step 5 (two capacity retries).
- **Reading.**
  - A round is ~4.6 ms of kernels, nearly all on the GPU, so host overhead is not the lever.
  - The PCG is the largest share. Each round already solves at the loose forcing cap: the landing's ratio is 0.75–0.98, so rtol = min(0.5, ratio^pow) = 0.5. Even so, it takes ~52 CG iterations per round, from a cold start: the warm start of iteration 182 (`DIFF_VBD_IMPLICIT_WARM`) is off by default. *Correction (iteration 218): this entry first said the rounds were warm-started.*
  - Halving that by stopping sooner failed in iteration 209 (forcing cap 0.1 / 0.01 went the other way). Iteration 216's halved CG count did not show in a single step's time, which retries also muddied.
- **Checks.** Spans, kernel sums and launch counts were recomputed from the trace by script. The rounds and Newton counts come from `p215_d.log.gz`.
- **Next step.** Iteration 218: re-test the warm-started rounds of iteration 182. That entry kept them opt-in "until the factor cost is down", and the factorisation has since fallen from ~11–14 ms to ~1.3 ms per round.

## Iteration 218 — (b) warm-started rounds again, with the factorisation now cheap: gyroid 1/32 −7 %, but the bowl stalls and penetrates; FAILED (2026-12-19)

- **Question.** Iteration 182 kept warm-started working-set rounds (`DIFF_VBD_IMPLICIT_WARM=1`) opt-in "until the factor cost is down". The factorisation has since fallen from ~11–14 ms to ~1.3 ms per round. Do warm rounds now cut the window?
- **Change.** None. This is the existing opt-in switch on `tri_build25` defaults.
- **Tests.** `tests/test_implicit.py` on linbox01 with `tri_build25` and WARM=1: 19 passed.
- **Window timing** (`cuda/run_it218.sh`, linbox01, 18 of 18 RUN_OK; a warm-up per case and setting, then 2 interleaved passes; `results/c218_*`).
  - One WAIT, before the bowl warm-up: load 2.93 from the previous run's tail, no GPU apps and no other user's process. It resumed at a load of 1.78.

  | case | cold rounds (default) | warm rounds | change |
  |---|---|---|---|
  | gyroid 1/32 | 17.51 s (16.85, 18.17) | 16.30 s (16.84, 15.76) | −6.9 % |
  | bowl 1/32 | 9.87 s (10.52, 9.23) | 18.58 s (19.35, 17.82) | +88.2 % |
  | gyroid 1/16 | 4.94 s (4.99, 4.88) | 6.03 s (7.40, 4.65) | +22.1 % |

  - **Gyroid 1/32:** CG falls from 147–156 k to 40–43 k, and in step 6 from 57–58 k to 3.0–3.5 k. Step 6 still takes 4.27–5.30 s against 5.36–6.03 s, so with CG nearly gone the round's other work remains.
  - **Bowl:** warm rounds stall the device twice per run (flag 4, host re-solve), and CG rises to 135–152 k. **54 audit samples penetrate** (min gap −1.96e-6), against none cold.
  - **Gyroid 1/16:** the first warm pass (7.40 s) is an outlier against 4.65 s.
  - Gyroid accuracy is unchanged: COM 3.265e-3 to 3.267e-3, and 9.03e-3 at 1/16.
- **Reading.**
  - The rescaled tolerance (rtol·‖Pb‖/‖P(b − H x0)‖, capped at 1) keeps the absolute stop test of the cold solve. Warm and cold rounds stop at the same residual norm, but at different inexact directions.
  - On the bowl that difference alone changes the working-set path: two stalls, and a final direction whose audit samples cross. This is the dependence of audit penetration on the inexact solve already seen in iteration 209 (forcing cap), an open robustness item for P4 (the dense audit is not part of the constraint set).
  - Warm rounds stay opt-in. Tightening the warm tolerance would give back the CG saving, and the gyroid gain (−7 %) is small against the bowl's risk.
  - The warm gyroid runs also show what a round costs without CG. Step 6 still takes 5.30 / 4.27 s over 1,451 / 1,072 direction rounds, 3.7 / 4.0 ms per round (`device step` lines of `c218_w_gy32_{1,2}`), mostly the per-round set factorisation (~1.3 ms, iteration 217), the small XLA kernels and the line search.
- **Checks.** Totals, counts, gaps and penetration come from the `.jsonl` summaries via the analysis script. The flag-4 counts come from the run logs, and the step-6 figures from their `step 6` lines.
- **Next step.** Iteration 219: fewer set factorisations, item 1 of iteration 182's plan, not yet done. Consecutive add rounds append a few constraint rows to the same set. Extend the pivoted factor by the new columns instead of refactoring the whole touched-dof Gram. First measure how many of step 6's ~29 factorisation launches per round a pure-add round would avoid, and what share of rounds are pure adds.

## Iteration 219 — (b) item (a), incremental working-set factorisation: two thirds of direction rounds follow a pure add and carry 82–92 % of the round factorisation work (2026-12-19)

- **Question** (the user's priority (a), amendment of 2026-12-19). What share of direction rounds follow a pure add, so that their set is the previous set plus a few rows? How much of the factorisation work would reusing the previous factor avoid?
- **Change** (`gpu_device.py`, opt-in `DIFF_VBD_IMPLICIT_TRACE_ROUNDS`). A per-round device print: round index, set size before → after, add or release, touched dofs nt, CG, stop. No solver change.
- **Runs** (`cuda/run_tr219.sh`, linbox01, idle, `tri_build25` defaults; gyroid and bowl at 1/32, 21 steps each, traced, so the totals are not timings; `results/tr219_*`).
  - Gyroid: 30.80 s, 366 Newton. Bowl: 14.81 s, 181 Newton.
  - No penetration in either. Min gaps are 3.07e-7 and 6.51e-7.
- **Rounds by what precedes them.** The analysis script is `an219.py`. The work proxy is nt²·m per round, from the pivoted factor's T²·rank cost.

  | window | first round of a direction | after a pure add | after a release |
  |---|---|---|---|
  | gyroid, steps 0–20 (2,681 rounds) | 15.9 % of rounds, 2.1 % of work | **67.0 %, 82.1 %** | 17.0 %, 15.8 % |
  | gyroid, step 6 only (1,254 rounds) | 10.0 %, 3.6 % | **77.2 %, 91.5 %** | 12.8 %, 4.9 % |
  | bowl, steps 0–20 (479 rounds) | 42.6 %, 1.0 % | **31.9 %, 87.6 %** | 25.5 %, 11.3 % |

  - An add brings a median of 9 rows (mean 41.9), a median 3.8 % of the set (gyroid window).
  - The traced rounds include those of overflowed attempts: 2,681 against 2,165 on the gyroid's `device step` lines.
  - The active set's pruning factorises separately (1,610 on the gyroid, 235 on the bowl, from the `device step` lines). These are not in the table.
- **Factor cost against capacity** (`cuda/bench219.py`, linbox01, idle: `tri_pchol` on a synthetic Gram of m rows with 24 nonzeros each over nt dofs, embedded in a `tcap` × `tcap` matrix; 200 calls each; `results/bench219.jsonl`).

  | nt, m (= rank) | tcap 256 | 512 | 1024 | 2048 |
  |---|---|---|---|---|
  | 150, 100 | 0.77 ms | 0.85 ms | 1.10 ms | 2.04 ms |
  | 400, 250 | — | 2.72 ms | 3.00 ms | 4.81 ms |

  - The rank sets the cost: 2.5× more pivots costs 3.2× at `tcap` 512. The capacity adds little up to 1024 and about doubles it at 2048.
  - Sizing the kernels to nt instead of `tcap` would save little at the landing's `tcap` of 512.
- **Reading.**
  - Most of the round factorisation work is in rounds whose set is the previous set plus a few rows. Reusing the previous factor there replaces a full factorisation (~0.8–2.7 ms at rank 100–250) with an extension of the range basis by the new rows' components orthogonal to it (block Gram–Schmidt, O(T·rank·k) for k new rows) and a small dense update.
  - Step 6's factorisation took 1.62 s (iteration 217). With ~70 % of its factorisations in direction rounds (774 rounds against 326 pruning factorisations) and ~90 % of their work after pure adds, about half of it is the target, before the cost of the extension itself.
- **Checks.** Shares, medians and counts were recomputed from `tr219_*.log.gz` by `an219.py`. The benchmark figures are those in `bench219.jsonl`; an earlier run of the same script gave 0.76 / 0.81 / 1.10 / 2.04 and 2.71 / 2.99 / 4.81 ms.
- **Next step.** Iteration 220: the extension in the device direction, opt-in.
  - After a pure add, keep the round's Q (orthonormal range basis on the touched dofs, rank r).
  - Map the new rows onto the touched dofs, which may grow T. Orthogonalise them against Q twice (classical Gram–Schmidt with reorthogonalisation), and keep columns above the pivot tolerance.
  - Recompute W from the (r+k')-sized Gram in the new basis.
  - Check against the full factor on recorded sets: same rank, and the same projector to 1e-10. Then time the gyroid and the bowl.

## Iteration 220 — (b) item (a): the factor can only be continued in constraint space; the formulation checks out to 1e-14 (2026-12-19)

- **Question.** Can the working-set factor be reused across a pure add, and in what form?
- **Why not as it is.** The device factors the touched-dof Gram G = AᵀA (T × T). A pure add changes every entry of G by A_newᵀA_new, so its pivoted Cholesky cannot be continued.
  - In constraint space, G_m = AAᵀ (m × m) only gains rows and columns on an add: the new rows are appended at the end of the set (`do_add`).
  - Its pivoted factor continues exactly. Forward-substitute the new rows against the existing pivots, update their Schur diagonal, and take further pivots among them only. The rows the old factor rejected keep their Schur diagonal, so they stay rejected.
- **The quantities the solver needs, from the constraint-space factor** (AAᵀ = LLᵀ, L the pivoted factor's columns over all m rows, r = rank):
  - W = L(LᵀL)⁻¹, so WWᵀ = (AAᵀ)⁺ over all rows. Using only the pivoted rows is wrong when rows are dependent and the right-hand side is not consistent, as found in the first version of the check.
  - Q = AᵀW, an orthonormal basis of range(Aᵀ) on the touched dofs (QᵀQ = I), for the projected PCG.
  - y = Aᵀ W Wᵀ rhs (the particular solution) and μ = W Wᵀ (A r) (the release multipliers).
- **Check** (`cuda/check220.py`, numpy, linbox01 CPU; `results/check220.jsonl`).
  - Rows of 24 nonzeros (a sample's 8 nodes × 3 dofs), with some rows linearly dependent.
  - Each case compares the eigen pseudo-inverse of AᵀA (the current formulation) against the constraint-space factor of the new set, fresh and continued from the old set's factor.

  | T, m, k (dependent rows) | rank (ref / fresh / continued; old set) | max error, fresh: QᵀQ − I, P, y, μ | continued |
  |---|---|---|---|
  | 150, 100, 9 (10) | 100 / 100 / 100; 92 | 3.4e-15, 2.9e-15, 1.4e-14, 1.7e-14 | 3.6e-15, 2.6e-15, 1.5e-14, 2.0e-14 |
  | 400, 250, 40 (30) | 262 / 262 / 262; 233 | 4.9e-15, 5.4e-15, 1.4e-14, 3.8e-14 | 3.8e-15, 5.4e-15, 1.5e-14, 3.5e-14 |
  | 600, 300, 120 (40) | 385 / 385 / 385; 284 | 8.2e-15, 3.9e-15, 1.1e-14, 1.9e-14 | 6.7e-15, 3.9e-15, 9.9e-15, 2.8e-14 |

  - P is the projector QQᵀ against the reference. y and μ errors are relative to their maxima.
- **Expected gain.**
  - Continuing the factor replaces the panel and update kernels for the old pivots. Those were 0.98 + 0.32 s of the 3.26 s of factorisation kernels in steps 5–7 (iteration 215).
  - W and Q still need LᵀL (r × r), its inverse and one product per round, ~60 % of today's factorisation kernels (`chol2`, `trinv2`, `gemm_r`, `ltl`). LᵀL can itself be updated by the new rows (a rank-k update of its Cholesky, O(k·r²) against O(r³)), which is a second stage.
  - With ~90 % of the round factorisation work after pure adds (iteration 219), stage 1 targets ~35 % of the factorisation kernels in the landing. That is ~1 s of the ~3 s in steps 5–7, minus the continuation's own cost, a few per cent of the window. Both stages together target most of it.
- **Checks.** The figures are in `check220.jsonl`. The first run, with W from the pivoted rows only, gave y and μ errors of 0.15–2.3 and was corrected as above; its output was overwritten.
- **Next step.** Iteration 221: stage 1 on the device, opt-in.
  - A `tri_mchol` FFI: the constraint-space Gram from the set rows, and a pivoted factor that can be continued from a state buffer (L columns, pivots, Schur diagonal, dmax0) carried through the direction loop. A release or the first round starts cold.
  - Then W and Q as above, and the same `idx`/`q`/`counts` interface to `tri_pcgp`.
  - Checked against the current path on recorded sets, then the gyroid and the bowl windows with the dense audit.

## Iteration 221 — (b) item (a) closed: the working sets are strongly rank-deficient, so a continuable constraint-space factor would be 2–3× larger than the touched-dof one; NEGATIVE (2026-12-19)

- **Question.** Is stage 1 of iteration 220 (a continuable pivoted factor of AAᵀ) worth building? What does it compete against?
- **Two findings before building.**
  - **Cost of the continuation.** Continuing the factor forward-substitutes each new row against all r existing pivots, a chain of r dependent steps. That is about what the grid panel already spends refactoring those pivots: 28.7 µs per 32-pivot panel call (iteration 213).
  - **The largest factor kernel now** is `chol2`: the single-block Cholesky of the rank × rank LᵀL, 1.171 s over 2,287 calls (0.51 ms each) in steps 5–7. That is more than the panel and update together (0.980 + 0.323 s; `results/p215_d_trace.json.gz`, iteration 215). In constraint space LᵀL would vanish only when the set has full rank, since Q = A_Sᵀ L_S⁻ᵀ needs only a triangular inverse.
- **Measurement.** The rank of each factorised set (`DIFF_VBD_IMPLICIT_TRACE_ROUNDS`, now also printing `fx m nt rank`; `cuda/run_tr221.sh`, linbox01, idle, `tri_build25`, gyroid and bowl at 1/32, 21 steps each, traced; `results/tr221_*`).

  | scene | factorised sets | rank = m | rank / m (median) | m − rank (median) | mean m, nt, rank |
  |---|---|---|---|---|---|
  | gyroid | 2,836 | 0.9 % | 0.438 | 145 | 366, 146, 124 |
  | bowl | 443 | 37.7 % | 0.875 | 4 | 67, 89, 36 |

  - No penetration in either run. Min gaps are 3.74e-7 and 6.51e-7. The totals (27.82 s, 14.55 s) are traced, not timings.
- **Reading.**
  - Several samples per cell constrain the same 24 dofs, so on the gyroid most rows of a set are dependent. A constraint-space factor would carry 366 rows on average to find rank 124, against 146 touched dofs in today's formulation.
  - The full-rank shortcut almost never applies (0.9 %). The continuation's own cost matches the panel's.
  - The touched-dof formulation, which cannot be continued (iteration 220), is the right one for these sets. **Item (a) is closed without a change.** The round trace stays opt-in.
  - A note for the user's list, outside its order: the single-block `chol2` (rank × rank Cholesky, ~0.5 ms per call) is now the largest factorisation kernel. Spreading it over the grid, as iteration 213 did for the panel, is the remaining factorisation lever.
- **Checks.** The shares, medians and means were recomputed from the `fx` lines of `tr221_*.log.gz` (sets with m > 0). The kernel figures come from the iteration-215 trace sums.
- **Next step.** Item (b), geometric multigrid preconditioning (iteration 222).
  - First the design and its baseline: how the trilinear spaces nest (h = 1/32 → 1/16 cells), how duplicated nodes split per material piece, and the transfer operators per piece.
  - Then measure what a two-level correction does to the PCG iteration count on recorded Newton systems of the landing and post-landing steps, against block-Jacobi, before any device kernel.

## Iteration 222 — (b) item (b), geometric multigrid: a per-piece two-level correction cuts PCG iterations 8–15× on the free Newton matrix (2026-12-19)

- **Question** (the user's priority (b)). Does a coarse correction from the nested trilinear space at 2h, with transfer operators defined per material piece, reduce the PCG iteration count against block-Jacobi on the solver's Newton matrix? This is offline, before any device kernel.
- **Construction** (`cuda/mg222.py`).
  - **Fine level:** the gyroid model at h (split pieces, duplicated nodes). Its Newton matrix at rest (PSD-projected elastic Hessian plus M/dt²) is assembled per element, an element being a distinct `point_nodes` row. It matches the solver's own `hvp` to 1.5e-15 (h = 1/32) and 3.5e-15 (h = 1/16).
  - **Coarse level, per piece:**
    - In each coarse cell (2 × 2 × 2 fine cells), the fine elements connected through shared fine nodes form components.
    - Each (coarse corner, component) pair is a candidate coarse dof. Candidates at the same coarse grid node are merged when their components share a fine node, so pieces that are not connected never share a coarse dof.
    - P maps coarse to fine with the coarse trilinear basis at each fine node's rest position, through the component of one of its elements. Its rows sum to 1 to 2.2e-16.
  - **Preconditioners:**
    - block-Jacobi (`bj`, the solver's 3 × 3 node blocks);
    - additive two-level: bj + P A_c⁻¹ Pᵀ, with A_c = PᵀHP and a sparse LU;
    - symmetric multiplicative V(1,1): damped bj (ω = 0.6), coarse correction, damped bj.
  - Plain PCG, right-hand sides gravity and random, CPU solves on linbox01 (the Hessian assembly on its GPU through JAX).
- **Coarse space as a check.** At h = 1/32 it has 3,211 coarse nodes over 1,760 components. Those are exactly the node and element counts of the h = 1/16 model built directly. The per-piece construction reproduces the coarser model's piece splitting.
- **PCG iterations** (`results/mg222_{16,32}.jsonl`):

  | h | rhs | rtol | bj | additive | V(1,1) |
  |---|---|---|---|---|---|
  | 1/16 | gravity | 0.5 / 1e-2 / 1e-6 | 6 / 26 / 169 | 1 / 5 / 24 | 1 / 2 / 10 |
  | 1/16 | random | 0.5 / 1e-2 / 1e-6 | 8 / 128 / 229 | 6 / 15 / 33 | 3 / 6 / 14 |
  | 1/32 | gravity | 0.5 / 1e-2 / 1e-6 | 8 / 34 / 267 | 1 / 4 / 34 | 1 / 2 / 18 |
  | 1/32 | random | 0.5 / 1e-2 / 1e-6 | 13 / 161 / 366 | 14 / 33 / 64 | 6 / 15 / 33 |

  - At 1e-6 the V(1,1) count is 15× (gravity) and 11× (random) below block-Jacobi at h = 1/32, and it grows more slowly with refinement (18 against 10 per halving, where bj goes 169 → 267).
  - At the landing's loose tolerance (0.5) the gain is smaller on random right-hand sides (13 → 6).
- **Limits of this test.**
  - The matrix is at rest without contact, and the PCG is unprojected. The solver's PCG is projected onto the working set's null space, which the coarse correction does not respect, so the preconditioner must be projected (Π M Π).
  - The coarse system here (9,633 dofs at h = 1/32) is solved directly. Per CG iteration on the device, that needs a third level (h = 1/8, ~10× fewer dofs) or a sparse coarse factor.
  - Times are CPU times of this script, not device times.
- **Checks.** All figures are in `mg222_*.jsonl` (the h = 1/16 file is a rerun of the same script, identical counts).
- **Next step.** Iteration 223 makes the test realistic:
  - the Newton matrix at a landing state, with contact Hessians, from a recorded step-6 iterate;
  - the projected PCG with that step's working set and Π M Π;
  - three levels (2h, 4h), with the coarsest solved densely.
  - Counts against the solver's projected block-Jacobi at the solver's tolerances. This decides whether a device V-cycle is worth building.

## Iteration 223 — (b) item (b), geometric multigrid at landing states with contact: the projected V-cycle cuts the solver-tolerance PCG count 5–8× (2026-12-19)

- **Question** (the user's priority (b), continuing 222). Does the per-piece coarse correction still cut the PCG iteration count on a realistic system? That means the Newton matrix at the landing (step 6) with contact Hessians, solved by the PCG projected onto that state's working-set null space, with the preconditioner projected (Π M Π), against the solver's projected block-Jacobi at the solver's tolerance.
- **Construction** (`cuda/mg223.py`, linbox01, idle: 0 GPU apps and load 0.05 at launch).
  - **States:** gyroid h = 1/32 with the timed runs' compressed quadrature (p = 3), stepped with the device solver (tri_build25).
    - **State A:** start of step 6 (u = u₅).
    - **State B:** the step-6 solution.
    - The steps' Newton counts are 9, 10, 10, 11, 11, 22, 81. Step 6's 81 is within iteration 215's 72–84.
  - **Fine matrix:** per-element elastic and mass blocks, plus the contact Hessian per sample (basisₖ·basisₗ·hc). It matches the reference `hvp` to 1.39e-15 in both states.
  - **Working set:** the reference `Problem._active_set` (pairs with λ > 0) and `_projector` (orthonormal Q on the touched dofs). Π = I − QQᵀ on the touched dofs.
    - State A: 98 pairs, rank 69.
    - State B: 515 pairs, rank 163.
  - **Coarse spaces:** per piece, as in 222, at 2h (3,211 nodes) and 4h (811 nodes). The 2h → 4h transfer is P₂₄ = (P₂ᵀP₂)⁻¹P₂ᵀP₄, and P₂P₂₄ = P₄ to 1.0e-14, so the per-piece spaces nest.
  - **Preconditioners:**
    - `bj`: the solver's block-Jacobi.
    - `v2`: V(1,1) with damped bj (ω = 0.6) and an exact 2h Galerkin solve.
    - `v3`: the same, but the 2h correction is itself a V(1,1), with Jacobi on A₂ (ω = 0.6) and an exact 4h Galerkin solve.
  - Every preconditioner is applied as Π M Π. The right-hand side is −g, projected.
- **PCG iterations** (`cuda/results/mg223.jsonl`):

  | state | active / rank | rtol | bj | v2 | v3 |
  |---|---|---|---|---|---|
  | A (start of step 6) | 98 / 69 | 0.5 / 1e-2 / 1e-6 | 89 / 345 / 1224 | 15 / 36 / 125 | 17 / 48 / 128 |
  | B (step-6 solution) | 515 / 163 | 0.5 / 1e-2 / 1e-6 | 85 / 589 / 20000† | 10 / 86 / 20000† | 13 / 94 / 20000† |

  † The 20,000-iteration cap was reached by all three preconditioners, block-Jacobi included. In state B the right-hand side is the converged step's projected gradient, so this looks like a rounding floor of the residual test rather than a property of the preconditioners. Unexplained; it does not bear on the solver tolerances (0.5, with forcing ≤ 0.5).
- **Reading.**
  - At the solver's tolerance (rtol 0.5), the three-level cycle cuts the count from 89 → 17 (5.2×) in state A and 85 → 13 (6.5×) in state B. The two-level cycle gives 5.9× and 8.5×.
  - With contact and projection, block-Jacobi at rtol 0.5 needs 7–11× more iterations than at rest (8–13 in iteration 222). The coarse correction recovers most of that loss: the stiff contact blocks are local, and the smoother handles them.
  - The third level costs 2–4 iterations at rtol 0.5 and keeps the coarsest solve at 2,433 dofs, a size a dense device factor handles per Newton iteration.
- **Cost estimate (not measured).**
  - **Per iteration:** one v3 application costs about 3 fine matvecs and 2 bj applications, plus about 3 2h matvecs and a dense 2,433² solve. A bj PCG iteration costs 1 matvec. Counting fine matvecs, a v3 iteration is about 3.5× a bj iteration.
  - **Per solve:** at a 5–6.5× count reduction that is about 1.5–1.9× less PCG work. PCG is 45 % of a round (iteration 217), so the estimate is a 15–20 % saving per window, before setup.
  - **Setup per Newton iteration:** A₂ = P₂ᵀHP₂, A₄ and the dense factor of A₄. The Galerkin triple product is the open cost on the device.
- **Checks.** Every count, size and error above is in `mg223.jsonl`; the Newton counts are in its `step` rows. The script is copied to `cuda/results/mg223.py`.
- **Next step.** Iteration 224 measures the setup cost that decides the device design: rediscretisation against Galerkin.
  - **The question:** can the 2h operator be assembled directly from a coarse quadrature of the same deformation, the way the res-16 model would be? That would make it an element assembly like the fine one, with no triple product.
  - **The comparison:** the rediscretised 2h operator against Galerkin, on the PCG counts at states A and B. The contact Hessian is restricted by P (sample-local, cheap).
  - **If it holds:** the device V-cycle is a fine assembly, a coarse assembly, Jacobi smoothers and a dense 4h factor, all from existing kernels.

## Iteration 224 — (b) item (b), geometric multigrid: the rediscretised 2h operator preconditions as well as Galerkin (2026-12-19)

- **Question.** Can the 2h coarse operator be assembled directly, rather than by the Galerkin triple product P₂ᵀHP₂ at every Newton iteration, without losing the iteration counts of iteration 223?
  - "Directly" means as an element assembly of the h = 1/16 model at the restricted deformation. That is the same kernel as the fine assembly, at a tenth of the points.
  - This decides the setup cost of a device V-cycle.
- **Construction** (`cuda/mg224.py`, derived from mg223; linbox01, idle: 0 GPU apps and load 0.05 at launch).
  - **Coarse model:** the res-16 model, built at 2h with one more subdivision level (the same subcell size as the timed 1/16 runs) and compressed at p = 3.
  - **Node map:** each res-16 element is assigned to a per-piece component of iteration 222's 2h space. The vote is cast by its quadrature points' nearest fine quadrature points, and corners are matched by grid position.
    - The map is a bijection: 3,211 res-16 nodes to 3,211 coarse dofs, none unmapped, no conflicting assignment.
    - 851 elements had mixed votes. These are points near thin gaps whose nearest fine point lies on the neighbouring piece; the majority settled each one consistently.
  - **Restricted deformation:** u_c = (P₂ᵀP₂)⁻¹P₂ᵀu.
  - **Rediscretised operator:** A₂ʳ = R₁₆ᵀ H₁₆(u_c) R₁₆ + P₂ᵀ H_contact P₂. Elastic and mass come from the coarse model. Contact is restricted by Galerkin, since it is sample-local. A₄ʳ = P₂₄ᵀ A₂ʳ P₂₄.
  - **Preconditioners:** `v2r` and `v3r` are 223's `v2` and `v3` with A₂ʳ and A₄ʳ in place of the Galerkin operators.
- **PCG iterations** (`cuda/results/mg224.jsonl`):

  | state | active / rank | ‖A₂ʳ − A₂‖max / ‖A₂‖max | rtol | bj | v2 | v3 | v2r | v3r |
  |---|---|---|---|---|---|---|---|---|
  | A | 93 / 69 | 4.7e-3 | 0.5 / 1e-2 | 83 / 326 | 14 / 31 | 16 / 42 | 14 / 32 | 15 / 41 |
  | B | 526 / 163 | 2.5e-2 | 0.5 / 1e-2 | 34 / 590 | 7 / 64 | 10 / 69 | 7 / 60 | 10 / 68 |

  - Rediscretisation matches Galerkin to within ±1 iteration at rtol 0.5, and to within 4 iterations at 1e-2, in both states.
  - At the solver's tolerance, the three-level rediscretised cycle cuts the count by 5.5× (A) and 3.4× (B) against block-Jacobi.
- **Run-to-run variation of the states.** The device run is not bitwise reproducible, so this run's states differ from iteration 223's.
  - Newton counts: step 5 took 28 here against 22 in iteration 223, and step 6 took 76 against 81.
  - Active pairs: 93 against 98 (A) and 526 against 515 (B).
  - Block-Jacobi on state B: 34 here against 85 in iteration 223.
  - So single states are noisy samples. The per-window measurement on the device must be the decision.
- **Checks.** Every count and ratio above is in `mg224.jsonl`, and the hvp agreement is 1.6e-15 / 1.1e-15. The script is copied to `cuda/results/mg224.py`.
- **Next step.** The offline evidence is enough to build the preconditioner, and iteration 225 starts on it: a package module `src/diff_vbd/solver/implicit/multigrid.py` (opt-in). It builds at setup time:
  - the per-piece 2h and 4h transfers, as CSR, and their nesting;
  - the res-16 coarse model and its node map.

  Tests check the partition of unity, the nesting, the bijection, and no coupling across pieces. The device V-cycle (a JAX version first, inside an opt-in projected PCG, then the CUDA one) follows. It is judged per window against block-Jacobi on the yardstick, with zero audit penetration on the gyroid and the bowl.

## Iteration 225 — (b) item (b), geometric multigrid: the per-piece coarse spaces in the package (2026-12-19)

- **Question.** Can the per-piece coarse-space construction of iterations 222–224 be an opt-in package module that reproduces the script's spaces on the timed models and is fast enough at setup?
- **Change** (opt-in, nothing calls it yet): `src/diff_vbd/solver/implicit/multigrid.py`.
  - `coarse_space(model, lo, h, factor)`: the construction of iterations 222/223, vectorised (no per-node or per-pair Python loops). It returns the scalar prolongation (CSR), the coarse rest positions and grid indices, the component of each fine element, and each component's coarse nodes.
  - `nested_transfer(P_mid, P_coarse)`: the 2h → 4h transfer by least squares. It raises if the spaces do not nest.
  - `match_coarse_model(model, space, coarse, lo, h_coarse)`: the node map onto a model built directly at 2h, by the vote of iteration 224. It raises unless the map is a bijection without conflicts.
  - VBD, `newton_mk`, the device solver and the JAX reference are unchanged.
- **Tests** (`tests/test_implicit.py`, two new):
  - a gyroid at h = 1/16:
    - every space's rows sum to 1;
    - the 2h and 4h spaces reproduce affine fields exactly (to 1e-11);
    - the 4h space nests in the 2h space;
  - two slabs 0.02 apart at h = 1/32:
    - no coarse dof is shared by fine nodes of the two slabs, though 2h coarse cells span both;
    - the map onto the h = 1/16 split model is a bijection with matching rest positions.
  - linbox01: `tests/test_implicit.py` gives **21 passed** (19 before), with tri_build25 and `uv run --locked`.
- **On the timed gyroid models** (`cuda/check225.py`, linbox01, compressed p = 3; `cuda/results/check225.jsonl`):

  | fine res | fine nodes | 2h nodes | 4h nodes | model at 2h | mixed votes | build (s) | rest error |
  |---|---|---|---|---|---|---|---|
  | 16 | 3,211 | 811 | 199 | 811 | 414 | 0.17 | 0 |
  | 32 | 16,351 | 3,211 | 811 | 3,211 | 851 | 1.13 | 0 |

  - The 2h and 4h counts and the 851 mixed votes at res 32 are those of the script version (mg223/224).
  - The 2h space at res 16 coincides with the model built at 1/8.
  - Setup costs 1.1 s at h = 1/32, once per body (CPU).
- **Checks.** The table is copied from `check225.jsonl`; the test counts are from the pytest output above.
- **Next step.** Iteration 226 tests the preconditioner inside the solver's own loop, before any CUDA work.
  - **The change:** an opt-in path in `gpu_device.py`, with the projected PCG written in JAX and preconditioned by the three-level V-cycle.
    - The 2h operator comes from rediscretisation plus the restricted contact; the 4h operator is factored densely.
    - JAX's sparse products stand in for the kernels.
  - **The run:** the gyroid window, steps 0–20, at h = 1/32.
  - **The measures:** Newton and CG counts per step against the same JAX PCG with block-Jacobi, the yardstick against `win21_gy64`, and the penetration audits of the gyroid and the bowl.
  - **What it settles:** whether the count reduction survives the inexact Newton loop (forcing, redo rounds, working-set changes). Times are not comparable until the CUDA version.

## Iteration 226 — (b) item (b), geometric multigrid in the solver loop: 5.8× fewer CG on the gyroid at 1/32, equal accuracy; the bowl penetrates (2026-12-19)

- **Question.** Does the V-cycle's count reduction survive the solver's inexact Newton loop (forcing, redo rounds, working-set changes) over the timed windows, at equal accuracy and with zero audit penetration?
- **Change** (opt-in; the defaults are unchanged).
  - `multigrid.make_device_vcycle` builds the three-level V(1,1) of iterations 223/224 for the device solver.
    - **Level 2h:** the coarse model built directly at 2h, assembled by a second `GpuOperator` at the restricted deformation u_c = (P₂ᵀu)/(P₂ᵀ1), with projected point Hessians. Added to it are the fine per-sample contact Hessians, restricted with each sample's coarse basis. That basis has at most 8 nonzeros, so the blocks fall in the coarse block pattern.
    - **Level 4h:** the Galerkin product with the nested 2h → 4h transfer, scattered into a dense matrix and Cholesky-factored, once per Newton iteration.
    - **Smoothers:** the solver's block-Jacobi (fine) and the 2h operator's block-Jacobi, damped by ω = 0.6.
  - `gpu_device.py`, behind `DIFF_VBD_IMPLICIT_MG=1` and `DeviceProblem.enable_multigrid(coarse_model, lo, h)`:
    - the per-Newton-iteration setup is passed into `direction` with the Hessian;
    - the round solves (projected, and unprojected when m = 0) use a JAX PCG with the projected V-cycle (Π M Π). It has the stopping rule of `newton.pcg_projected` and `tri_pcgp`: |r| ≤ rtol |Pb|, maxiter, or breakdown.
    - Everything is JAX (segment sums and `tri_matvec`), not yet a kernel.
  - `cuda/drop_gpu.py` builds the coarse model and calls `enable_multigrid` when the variable is set.
  - Setup: 0.73 s (gyroid 1/16, `smoke226.jsonl`).
- **Runs** (`cuda/run_it226.sh`, linbox01 idle: 0 GPU apps and load ≤ 1.2 at each start, tri_build25):
  - settings: default (d) against the V-cycle (m);
  - one warm-up each, then one pass;
  - gyroid 1/32 and 1/16 (21 steps), bowl 1/32 (60 steps).

  | case | setting | Newton | CG | total (s) | accuracy COM / probes rms | min audit gap | penetrating |
  |---|---|---|---|---|---|---|---|
  | gyroid 1/32 | d | 371 | 160,421 | 18.31 | 3.267e-3 / 3.241e-3 | 1.33e-7 | 0 |
  | gyroid 1/32 | m | 259 | 27,878 | 42.86 | 3.266e-3 / 3.241e-3 | 3.41e-8 | 0 |
  | gyroid 1/16 | d | 314 | 33,743 | 4.69 | 9.031e-3 / 1.001e-2 | 7.80e-7 | 0 |
  | gyroid 1/16 | m | 258 | 11,500 | 8.42 | 9.030e-3 / 1.001e-2 | 1.49e-6 | 0 |
  | bowl 1/32 | d | 317 | 44,197 | 9.23 | — | 6.51e-7 | 0 |
  | bowl 1/32 | m | 285 | 69,255 | 17.95 | — | −4.46e-6 | **144** |

  - **Gyroid:** the V-cycle cuts CG by 5.8× (1/32) and 2.9× (1/16), and Newton by 30 % and 18 %.
    - The trajectories agree: the COM differs from the default by 4.0e-7 (1/32) and 1.1e-6 (1/16), and the accuracy is unchanged.
    - Per step at 1/32, steps 0–4 (free flight) drop from 521–693 CG to 34. The landing step 6 drops from 65,365 to 6,333 (warm-up runs, `c226_warm_*_gy32.log.gz`).
    - Step 5 drops only 1.6× (11,652 → 7,287). It is not explained yet.
  - **Times** are 2.3× (1/32) and 1.8× (1/16) longer, because the V-cycle is JAX code and its per-iteration cost is not that of a kernel. They are not the measure of this iteration.
  - **The bowl FAILS the audit:** 144 penetrating samples over 60 steps, the same in the warm-up run. From step 4 the minimum audit gap stays at −4.4e-6. The total CG is also higher, because step 7 takes 33,976 CG (warm-up run).
- **Checks.** The table was recomputed from `cuda/results/c226_*_1.jsonl` against `win21_gy64.jsonl`; the step rows are from the gzipped logs. Script and driver are copied to `cuda/results/`.
- **Next step.** Iteration 227 locates the bowl's penetration: is it a certification gap (constraint points feasible, audit points between them not) or a solver feasibility failure?

## Iteration 227 — (b) item (b): the bowl's penetration is a feasibility failure of held pairs on a curved collider; restoring them gives zero penetration with the V-cycle (2026-12-19)

- **Question.** Where does the bowl's audit penetration under the V-cycle (iteration 226) come from? Is it a certification gap (constraint points feasible, audit points between them not), or a feasibility failure of the solver?
- **Diagnosis** (`cuda/diag227.py`, wrapping contact_study's audit; bowl 1/32, steps 0–5, linbox01; `cuda/results/diag227_{m,d}.jsonl.diag`, logs gzipped). Per step it also reports the minimum gap over the solver's own constraint points (98,306 samples and the guards, 291,870 points in all).
  - **With the V-cycle (m)**, at step 4: 5 constraint points are inside the collider (minimum −1.293e-5), and 6 audit samples (minimum −4.46e-6). The same holds at step 5: constraint minimum −1.294e-5, audit minimum −4.42e-6.
  - **Default (d):** the constraint minimum is 4.95e-7 at step 4 and 4.82e-7 at step 5, and the audit minimum 6.63e-7 and 6.55e-7.
  - **So this is not a certification gap.** The solver's constraint points themselves go infeasible. The audit penetration follows from them.
- **Mechanism.**
  - A pair in the working set with target 0 is *held*: the direction satisfies aᵀd = 0, and `tri_max_step` skips it so it can slide (only outside balls are kept).
  - aᵀd = 0 keeps the gap only to first order. Inside a container sphere, tangential sliding moves a point outward from the centre at second order, toward the wall. A held pair has no means of recovering this drift: later directions keep its now-negative gap constant (−1.29e-5 at steps 4 and 5).
  - The V-cycle's directions carry larger smooth tangential components, so the drift exceeds the separation.
  - Iteration 218's bowl penetration with warm-started rounds (54 samples) fits the same mechanism; not verified.
- **Change** (opt-in, `DIFF_VBD_IMPLICIT_RESTORE=1`, `gpu_device.py`): pairs that start a direction below the separation get the target sep − gap instead of 0.
  - They stay held, so they are still excluded from `max_step`.
  - A first version took them out of the held set. With the restoration alone it failed at bowl step 5 (500 Newton iterations, ratio 0.20): the container bound of a point at the separation moving tangentially is zero, which locks sliding. See `results/run_it227_attempt1.out` and the gzipped `c227_warm_r_bowl32.log` of that attempt, overwritten by the rerun.
- **Runs** (`cuda/run_it227.sh`, linbox01 idle, tri_build25; the same protocol and cases as iteration 226):
  - r = restoration alone;
  - q = restoration + V-cycle;
  - d and m are iteration 226's runs, on the same host.

  | case | setting | Newton | CG | total (s) | accuracy COM / probes rms | min audit gap | penetrating | stalled |
  |---|---|---|---|---|---|---|---|---|
  | gyroid 1/32 | d (226) | 371 | 160,421 | 18.31 | 3.267e-3 / 3.241e-3 | 1.33e-7 | 0 | 0 |
  | gyroid 1/32 | r | 365 | 149,111 | 18.77 | 3.266e-3 / 3.241e-3 | 4.54e-7 | 0 | 0 |
  | gyroid 1/32 | m (226) | 259 | 27,878 | 42.86 | 3.266e-3 / 3.241e-3 | 3.41e-8 | 0 | 0 |
  | gyroid 1/32 | q | 271 | 30,823 | 43.71 | 3.267e-3 / 3.241e-3 | 5.18e-7 | 0 | 1 |
  | bowl 1/32 | d (226) | 317 | 44,197 | 9.23 | — | 6.51e-7 | 0 | 1 |
  | bowl 1/32 | r | 337 | 59,087 | 13.17 | — | 6.51e-7 | 0 | 4 |
  | bowl 1/32 | m (226) | 285 | 69,255 | 17.95 | — | −4.46e-6 | 144 | 1 |
  | bowl 1/32 | q | 289 | **2,014** | 14.94 | — | 6.43e-7 | **0** | 3 |
  | gyroid 1/16 | d (226) | 314 | 33,743 | 4.69 | 9.031e-3 / 1.001e-2 | 7.80e-7 | 0 | 0 |
  | gyroid 1/16 | r | 328 | 38,678 | 5.04 | 9.030e-3 / 1.001e-2 | 6.66e-7 | 0 | 1 |
  | gyroid 1/16 | m (226) | 258 | 11,500 | 8.42 | 9.030e-3 / 1.001e-2 | 1.49e-6 | 0 | 0 |
  | gyroid 1/16 | q | 292 | 14,662 | 15.39 | 9.029e-3 / 1.001e-2 | 7.79e-7 | 0 | 0 |

- **Reading.**
  - **With the restoration, the V-cycle passes every audit,** and the bowl's CG falls from 44,197 (default) to 2,014: 22×. The bowl after landing takes 11–31 CG per step, against 400–900 for block-Jacobi.
  - **Against the default, q cuts CG** by 5.2× (gyroid 1/32), 22× (bowl) and 2.3× (gyroid 1/16), at unchanged accuracy (COM agreement 4.5e-7 / 3.1e-7 / 9.1e-7 with r).
  - **Times** are those of the JAX V-cycle and not the measure.
  - **The restoration alone (r) costs the bowl** +43 % time (13.17 against 9.23 s) and 4 stalled steps against 1. The default needs no restoration (zero penetration), so it stays tied to the V-cycle.
  - **Variance:** the warm-up run of q on gyroid 1/32 took 246,815 CG with 7 host-solve fallbacks (flag 4). The host path runs block-Jacobi, without the V-cycle: step 9 alone took 135,434 CG. The measured pass had 2 fallbacks and 30,823 CG. So the fallbacks, not the V-cycle, carry the variance.
- **Checks.** The tables were recomputed from `cuda/results/c227_*_1.jsonl` and `c226_*_1.jsonl` against `win21_gy64.jsonl`. Flag-4 counts and step rows are from the gzipped logs; diagnostic values from `diag227_*.jsonl.diag`.
- **Next step.** Iteration 228 reduces the stalls and fallbacks of the restoration, which carry the variance.
  - **The change:** restore only below RESTORE_BELOW · sep, with RESTORE_BELOW = 0.5. Pairs held at the separation sit a rounding below it, and their targets churn the rounds. The variable is already in `gpu_device.py`; its default of 1.0 is iteration 227's behaviour.
  - **The runs:** q against q at 0.5, with two passes, because of the variance.
  - **After that:** the V-cycle in the host fallback path, then the CUDA V-cycle, so the window can be timed against block-Jacobi.

## Iteration 228 — (b) item (b): the restoration on first attempts only is robust over three runs per case; a 0.5 sep threshold fails (2026-12-19)

- **Question.** Can the stalls and host fallbacks of the restoration (iteration 227) be cut without losing zero penetration, by restoring only pairs below 0.5 · sep?
- **First finding: a defect in iteration 227's restoration** (`results/run_it228_attempt1.out`, `c228_attempt1_warm_q_gy32.log.gz`). Rerun with iteration 227's settings (q), gyroid 1/32 failed at step 10: 500 Newton iterations, 490 redone directions, ratio 4.2e-5.
  - The restoration targets were also set in the target-free redo of a non-descent direction (`targets` = 0). So the redo repeated the non-descent direction.
  - Iteration 227's 7-fallback warm-up run fits this defect.
  - **Fix:** the restoration applies only when `targets` > 0, the first attempt. The redo stays target-free. The batch was stopped and rerun with the fix.
- **Settings** (`cuda/run_it228.sh`, linbox01 idle, tri_build25; one warm-up and two interleaved passes):
  - q: V-cycle + restoration (first attempt only), `RESTORE_BELOW` = 1;
  - h: the same with `DIFF_VBD_IMPLICIT_RESTORE_BELOW=0.5`.

  | case | setting | pass | Newton | CG | total (s) | accuracy COM / probes rms | min audit gap | penetrating | stalled | flag-4 fallbacks |
  |---|---|---|---|---|---|---|---|---|---|---|
  | gyroid 1/32 | q | 1 | 246 | 24,462 | 35.06 | 3.265e-3 / 3.242e-3 | 4.79e-7 | 0 | 0 | 1 |
  | gyroid 1/32 | q | 2 | 267 | 30,093 | 36.58 | 3.268e-3 / 3.241e-3 | 4.65e-7 | 0 | 0 | 1 |
  | gyroid 1/32 | h | 1 | **failed** at step 6 (500 Newton, ratio 9.97) | | | | | | | |
  | gyroid 1/32 | h | 2 | 244 | 32,593 | 31.97 | 3.266e-3 / 3.241e-3 | 6.77e-7 | 0 | 0 | — |
  | bowl 1/32 | q | 1 | 280 | 1,904 | 14.66 | — | 6.43e-7 | 0 | 2 | 0 |
  | bowl 1/32 | q | 2 | 294 | 2,122 | 15.36 | — | 6.43e-7 | 0 | 2 | 0 |
  | bowl 1/32 | h | 1 | 276 | 1,608 | 13.99 | — | 3.31e-7 | 0 | 2 | — |
  | bowl 1/32 | h | 2 | 276 | 1,608 | 14.00 | — | 3.31e-7 | 0 | 1 | — |
  | gyroid 1/16 | q | 1 | 387 | 21,138 | 15.46 | 9.029e-3 / 1.001e-2 | 5.19e-7 | 0 | 0 | 0 |
  | gyroid 1/16 | q | 2 | 292 | 13,992 | 9.48 | 9.030e-3 / 1.001e-2 | 1.13e-6 | 0 | 0 | 0 |
  | gyroid 1/16 | h | 1 | 332 | 15,502 | 12.99 | 9.028e-3 / 1.001e-2 | 5.20e-7 | 0 | 0 | — |
  | gyroid 1/16 | h | 2 | 298 | 15,957 | 12.82 | 9.029e-3 / 1.001e-2 | 4.65e-7 | 0 | 1 | — |

  - **h FAILED:** gyroid 1/32 diverged at step 6 in the warm-up and in pass 1 (ratio 9.97). Pairs between 0.5 sep and sep are held without restoration; the cause of the divergence was not analysed. The threshold stays at 1 (`RESTORE_BELOW` remains an opt-in variable).
  - **q is robust over 9 runs** (warm-up plus 2 passes × 3 cases): all converge, zero penetration, at most one flag-4 fallback per run, and the same accuracy as the default.
  - Against the default of iteration 226 (same host), q cuts CG by 5.3–6.6× on gyroid 1/32 (24,462–30,093 against 160,421), 21–23× on the bowl (1,904–2,122 against 44,197) and 1.6–2.4× on gyroid 1/16 (21,138 / 13,992 against 33,743).
  - Gyroid 1/16 varies between passes: 387 against 292 Newton iterations.
- **Checks.** The table was recomputed from `cuda/results/c228_*_{1,2}.jsonl` against `win21_gy64.jsonl`. Flag-4 counts were grepped from the gzipped logs; the RUN_OK / RUN_FAIL lines are in `run_it228.out`.
- **Next step.** The configuration for item (b) is q: the V-cycle with restoration on first attempts. Its counts are settled; its time is not.
  - **Iteration 229:** profile a q window on the device (gyroid 1/32, `DIFF_VBD_JAX_PROFILE`). It measures the cost per V-cycle PCG iteration and its parts: fine matvecs, transfers, coarse matvecs, the 4h triangular solves, and the setup per Newton iteration (coarse assembly, 4h Galerkin scatter, dense Cholesky). These are compared with tri_pcgp's 39.8 µs per block-Jacobi iteration (iteration 212).
  - That sets the budget for a CUDA V-cycle and says which parts are worth a kernel.

## Iteration 229 — (b) item (b): what a V-cycle costs on the device — 615 µs per application, 77 % of it the dense 4h triangular solves (2026-12-19)

- **Question.** How much does one V-cycle application cost on the device against a block-Jacobi PCG iteration, and which parts carry it? That sets the budget for making the window faster.
- **First attempt: a device trace** (`cuda/run_prof229.sh`, solve calls 6–8 of gyroid 1/32 with q; `results/p229/`). It does not measure the V-cycle.
  - Step 5 went to the host path (flag 3 twice, then flag 4).
  - Its first direction crosses 6,954 pairs at once (`round 1 set 0 targets 0 add 6954`). The V-cycle gives near-Newton directions in free flight, much longer than truncated block-Jacobi ones, so the landing working set overflows the device capacities.
  - This is why step 5 gains only 1.6× (iteration 226). The trace is dominated by host rounds and their eigendecompositions.
- **Measurement** (`cuda/bench229.py`, linbox01 idle).
  - **States:** the starts of steps 5, 6 and 7 of gyroid 1/32 under q.
  - **Method:** 50 applications chained inside one jit (`lax.fori_loop`), so per-call dispatch is amortised; median of 10 repeats.
  - **The comparison:** block-Jacobi is `tri_pcg` for 200 iterations, per iteration.
  - A first version timed single calls (dispatch included: matvec 137 µs). A second rebuilt the jit on every call, so its part timings exceeded the whole. Both were discarded; the numbers below are the third version (`results/bench229.jsonl`).

  | state | V-cycle (µs) | fine matvec (µs) | 2h matvec (µs) | 4h: two dense triangular solves (µs) | block-Jacobi PCG iteration (µs) | setup per Newton iteration (ms) | of which dense Cholesky (ms) |
  |---|---|---|---|---|---|---|---|
  | start of step 5 | 611.6 | 21.7 | 20.2 | 474.5 | 31.2 | 15.69 | 8.04 |
  | start of step 6 | 638.3 | 22.4 | 20.7 | 477.4 | 31.4 | 15.71 | 8.03 |
  | start of step 7 | 614.7 | 21.9 | 20.4 | 476.3 | 31.4 | 15.77 | 8.09 |

  - The 4h level has 2,433 dofs. Its two dense triangular solves are **77 %** of a V-cycle. The rest (3 fine and 3 coarse matvecs, transfers, smoothers) is about 140 µs.
  - Half the setup is the dense Cholesky.
- **Budget** (gyroid 1/32 window, q, iteration 228).
  - **V-cycle:** 24,462–30,093 iterations × 615 µs ≈ 15–19 s.
  - **Setup:** 246–267 Newton iterations × 15.7 ms ≈ 4 s, against 160,421 × 31.3 µs ≈ 5.0 s of block-Jacobi PCG.
  - **To win,** a V-cycle must cost under about 150 µs and the setup under about 5 ms per Newton iteration.
- **Next step.** Iteration 230 removes the two largest costs. It is measured with bench229 and then on the windows.
  - **The 4h solve:** apply the explicit inverse of A₄ as one dense matvec (2,433² doubles, 47 MB, about 30 µs at the device's bandwidth) in place of the two triangular solves. The inverse costs about 2,433³ flops once per Newton iteration.
  - **The setup:** refresh the coarse operators only once per step, and when the working set changes size by more than a set fraction, in place of every Newton iteration. A lagged preconditioner is still SPD, so PCG converges; the counts measure the loss.

## Iteration 230 — (b) item (b): the explicit 4h inverse makes a V-cycle 152 µs and setting up once per step makes the setup negligible, but the V-cycle window is still 1.3–2.0× slower than block-Jacobi (2026-12-19)

- **Question.** With the two largest costs of iteration 229 removed, is the V-cycle window faster than block-Jacobi on the same host?
- **Change** (opt-in).
  - **`multigrid.py`:** A₄ is inverted explicitly once per setup, and the 4h correction is one dense matvec. `DIFF_VBD_IMPLICIT_MG_TRSV=1` restores the triangular solves.
  - **`gpu_device.py`, `DIFF_VBD_IMPLICIT_MG_LAG=1`:** the coarse operators are built once per step, at u₀, and reused by every Newton iteration of the step.
  - `multigrid.make_device_vcycle` exposes the coarse operator for benchmarks (`setup.coarse_op`).
- **Cost per application** (`cuda/bench229.py` rerun, `results/bench230.jsonl`; the same states as iteration 229):
  - V-cycle: 147.3–155.2 µs, against 611.6–638.3 µs with the triangular solves.
  - Setup per call: 59.3–59.6 ms, against 15.7 ms.
- **Forming the inverse** (`cuda/inv230.py`, `results/inv230.json`; SPD 2,433 × 2,433 on the device):

  | method | time (ms) |
  |---|---|
  | Cholesky alone | 8.67 |
  | `cho_solve` with the identity | 49.6 |
  | triangular inverse and gemm | 50.9 |
  | `jnp.linalg.inv` | 51.3 |
  | `eigh` | 142.2 |

  All agree with NumPy to ≤ 7.3e-15 (relative). The explicit inverse therefore pays only when the setup is rare, which is what `MG_LAG` does.
- **Windows** (`cuda/run_it230.sh`, linbox01 idle, tri_build25; one warm-up and two interleaved passes). Settings:
  - d: default (block-Jacobi);
  - t: iteration 228's q (setup every Newton iteration, triangular solves);
  - l: explicit inverse + setup once per step.

  | case | setting | pass | total (s) | Newton | CG | accuracy COM / probes rms | min audit gap | penetrating | stalled | flag-4 fallbacks |
  |---|---|---|---|---|---|---|---|---|---|---|
  | gyroid 1/32 | d | 1 / 2 | 17.04 / 18.21 | 357 / 374 | 142,587 / 151,472 | 3.266e-3 / 3.241e-3 | 6.2e-7 | 0 | 0 / 1 | 0 / 0 |
  | gyroid 1/32 | t | 1 / 2 | 39.00 / 27.98 | 261 / 227 | 29,781 / 22,686 | 3.266e-3 / 3.241e-3 | 8.9e-8 | 0 | 0 / 0 | 1 / 1 |
  | gyroid 1/32 | l | 1 / 2 | 34.36 / 23.30 | 282 / 269 | 34,636 / 31,504 | 3.265e-3 / 3.241e-3 | 5.9e-7 | 0 | 1 / 0 | 1 / 1 |
  | bowl 1/32 | d | 1 / 2 | 8.84 / 10.31 | 312 / 331 | 42,699 / 48,189 | — | 6.51e-7 | 0 | 0 / 2 | 0 / 0 |
  | bowl 1/32 | t | 1 / 2 | 15.84 / 14.68 | 301 / 287 | 2,191 / 1,960 | — | 6.43e-7 | 0 | 4 / 2 | 0 / 0 |
  | bowl 1/32 | l | 1 / 2 | 11.49 / 11.05 | 272 / 264 | 1,701 / 1,645 | — | 2.55e-6 | 0 | 2 / 1 | 0 / 0 |
  | gyroid 1/16 | d | 1 / 2 | 4.69 / 5.84 | 314 / 312 | 34,891 / 34,232 | 9.030e-3 / 1.001e-2 | 1.2e-6 | 0 | 0 / 0 | 0 / 1 |
  | gyroid 1/16 | t | 1 / 2 | 11.16 / 10.01 | 294 / 270 | 12,885 / 15,578 | 9.030e-3 / 1.001e-2 | 1.1e-6 | 0 | 0 / 0 | 0 / 1 |
  | gyroid 1/16 | l | 1 / 2 | 13.82 / 8.19 | 324 / 303 | 17,696 / 17,460 | 9.03e-3 / 1.001e-2 | 4.7e-7 | 0 | 0 / 0 | 0 / 1 |

  - **Every run is accurate and clean:** all 18 have zero penetration and the default's accuracy.
  - **l against t:** l cuts the time by 12–17 % on gyroid 1/32 and 25–27 % on the bowl. Gyroid 1/16 is mixed (+24 % / −18 %).
  - **l against d (FAILED as a speed-up):** l is still 1.3–2.0× slower on gyroid 1/32, 1.1–1.3× on the bowl and 1.4–2.95× on gyroid 1/16, though it does 4.5× (gyroid 1/32) and 27× (bowl) less CG.
- **Where l loses** (step rows of `c230_{d,l}_gy32_{1,2}.log.gz`):
  - **Landing, steps 5–6:** l takes 15.03 / 11.72 s against 8.89 / 9.28 s for d. The CG cost alone cannot explain this: on step 6, 7,475 V-cycles × 152 µs ≈ 1.1 s, against d's 61,806 × 31 µs ≈ 1.9 s. So per-round costs outside the PCG dominate in l.
  - **Steps 7–20:** l takes 18.48 / 10.73 s against 7.45 / 8.21 s for d. Pass 1 of l has four steps of 2.66–3.04 s (steps 11, 15, 16 and 19), where pass 2 takes 0.36–0.83 s on the same steps.
    - These match recompilations of the step at new capacities. The V-cycle's index arrays are closed over as constants, so the compiled step is large and slow to compile.
    - Otherwise the steady steps are at parity: l takes 0.33–0.41 s and d 0.36–0.40 s on steps 14 and 17–18.
- **Checks.** The table was recomputed from `cuda/results/c230_*_{1,2}.jsonl` against `win21_gy64.jsonl`. Step times are from the gzipped logs; benchmark rows from `bench230.jsonl` and `inv230.json`.
- **Next step.** Iteration 231 traces what l spends outside the PCG, on step 6 (solve call 7) and on two steady steps, against d. It uses kernel sums and the count of kernels launched per round. Two suspects:
  - XLA's lowering of the JAX V-cycle loop: about 30 small kernels per iteration and a device-to-host condition per iteration;
  - recompilation, from the V-cycle's constants embedded in the compiled step. If so, pass them as arguments instead.

  That decides between moving the V-cycle into a CUDA kernel (inside `tri_pcgp`) and fixing the JAX path.

## Iteration 231 — why the V-cycle loses at landing: capacities left high after a host fallback (P2 (b), item b)

- **Question.** Iteration 230's l (explicit-inverse V-cycle, setup once per step) did 4.5× less CG than d (block-Jacobi) on gyroid 1/32 but was 1.3–2.0× slower, mostly in steps 5–6. Where does l spend the time outside the PCG?
- **Profile** (`cuda/run_prof231.sh`, linbox01 idle, tri_build25; gyroid 1/32, JAX trace of solve call 7 = step 6, plus a per-round trace of the working set; `cuda/results/p231/`):
  - **Kernel time on step 6:** l 9.574 s (span 10.338 s), d 5.992 s (span 6.271 s).
  - **l, top kernels:**
    - `pchol_update_kernel` 1.415 s and `pchol_gpanel_kernel` 0.880 s, 105,920 launches each;
    - `matvec_kernel` 1.158 s (49,215);
    - V-cycle reductions `input_reduce_fusion_76/75/64`: 1.104 + 0.645 + 0.539 s, the first two 31,737 launches each;
    - `ltl_kernel` 0.709 s.
  - **d, top kernels:** `pcgp_kernel` 2.725 s (1,302); `pchol_gpanel_kernel` 0.664 s (13,672); `ltl_kernel` is not in the top ten.
  - **The working sets are the same.** The round traces (`tr231_{l,d}.log`) give 950 factorisations for l against 1,035 for d, mean m 252 / 255, nt 143 / 142, rank 118 / 115. So the 7.7× more panel launches in l do not come from more or bigger factorisations.
- **Cause: capacities.** In l, step 5 overflowed twice, which raised the capacities to [32768, 32768, 2048]. It then fell back to the host solver (flag 4).
  - The host path never resizes the capacities, so step 6 factored every working set at T = 2048.
  - `tri_pchol` launches two kernels per 32-column panel of T, whatever the rank: 64 panels per factorisation instead of 8, and `ltl` scaled with T² the same way.
  - The default path has the same flaw on any flag-4 fallback. Here d had none in steps 0–20.
- **Change.** `DIFF_VBD_IMPLICIT_CAPS_AFTER_HOST=1` (opt-in, `gpu_device.py`, in `solve()`'s flag-≠-0 branch): after the host solve, set `_step_caps` from the host's final active-set size a, as [p, p, min(q, TCAP_MAX)] with p = `_pow2(1.5a + 32, 128)` and q = `_pow2(1.5a + 32, 64)`. The logs show it fires as `caps after host solve: [256, 256, 256]`.
- **Expectation.** The fix should restore l's step 6 to near d's kernel time. On d it should change nothing (no fallbacks).
- **Windows** (`cuda/run_it231.sh`, linbox01 idle at every launch, tri_build25; one warm-up and two interleaved passes; all 36 runs `RUN_OK`). Settings:
  - d: default;
  - c: d + CAPS_AFTER_HOST;
  - l: as in iteration 230;
  - k: l + CAPS_AFTER_HOST.

  | case | setting | pass | total (s) | Newton | CG | accuracy COM / probes rms | min audit gap | penetrating | stalled | flag-4 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | gyroid 1/32 | d | 1 / 2 | 17.69 / 17.62 | 371 / 378 | 150,463 / 153,980 | 3.266e-3 / 3.241e-3 | 3.6e-7 | 0 | 0 / 0 | 0 / 0 |
  | gyroid 1/32 | c | 1 / 2 | 18.66 / 17.92 | 393 / 368 | 151,838 / 167,526 | 3.265e-3 / 3.241e-3 | 4.1e-7 | 0 | 0 / 0 | 0 / 0 |
  | gyroid 1/32 | l | 1 / 2 | 30.18 / 24.14 | 307 / 263 | 39,353 / 31,268 | 3.266e-3 / 3.241e-3 | 3.6e-7 | 0 | 0 / 1 | 1 / 1 |
  | gyroid 1/32 | k | 1 / 2 | 24.12 / 21.44 | 260 / 266 | 32,752 / 34,246 | 3.266e-3 / 3.241e-3 | 2.9e-7 | 0 | 0 / 1 | 1 / 1 |
  | bowl 1/32 | d | 1 / 2 | 10.34 / 9.59 | 325 / 323 | 46,621 / 46,000 | — | 6.51e-7 | 0 | 3 / 1 | 0 / 0 |
  | bowl 1/32 | c | 1 / 2 | 10.25 / 9.47 | 325 / 321 | 46,665 / 45,464 | — | 6.51e-7 | 0 | 2 / 1 | 0 / 0 |
  | bowl 1/32 | l | 1 / 2 | 11.68 / 12.02 | 276 / 291 | 1,781 / 2,083 | — | 2.55e-6 | 0 | 3 / 3 | 0 / 0 |
  | bowl 1/32 | k | 1 / 2 | 12.33 / 11.30 | 290 / 270 | 2,039 / 1,803 | — | 2.55e-6 | 0 | 2 / 1 | 0 / 0 |
  | gyroid 1/16 | d | 1 / 2 | 4.83 / 4.80 | 330 / 328 | 36,609 / 35,762 | 9.030e-3 / 1.001e-2 | 1.4e-6 | 0 | 1 / 1 | 0 / 0 |
  | gyroid 1/16 | c | 1 / 2 | 4.90 / 4.93 | 321 / 325 | 35,963 / 36,609 | 9.029e-3 / 1.001e-2 | 7.5e-7 | 0 | 0 / 0 | 0 / 0 |
  | gyroid 1/16 | l | 1 / 2 | 8.09 / 8.73 | 330 / 316 | 19,196 / 18,100 | 9.03e-3 / 1.001e-2 | 3.6e-7 | 0 | 0 / 0 | 0 / 0 |
  | gyroid 1/16 | k | 1 / 2 | 7.97 / 8.06 | 306 / 275 | 16,305 / 15,912 | 9.028e-3 / 1.001e-2 | 1.7e-6 | 0 | 0 / 0 | 0 / 0 |

  (Min audit gap is the smaller of the two passes.)

  Step times on gyroid 1/32, passes 1 / 2, from the `step N … s` rows of the logs:

  | setting | steps 5–6 (s) | step 6 (s) | steps 7–20 (s) | slowest of steps 7–20 (s) |
  |---|---|---|---|---|
  | d | 8.88 / 8.24 | 6.15 / 5.83 | 8.08 / 8.68 | 1.87 / 1.68 |
  | l | 15.03 / 12.08 | 11.34 / 8.50 | 14.29 / 11.20 | 4.41 / 1.83 |
  | k | 12.92 / 11.10 | 8.74 / 6.95 | 10.32 / 9.44 | 1.81 / 1.21 |

- **Result.**
  - **All 36 runs are accurate and clean:** zero penetration, and the same accuracy as the default.
  - **The fix works where it fires.** k's step 6 is 8.74 / 6.95 s against l's 11.34 / 8.50 s, and the gyroid 1/32 window drops to 24.12 / 21.44 s from 30.18 / 24.14 s.
  - **On the default path it is neutral, as expected:** c ≈ d within noise. Neither setting had a fallback in these windows, so this table does not test the fix on d's path.
  - **The V-cycle is still not a speed-up.** k is 1.2–1.4× slower than d on gyroid 1/32, 1.1–1.3× on the bowl and 1.6–1.7× on gyroid 1/16.
    - The remaining gap at landing (k's step 6, 7.0–8.7 s, against d's 5.8–6.2 s) is at the scale of the V-cycle's reductions in the profile (about 2.3 s of `input_reduce_fusion` kernels on step 6). These are the `segment_sum` restrictions: the two largest take 34.8 and 20.3 µs per call (1.104 s and 0.645 s over 31,737 calls each).
    - Steps 7–20 are still 1.1–1.3× slower in k.
- **Checks.**
  - Both tables were recomputed from `cuda/results/c231_*_{1,2}.jsonl` and `.log` against `win21_gy64.jsonl` (scratchpad `an230.py`, extended to read the plain logs).
  - Kernel sums were recomputed from `p231/p231_{l,d}_7_7.trace.json.gz` (scratchpad `tr.py`). The capacity lines were taken from the k logs.
- **Next step (iteration 232).** Replace the V-cycle's `segment_sum` restriction and the scatter-based prolongation with gathers over a padded CSR of the transposed transfer. Each coarse row gathers its fine contributions, with no atomics and no sort. Then:
  - measure the V-cycle alone (`bench229.py`);
  - rerun d / k on the three windows.

  If k still loses to d after that, the remaining option is to move the V-cycle into the CUDA PCG (`tri_pcgp`) as a fused coarse correction.

## Iteration 232 — gather-based V-cycle transfers: no gain; a cost model of why the V-cycle loses (P2 (b), item b)

- **Question.** Iteration 231 put about 2.3 s of step 6 in the V-cycle's `segment_sum` reductions. Do gathers over padded rows (ELL) of the transfer operators make the V-cycle cheaper?
- **Change.** `DIFF_VBD_IMPLICIT_MG_GATHER=1` (opt-in, `multigrid.py`). Each of the four transfers (prolong / restrict at 2h and 4h) becomes `einsum("ik,ikj->ij", w, x[idx])` over padded rows built by `_ell`. There are no atomics and no sort. A local check of `_ell` against `np.bincount` on a small matrix gives identical results.
- **Benchmark** (`cuda/bench232.py`, linbox01 idle, tri_build25; gyroid at the starts of steps 5–7). Both V-cycles are built in one process on the same state. 50 applications are chained inside one jit (as in `bench229.py`, third version), and the time is the median over 10 runs, divided by 50.

  | res | state | V-cycle, scatter (µs) | V-cycle, gather (µs) | setup, scatter / gather (ms) | apply rel. diff | setup rel. diff |
  |---|---|---|---|---|---|---|
  | 32 | step 5 | 138.1 | 163.8 | 59.20 / 59.53 | 1.2e-14 | 1.7e-14 |
  | 32 | step 6 | 142.2 | 163.9 | 59.34 / 59.18 | 5.7e-15 | 1.1e-14 |
  | 32 | step 7 | 157.4 | 163.1 | 59.03 / 59.25 | 9.7e-15 | 9.0e-15 |
  | 16 | step 5 | 77.8 | 78.8 | 6.29 / 6.36 | 4.0e-14 | 2.5e-14 |
  | 16 | step 6 | 76.0 | 77.4 | 6.35 / 6.37 | 6.5e-15 | 8.4e-15 |
  | 16 | step 7 | 77.4 | 78.9 | 6.30 / 6.30 | 2.7e-14 | 3.0e-14 |

- **Result (FAILED).**
  - The gather version is the same to rounding, but 4–19 % slower at res 32 and 1–2 % slower at res 16. XLA already fuses the `segment_sum` scatters well enough.
  - The 2.3 s of reductions in the step-6 profile are a consequence of the number of V-cycles, not of an inefficient transfer. They are not the lever.
  - The flag stays off.
- **Cost model** (res 32 per-operation costs from `bench230.jsonl` and this table; CG counts from iteration 231).
  - **Cost per PCG iteration:**
    - V-cycle: 138–157 µs;
    - PCG matvec: 22.4 µs;
    - one V-cycle PCG iteration: ≥ 160–180 µs;
    - one fused block-Jacobi iteration (`pcgp`): 31.4 µs;
    - ratio: 5.1–5.7×.
  - **Gyroid 1/32:** the V-cycle cuts CG only 4.4–4.7× (d 150,463 / 153,980 against k 32,752 / 34,246). It therefore cannot win on PCG time, whatever the transfers cost.
  - **Bowl 1/32:** the CG cut is 23–26×, so the PCG time drops from about 46,000 × 31.4 µs ≈ 1.4 s to about 1,900 × 170 µs ≈ 0.3 s. But the setup costs 59 ms per step, about 1.2 s over the window, which brings the PCG work back to near parity. That matches k ≥ d on the bowl.
  - **Contents of the V-cycle at res 32:**
    - two fine matvecs: 2 × 22.4 µs;
    - two coarse matvecs: 2 × 20.4 µs;
    - the dense 4h inverse product: 2,433 dofs, a 47 MB matrix, about 50 µs at the memory bandwidth;
    - the transfers and smoothing: the rest.
  - **Contents of the setup:** about 50 ms of the 59 ms is forming the 4h inverse (iteration 230's `cho_solve` against the identity, 49.6 ms).
- **Checks.** The table was recomputed from `cuda/results/bench232.jsonl` (both res values `BENCH_OK`, `bench232.out`). The CG counts are from iteration 231's table.
- **Next step (iteration 233).** Make the coarsest dense level small with a third level (8h, Galerkin from 4h, dense inverse at 8h). Inverse 4h smoothing then replaces the 4h direct solve. Expected:
  - the dense product drops from about 50 µs to a few µs;
  - the inverse from about 50 ms to about 1 ms;
  - for gyroid 1/32, a V-cycle of about 100 µs, so about 120 µs per iteration against 31.4 × 4.5 ≈ 140 µs for block-Jacobi.

  That would be a marginal win, provided the CG count holds. If the three-level cycle does not reach parity, the remaining route is the fused CUDA V-cycle inside `tri_pcgp`, which removes the JAX per-kernel overhead.

## Iteration 233 — a four-level V-cycle: cheaper per cycle at 1/32, weaker in the Newton windows; window timings invalid (host not idle) (P2 (b), item b)

- **Question.** Iteration 232 traced the V-cycle's cost at res 32 to the dense 4h level (about 50 µs per product, about 50 ms to invert at setup). Does a fourth level close the gap to block-Jacobi? In the four-level cycle, the 4h level is kept block-sparse and smoothed, and the dense solve moves to 8h.
- **Change.** `DIFF_VBD_IMPLICIT_MG_LEVELS=4` (opt-in, `multigrid.py`; default 3).
  - **4h operator:** the Galerkin product of the 2h operator, stored block-sparse. Its pattern is the unique (I, J) pairs of the existing Galerkin scatter, now factored out as `_galerkin_scatter`. A missing diagonal block raises.
  - **4h smoothing:** damped block-Jacobi (ω = 0.6) with inverted, symmetrised diagonal blocks.
  - **8h:** `coarse_space(..., 8)` with the transfer `nested_transfer(s4, s8)`, which raises if the spaces are not nested. The Galerkin product from 4h is factored densely and inverted explicitly.
  - **4h solve inside the V-cycle:** smooth, 8h correction, smooth. The 4h↔8h transfers use the padded-row gathers of iteration 232.
  - **Level count read once:** `make_device_vcycle` reads it once, because setup and apply are traced later (this caught a benchmark bug before it ran).
- **Expectation.** At res 32: a V-cycle of about 100 µs (from 140–157 µs), setup of about 10 ms (from 59 ms), and PCG counts within a few iterations.
- **Benchmark** (`cuda/bench233.py` via `cuda/run_b233.sh`, linbox01).
  - **Idle gating:** each resolution started only after 3 minutes with no GPU compute apps, and `gpu_apps 0` was recorded before and after each. Another session's jobs (newton_mk tests in `~/diff-mat-char`, under my account) ran between the two resolutions; the script waited for them (`bench233.out`).
  - **Method:** both cycles were built in one process on the same state. Times are as in iteration 232. PCG iterations are a plain (unprojected) PCG to rtol 1e-6 on a random right-hand side.

  | res | state | V-cycle, 3 / 4 levels (µs) | setup, 3 / 4 levels (ms) | PCG iters, 3 / 4 levels | 2h values rel. diff | V-cycle output rel. diff |
  |---|---|---|---|---|---|---|
  | 32 | step 5 | 142.4 / 98.5 | 59.13 / 12.16 | 33 / 35 | 4.4e-16 | 7.0e-4 |
  | 32 | step 6 | 155.0 / 100.3 | 59.11 / 12.01 | 35 / 36 | 3.2e-16 | 7.8e-4 |
  | 32 | step 7 | 156.6 / 98.9 | 59.05 / 12.09 | 36 / 36 | 3.3e-16 | 5.9e-4 |
  | 16 | step 5 | 78.0 / 88.6 | 6.35 / 3.76 | 19 / 20 | 2.2e-16 | 6.8e-4 |
  | 16 | step 6 | 76.1 / 85.0 | 6.31 / 3.69 | 19 / 21 | 4.2e-16 | 4.7e-4 |
  | 16 | step 7 | 76.4 / 85.2 | 6.34 / 3.72 | 19 / 21 | 1.6e-16 | 8.0e-4 |

  - **res 32: as expected.** The V-cycle is 31–37 % cheaper, the setup 4.9× cheaper, and the PCG count is up by at most 2.
  - **res 16:** the dense 4h level is already small, so the fourth level costs 11–14 % per cycle.
  - The V-cycle outputs differ by about 7e-4 because the coarse solve changed. The 2h operator is identical.
- **Windows** (`cuda/run_it233.sh`, linbox01, tri_build25; one warm-up and two interleaved passes). Settings:
  - d: default;
  - k: three levels + `CAPS_AFTER_HOST`, as in iteration 231;
  - f: k + four levels.

  26 of 27 runs are `RUN_OK`.
  - **The timings are INVALID and are not tabulated.** The host was not idle during the passes. The 1-minute load at the start of each run was 1.0–2.5 (`HOST` rows of `run_it233.out`), against about 1.0 in iteration 231. Another session's jobs held the GPU at times, which forced 9 waits. d on gyroid 1/32 took 20.70–22.78 s, against 17.62–17.69 s in iteration 231 on the same code, and k on gyroid 1/16 took 13.7–14.7 s against 8.0–8.1 s. The script gates only at the start of each run, so the load overlapped with runs.
  - **Counts and audits do not depend on load,** so they stand:

  | case | setting | pass | Newton | CG | accuracy COM / probes rms | min audit gap | penetrating | flag-4 |
  |---|---|---|---|---|---|---|---|---|
  | gyroid 1/32 | d | 1 / 2 | 368 / 389 | 151,218 / 166,468 | 3.266e-3 / 3.242e-3 | 3.5e-7 | 0 | 0 / 0 |
  | gyroid 1/32 | k | 1 / 2 | 277 / 235 | 32,475 / 24,655 | 3.268e-3 / 3.242e-3 | 3.1e-7 | 0 | 1 / 1 |
  | gyroid 1/32 | f | 1 / 2 | 342 / 296 | 43,922 / 35,185 | 3.268e-3 / 3.241e-3 | 4.2e-7 | 0 | 1 / 1 |
  | bowl 1/32 | d | 1 / 2 | 319 / 327 | 44,773 / 47,255 | — | 6.51e-7 | 0 | 0 / 0 |
  | bowl 1/32 | k | 1 / 2 | 289 / 275 | 2,051 / 1,821 | — | 2.55e-6 | 0 | 0 / 0 |
  | bowl 1/32 | f | 1 / 2 | 286 / 282 | 1,982 / 1,972 | — | 7.56e-7 | 0 | 0 / 0 |
  | gyroid 1/16 | d | 1 / 2 | 318 / 316 | 33,373 / 33,002 | 9.029e-3 / 1.001e-2 | 6.7e-7 | 0 | 0 / 0 |
  | gyroid 1/16 | k | 1 / 2 | 342 / 317 | 19,954 / 18,364 | 9.03e-3 / 1.001e-2 | 1.15e-6 | 0 | 0 / 0 |
  | gyroid 1/16 | f | 1 / 2 | FAILED / 345 | — / 20,927 | — / 9.030e-3, 1.001e-2 | 1.6e-8 | 0 | 1 / 0 |

- **Result.**
  - **The fourth level weakens the preconditioner inside the projected Newton solve.** On gyroid 1/32, f takes 23–26 % more Newton iterations and 35–43 % more CG than k. The benchmark's plain PCG at step starts showed only 0–6 % more iterations.
  - **f failed once:**
    - **Where:** `c233_f_gy16_1`, step 6.
    - **What happened:** the device step returned flag 4, and the host fallback (the JAX reference `super().solve`, which does not use the V-cycle) then ran 500 Newton iterations at ratio 0.127 with zero line-search steps, so the run raised.
    - **In pass 2:** the same step converged, but to a minimum audit gap of 1.6e-8.
    - **Reading:** the device path, under the weaker preconditioner, may be reaching states the host fallback cannot recover from. This is not settled.
  - **Physical accuracy:** every completed run has zero penetration and the reference accuracy.
  - **Status:** four levels is not adopted. The flag stays off and the three-level default stays.
- **Checks.**
  - The benchmark table was recomputed from `cuda/results/bench233.jsonl`.
  - The windows table was recomputed from `c233_*_{1,2}.jsonl` and `.log` against `win21_gy64.jsonl`, with `cuda/results/an233.py`, a durable copy of the analysis script; the scratchpad copies were lost. The `RUN_FAIL` row and traceback are from `run_it233.out` and `c233_f_gy16_1.log`.
  - The loads and waits are from `run_it233.out`.
- **Next step.** Rerun the d / k window timings only on a host that stays idle for the whole run, gated on load as well as GPU apps, with the load recorded after each run so contaminated runs are rejected. Until then the per-window verdict for k stays as in iteration 231: 1.2–1.4× slower than d on gyroid 1/32.
  - **Cost model for multigrid in JAX:** within this framework, item (b) has reached the point where a fused CUDA V-cycle inside `tri_pcgp` is the only route left with a clear margin.
  - **Before building it:** report to the user that linbox01 is shared with another session's GPU work, since the window timings depend on it.

## Iteration 234 — d / k windows with whole-run contamination checks and compile time separated: the JAX V-cycle does not win per window, and k penetrates once on gyroid 1/32 (P2 (b), item b) (2026-12-20)

- **Question.** Iteration 233's window timings were invalid because linbox01 was loaded during runs. On a host checked for the whole of each run, is the three-level V-cycle with capacity reset after host fallbacks (k: `MG` + `RESTORE` + `MG_LAG` + `CAPS_AFTER_HOST`) faster than block-Jacobi (d) per window?
- **Method changes** (research scripts only; no solver change).
  - **Whole-run guard:** `cuda/guard.py PID OUT` samples every second the CPU busy time not owned by the run's process tree (/proc/stat minus the tree's utime + stime + cutime + cstime) and any foreign GPU compute app.
    - A run is rejected if any sample shows a foreign GPU app or the mean foreign load exceeds 0.5 cores. A rejected run is kept as `*_rejN` and repeated, up to 4 attempts.
    - Two false positives were fixed before the passes: reaped children's time (cutime / cstime) was missing, and the last sample, taken as the tree exits, showed about 60 cores. Samples where the tree's jiffies fall or the root has exited are now skipped.
    - Calibration on an idle host: 0.06–0.09 cores.
  - **Start gate:** 120 s with no GPU apps and a 1-minute load below 2.0; the guard decides.
  - **Compile time inside the solve:** `drop_gpu.py` records JAX's monitoring events during `prob.solve` (`solve_compile_events`).
    - **Compile** = jaxpr trace + jaxpr-to-MLIR + backend compile. `/jax/compilation_cache/compile_time_saved_sec` is time saved, not spent, and is excluded.
    - **Why:** a clean d run on gyroid 1/32 took 23.61 s against 17.6 s before (`c234_d_gy32_1_nocompile`, guard 0.076 cores, 0 GPU samples). Its steps 14, 16 and 18 took about 1.8 s against about 0.4 s: each new capacity combination of the device solver retraces, unless the persistent cache already has it.
    - **So per-window totals in iterations 226–233 include a random compile cost.** The counts are unaffected.
- **Runs** (`cuda/run_it234.sh`, linbox01, tri_build25; warm-ups per setting and case, then two passes in order d then k).
  - The host was shared with another session's GPU jobs (`~/diff-mat-char`), so runs waited up to 3.4 h for the gate.
  - Linbox01's weekly reboot (Sunday 04:57) killed one launch; it was restarted. Rejected attempts are kept in `cuda/results/c234_*_rej*`.
  - **All 12 measured runs passed the guard:** 0 foreign GPU samples, mean foreign load 0.064–0.085 cores (`c234_{d,k}_*_{1,2}.guard.json`).

  | case | setting | pass | total (s) | compile (s) | total − compile (s) | Newton | CG | accuracy COM / probes rms | min audit gap | penetrating | flag-4 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | gyroid 1/32 | d | 1 / 2 | 17.98 / 16.81 | 2.17 / 2.04 | 15.81 / 14.76 | 362 / 350 | 152,746 / 138,001 | 3.266e-3 / 3.241e-3 | 4.77e-7 / 5.13e-7 | 0 / 0 | 0 / 0 |
  | gyroid 1/32 | k | 1 / 2 | 20.90 / 27.44 | 6.61 / 6.36 | 14.29 / 21.08 | 242 / 305 | 28,721 / 36,362 | 3.266e-3, 3.268e-3 / 3.241e-3 | 4.55e-7 / **−1.59e-7** | 0 / **2** | 1 / 1 |
  | bowl 1/32 | d | 1 / 2 | 9.89 / 10.76 | 1.83 / 1.91 | 8.06 / 8.85 | 322 / 331 | 45,701 / 48,512 | — | 6.51e-7 / 6.51e-7 | 0 / 0 | 0 / 0 |
  | bowl 1/32 | k | 1 / 2 | 13.41 / 12.30 | 4.15 / 4.04 | 9.26 / 8.26 | 305 / 279 | 2,417 / 1,907 | — | 2.55e-6 / 2.55e-6 | 0 / 0 | 0 / 0 |
  | gyroid 1/16 | d | 1 / 2 | 4.81 / 4.50 | 1.42 / 1.45 | 3.39 / 3.05 | 324 / 312 | 36,526 / 32,898 | 9.030e-3 / 1.001e-2 | 1.34e-6 / 6.30e-7 | 0 / 0 | 0 / 0 |
  | gyroid 1/16 | k | 1 / 2 | 9.79 / 9.51 | 4.29 / 3.71 | 5.50 / 5.79 | 309 / 333 | 17,434 / 19,471 | 9.030e-3, 9.028e-3 / 1.001e-2 | 5.28e-7 / 3.45e-7 | 0 / 0 | 0 / 0 |

- **Result.**
  - **Per window, k is not faster than d.** Net of compile, k / d is:
    - gyroid 1/32: 0.90 (pass 1) and 1.43 (pass 2);
    - bowl: 1.15 and 0.93;
    - gyroid 1/16: 1.62 and 1.90.

    With compile included, k is slower in every run. k compiles 3.7–6.6 s per window against 1.4–2.2 s for d, because the V-cycle setup and apply add traced programs per capacity combination.
  - **The CG reduction holds:** 3.8–5.3× (gyroid 1/32), 19–25× (bowl) and 1.7–2.1× (gyroid 1/16). Iteration 232's cost model explains why it does not pay: a JAX V-cycle iteration costs at least 160–180 µs against 31.4 µs for fused block-Jacobi.
  - **k's gyroid 1/32 pass 2 was slow and penetrated.**
    - **Timing:** steps 5–6 took 11.45 s and steps 7–20 took 15.09 s, against 9.65 and 10.35 s in pass 1.
    - **Where it penetrated:** the audit counted 2 penetrating samples, summed over the window's steps. The minimum was −1.59e-7 at step 8 and −5.85e-8 at step 9; the gaps were positive again from step 10.
    - **Why this is not iteration 227's mechanism:** the collider is the plane z = 0. A gap to a plane is affine in u, so a held pair cannot drift at second order.
    - **Status:** k fails the zero-penetration rule in 1 of the 4 measured gyroid 1/32 runs of iterations 233–234. The cause is open; iteration 235 diagnoses it.
  - **Accuracy:** d and k agree with `win21_gy64` within its uncertainty in every run.
- **Checks.**
  - The table was recomputed from `cuda/results/c234_{d,k}_*_{1,2}.jsonl` and `.log` against `win21_gy64.jsonl` with `cuda/results/an234.py` (an233 plus the compile columns).
  - Guard values are from the `.guard.json` files. Step times and gaps of `c234_k_gy32_2` are from its log, and the rejections and waits from `run_it234.out`.
- **Next step.** Iteration 235 asks whether k's penetration on gyroid 1/32 comes from infeasible constraint points (samples and guards) or from a certification gap between them. It runs `diag227.py` on k until a run penetrates.
  - **Item (b) stays where iteration 233 left it:** in JAX the V-cycle cannot win per window, and a fused CUDA V-cycle inside `tri_pcgp` is the only route left. That route also needs k's penetration resolved first.

## Iteration 235 — k's penetration on gyroid 1/32 is a solver feasibility failure: held pairs leak through dependent rows; a step cap on leaking held pairs restores zero penetration (P2 (b), items b and c) (2026-12-20)

- **Question.** Iteration 234's `c234_k_gy32_2` penetrated the plane z = 0 (audit −1.59e-7 at step 8). Is that a feasibility failure of the solver's constraint points (samples and guards), or a certification gap between them (feasibility.md §6)?
- **Method.** All runs: gyroid 1/32 (21 steps) unless noted, linbox01, tri_build25. These are diagnostic runs, not timings; each waited for no foreign GPU apps.
  - `cuda/diag227.py` reports per step the minimum gap over the constraint points next to the dense audit. The settings are k and d as in iteration 234.
  - **New opt-in trace** `DIFF_VBD_IMPLICIT_TRACE_HELD` (`gpu_device.py`). For each Newton iteration that leaves a pair below the separation and losing gap, it prints the excluded (held) and the free pairs: count below sep, minimum gap, worst gap change, and pairs newly below sep. It also prints the set size, the touched dofs, and the count and range of the nonzero targets.
- **Runs and results** (scripts `cuda/results/run_it235{,d,h,t,r,s,g}.sh`; outputs `c235*_*.{jsonl,log}`; trace summaries from `cuda/results/held235.py`).

  | run | setting | n | min constraint gap (per run) | held pairs newly below sep | worst held loss per iteration | free pairs below sep | penetrating |
  |---|---|---|---|---|---|---|---|
  | `c235` | k | 4 | 1.53e-7, 4.61e-7, 4.33e-7, 5.08e-7 | — | — | — | 0 |
  | `c235` | d | 2 | 3.22e-7, 3.71e-7 | — | — | — | 0 |
  | `c235h` (trace) | k / d | 2 / 1 | — | 9, 6 / 6 | 1.50e-6, 1.37e-6 / 1.19e-6 | 0 | 0 |
  | `c235t` (PCHOL_TOL 1e-15) | k / d | 2 / 1 | — | 7, 11 / 6 | 1.46e-6, **6.71e-6** / 1.41e-6 | 0 | 0 |
  | `c235r` (REORTH) | k / d | 2 / 1 | 2.96e-7, **−1.88e-7** / — | 5, 8 / 11 | 1.09e-6, 1.12e-6 / 1.50e-6 | 0 | 0, **2** / 0 |
  | `c235s` (extended trace) | d / k | 1 / 1 | — | 4 / 0 | 1.31e-6 / — | 0 | 0 |

  - **The separation is 4.69e-7.** Constraint points fall below it in 3 of 4 k runs and in both d runs. In d the minimum then stays frozen (3.23e-7 at steps 9–14), as a held pair's gap would.
  - **Only held pairs go below the separation.** Free pairs never do (0 in every traced run). Against a plane a held pair's gap is affine in u, so with aᵀd = 0 it could not change at all. Yet held pairs lose up to 1.5e-6 per iteration, in d as in k.
  - **Penetration inside a step.** In `c235t_k_gy32_2` a held pair reached −3.51e-6 after one Newton iteration (a loss of 6.71e-6; step0 1.07e-3; the step is not identified, because the trace lines are not ordered with the step rows). Later iterations of the same step recovered it, so the step-end audit stayed clean. The per-step audit cannot see violations within a step, and a single iteration can lose more than the whole separation. `c235s_k_gy32_1` had no qualifying iteration (no trace lines).
  - **`c235r_k_gy32_2` penetrated.** The constraint minimum equals the audit minimum: −1.264e-7 at step 8 and −1.876e-7 at step 9 (u dumped in `c235r_k_gy32_2_step8.npz`). **So the penetration is a solver feasibility failure, not a certification gap.** Feasibility.md §6 holds.
- **Causes ruled out.**
  - **Inexact projection in the PCG:** both PCGs project every iterate.
  - **The pivoted factor's rank tolerance:** 1e-15 instead of 1e-12, same losses.
  - **Orthogonality of Q:** `tri_pchol` builds Q by one Cholesky-QR pass, and `PCHOL_LIB` is off by default. The opt-in `DIFF_VBD_IMPLICIT_REORTH` adds a second pass and rebuilds W from Q and the Gram; the losses stayed and one run penetrated.
- **Mechanism** (from the extended trace; `c235s_d_gy32_1`, and the d run of `c235r`, which picked up the extended trace).
  - **The rows are dependent.** At each leak the working set held 403–1,139 pairs on only 140–268 touched dofs. Against a plane only the z dofs count, so the rank is at most about a third of that.
  - **The targets conflict with the held rows.** 10–931 pairs carried nonzero targets, all negative (−3.2e-3 to −2.1e-6): far pairs approaching to the separation.
  - **So the solve can only satisfy them in the least-squares sense.** The particular solution W Wᵀ Aᵀ rhs meets the dependent targets only in that sense, and its residual gives held rows aᵀd < 0. The held pairs are excluded from `max_step` (iteration 227), so nothing limits the loss. This happens with any preconditioner. The V-cycle's directions spread the losses wider, and in 2 of 15 unguarded multigrid runs (iterations 233–235) they went below zero.
- **Change** (opt-in, `DIFF_VBD_IMPLICIT_HELD_GUARD`, `gpu_device.py`). After `max_step`, the step is also capped at gap / (2 |aᵀd|) over the held pairs with aᵀd < 0, with aᵀd computed from the constraint points' sample values and normals.
  - **Planes:** each such pair keeps at least half its gap, so by induction every constraint point stays at gap > 0. The argument and its limits are in feasibility.md §7.
  - **No hard lock:** the cap scales with the pair's gap, so it never locks the step at the separation.
- **Guarded runs** (`run_it235g.sh`, with TRACE_HELD):

  | case | setting | Newton | CG | stalled | flag-4 | min constraint gap | min audit gap | penetrating | accuracy COM / probes rms |
  |---|---|---|---|---|---|---|---|---|---|
  | gyroid 1/32 | k ×4 | 264 / 282 / 265 / 268 | 32,013 / 34,007 / 37,330 / 34,135 | 0 | 1 / 1 / 2 / 1 | 3.11e-7 / 4.67e-7 / 3.00e-7 / 2.24e-7 | 3.11e-7 / 5.23e-7 / 3.46e-7 / 2.24e-7 | 0 | 3.266e-3–3.267e-3 / 3.241e-3–3.242e-3 |
  | gyroid 1/32 | d | 371 | 160,179 | 0 | 0 | 9.44e-8 | 9.44e-8 | 0 | 3.266e-3 / 3.241e-3 |
  | bowl 1/32 | k | 275 | 1,780 | 2 | 0 | 6.43e-7 | 2.55e-6 | 0 | — |
  | bowl 1/32 | d | 316 | 43,948 | 1 | 0 | 4.52e-7 | 6.51e-7 | 0 | — |
  | gyroid 1/16 | k | 321 | 17,999 | 0 | 0 | 2.17e-7 | 5.27e-7 | 0 | 9.030e-3 / 1.001e-2 |

  - Zero penetration in 8 of 8 runs, and every constraint minimum is positive.
  - Newton, CG, stall and flag-4 counts are within the spread of iterations 233–234, and accuracy is unchanged.
  - Held pairs still lose gap within an iteration, up to 1.55e-6 in d. The cap bounds each loss at half the pair's gap.
- **Checks.**
  - Tables recomputed from `c235*_*.jsonl` and the DIAG and `held it` lines of the logs, with `held235.py` and an inline script against `win21_gy64.jsonl`.
  - The run count 2 of 15 covers the unguarded k gyroid 1/32 runs: 2 in iteration 233, 2 in iteration 234, and 4 + 2 + 2 + 2 + 1 in iteration 235.
  - **Delay:** the REORTH runs started 25 minutes late. Their queueing loop's `pgrep -f` matched its own command line; the waiter was killed and the runs launched directly.
- **Next step.**
  - **Feasibility (item c):** check the host fallback path for the same exclusion. Consider consistent targets instead of the cap (the far targets as inequalities, or the held rows weighted), so that aᵀd = 0 holds exactly.
  - **Item (b):** HELD_GUARD makes k feasible, so the fused CUDA V-cycle inside `tri_pcgp` is no longer blocked by the penetration. Any per-window timing of k from now on runs with HELD_GUARD.

## Iteration 236 — the fused CUDA V-cycle PCG (`tri_pcgp_mg`): one cooperative kernel, exact against the JAX cycle and equal in the solver; no timings (linbox01 shared with another user) (P2 (b), item b) (2026-12-21)

- **Halted first: the HELD_GUARD timing (planned as iteration 236).** `run_it236.sh` (d / g / h, iteration 234's whole-run guards) finished 2 of 9 warm-ups and 0 of 18 timed runs. At 01:39 host time, two GPU processes of another user (`bukhars`, about 8 GB each) appeared next to the other session's job. The loop stopped as its rules require, and I killed the queued runner (my own, waiting, nothing on the GPU). On the user's instruction (2026-12-21) work moved to the fused V-cycle, whose development and correctness checks do not need an idle GPU. The guard's cost is still unmeasured.
- **Question.** Iterations 230–234 left the JAX V-cycle at about 150 µs per application, with 30-odd XLA kernels per PCG iteration, and slower per window than block-Jacobi. Can the projected PCG and its whole three-level V-cycle run as one cooperative kernel, newton_mk-style, with the same iterates as the JAX `pcg_mg`? This is the first piece of a megakernel solver for the implicit path.
- **Change** (all opt-in; the default path is unchanged).
  - **`cuda/tri.cu`:**
    - `pcgp_kernel` became the template `pcgp_kernel_t<MG>`. `pcgp_kernel` is the `<false>` instance, the same code as before. `pcgp_mg_kernel` is `<true>`, whose preconditioner is P V P.
    - **New `vcycle()` device function:** the operations of `multigrid.make_device_vcycle`'s apply (3 levels, explicit 4h inverse), up to summation order.
      - Transfers are padded rows (ELL from `multigrid._ell`), so every level is a gather, with no atomics.
      - The 4h inverse is applied as a dense product, a warp per row.
      - The unfused cycle takes 11 grid syncs. `DIFF_VBD_PCGP_MG_FUSE=3` takes 7: the pre-smoothings and the coarse corrections are formed inline for every neighbour in the row products that need them.
    - **New FFI target `tri_pcgp_mg`:**
      - It takes the projected PCG's inputs plus the 2h operator (values, pattern, block-Jacobi), the four transfers and A₄⁻¹.
      - It uses the PCG as `tri_pcgp` has it by default (noap; `DIFF_VBD_PCGP_FULLAP=1` projects H p).
      - `DIFF_VBD_PCGP_MG_PROF=1` turns on an in-kernel phase timer: thread 0 of block 0 reads `%globaltimer` after each grid sync.
  - **`multigrid.py`:** for 3 levels with the explicit inverse, `apply.fused_args(data)` gives the kernel's coarse inputs, with `apply.omega` and `apply.sizes`.
  - **`gpu_device.py`:** `DIFF_VBD_IMPLICIT_MG_FUSED=1` (with MG) replaces `pcg_mg` by `pcg_mg_fused`, in both the projected and the unconstrained branch.
  - **`gpu.py`:** registers `tri_pcgp_mg`.
  - **Builds:** `tri_build26` (first version) and `tri_build27` (switchable fusions, phase timer), with sources in `~/nedo-runs/suite/implicit/src6` so that `src5`'s hash for `tri_build25` stays valid.
- **Kernel check** (`cuda/bench236.py`, linbox01, gyroid at the start of step 5, and at res 32 also steps 6–7). Each state is solved with b random, against `pcg_mg` copied verbatim:
  - with maxiter 1, which checks the V-cycle itself: x₁ = α P V P b;
  - to rtol 1e-6, unprojected;
  - to rtol 1e-6, projected on a random working set: T = 256 random dofs, R = 128 orthonormal columns.

  | run | res | state | one iteration rel. diff (free / projected) | iterations unprojected, fused / JAX | iterations projected, fused / JAX | solution rel. diff projected |
  |---|---|---|---|---|---|---|
  | `b236_16` (first build, 7 syncs) | 16 | step 5 | 4.1e-16 / 1.6e-16 | 19 / 19 | 313 / 287 | 1.7e-9 |
  | `b236_16_fullap` | 16 | step 5 | 1.1e-15 / 2.8e-16 | 19 / 19 | 287 / 284 | 1.3e-9 |
  | `b236_32` (7 syncs) | 32 | step 5 / 6 / 7 | ≤ 9.3e-16 / ≤ 1.2e-15 | 34 / 34, 35 / 35, 36 / 36 | 1,161 / 1,058, 852 / 761, 1,032 / 932 | ≤ 8.1e-10 |
  | `b236_32_f0` (11 syncs) | 32 | step 5 | 5.5e-16 / 3.5e-16 | 34 / 34 | 1,157 / 1,056 | 5.3e-10 |
  | `b236_32_f3` (7 syncs) | 32 | step 5 | 3.9e-16 / 6.6e-16 | 34 / 34 | 1,169 / 1,061 | 2.5e-9 |

  (The very first build had 9 syncs and gave 310 / 284 projected at res 16. The `b236_16` row is its rerun on the 7-sync build.)
  - **The kernel's V-cycle equals the JAX one to rounding**, in both sync variants. Unprojected solves take identical counts.
  - **The random working set is a hard case:** half its rows are independent random directions on 256 dofs. There the default noap PCG takes 9–12 % more iterations than JAX; with `FULLAP` the gap closes to 1 %. In noap the residual is kept unprojected and only P r enters, so rounding drifts differently. Every fused solution meets the tolerance (true projected residual ≤ 9.9e-7) and stays in the null space (≤ 6.2e-17).
- **Solver windows** (`cuda/run_it236f.sh`, linbox01 shared, `tri_build27`, CUDA graphs off). Setting f is k + HELD_GUARD + `MG_FUSED` (noap, 11-sync cycle); fa is f + `FULLAP`. Counts, audits and accuracy against `win21_gy64` only:

  | case | setting | Newton | CG | stalled | flag-4 | min audit gap | penetrating | accuracy COM / probes rms |
  |---|---|---|---|---|---|---|---|---|
  | gyroid 1/32 | f | 280 | 34,638 | 0 | 1 | 3.16e-7 | 0 | 3.265e-3 / 3.241e-3 |
  | gyroid 1/32 | fa | FAILED (device out of memory, step 6) | — | — | — | — | — | — |
  | bowl 1/32 | f | 288 | 1,950 | 4 | 0 | 2.55e-6 | 0 | — |
  | bowl 1/32 | fa | 308 | 2,525 | 4 | 0 | 2.55e-6 | 0 | — |
  | gyroid 1/16 | f | 322 | 18,019 | 0 | 0 | 4.88e-7 | 0 | 9.029e-3 / 1.001e-2 |
  | gyroid 1/16 | fa | 311 | 18,399 | 0 | 0 | 1.36e-6 | 0 | 9.029e-3 / 1.001e-2 |

  - **f reproduces the JAX V-cycle with the guard (iteration 235).** Gyroid 1/32: 280 Newton / 34,638 CG against 264–282 / 32,013–37,330. Bowl: 288 / 1,950 against 275 / 1,780. Gyroid 1/16: 322 / 18,019 against 321 / 17,999.
  - **Every completed run has zero penetration and the reference accuracy.**
  - **fa brings nothing on the real working sets** (bowl 2,525 CG against f's 1,950), so noap stays the kernel's default.
  - **Device memory failures** (other users held about 18 GB of the 24.5 GB card):
    - The first launch's f gyroid 1/32 failed at step 2 instantiating a CUDA graph (`rej236f/`). Graphs were then turned off.
    - fa gyroid 1/32 failed at step 6 loading a module.
    - Neither is a kernel fault: f gyroid 1/32 completed on the relaunch.
- **Timing: none valid.** In-process numbers from the benchmark (`b236_32_f0` / `f3`, µs per PCG iteration at res 32, with 1 / 2 foreign GPU apps):

  | run | fused MG | JAX MG | block-Jacobi `tri_pcgp` |
  |---|---|---|---|
  | `b236_32_f0` | 490.1 | 2,047.9 | 86.2 |
  | `b236_32_f3` | 314.8 | 257.3 | 43.1 |

  Block-Jacobi itself is 31.4 µs on an idle GPU (iteration 229). The phase timer shows the noise: the two projections took 49.7 + 27.5 µs in one run and 3.7 + 4.1 µs in the other, for identical work. The device is time-sliced between contexts, and a cooperative kernel that waits at grid syncs absorbs every slice taken by another context. One phase is consistent across both runs: the dense 4h product, at 54.6 and 52.7 µs. That is the 47 MB of A₄⁻¹ read from DRAM once per cycle.
- **Checks.** Both tables were recomputed from `cuda/results/b236_*.jsonl` and `c236f_*.jsonl` / `.log` against `win21_gy64.jsonl`. The flag-4 count is the `flag 4` lines of the logs. The failures are from `run_it236f.out` and the tracebacks in `c236f_fa_gy32.log` and `rej236f/`. The iteration 235 comparison is from its table.
- **Next step.**
  - **Timing:** per-iteration and per-window timings of f against d and the JAX k, on an idle GPU only (iteration 234's guards). Rerun fa gyroid 1/32 at the same time.
  - **Without an idle GPU** (megakernel direction), cut the cycle's memory traffic and syncs:
    1. Store A₄⁻¹ in float32: 24 MB, which fits the 72 MB L2. A preconditioner tolerates the rounding, and the kernel reads it into a double accumulator.
    2. Skip the projection before the V-cycle when r is already projected, as noap gives P r: 2 syncs fewer.
    3. Move the per-step coarse setup (2h assembly, contact restriction, 4h Galerkin product and its inverse, 59 ms at res 32) onto device kernels.
    4. Then fuse the direction round (factor, PCG, multipliers) into one kernel, as newton_mk does for the tet side.

## Iteration 237 — the fused V-cycle, steps 1–3: float32 4h inverse, 4-lane row products, the contact restriction as a kernel; setup 84 → 6 ms and the iteration's phase sum 289 → 119 µs at res 32 (shared GPU); timing script armed for an idle GPU (P2 (b), item b) (2026-12-21)

- **Question.** Iteration 236's kernel was exact but slow, about 7× a block-Jacobi iteration on the shared GPU. Following the user's plan for 2026-12-21 (build steps 1–4, time them when linbox01 frees up), which parts of the iteration and the setup can be cut without changing what the preconditioner does? The in-kernel phase timer (iteration 236) is the measure. Its absolute values are inflated by the other contexts on the GPU, but the V-cycle's phase values repeat to within about 1 µs between runs without a time-slice spike.
- **Changes** (all opt-in; the default path is unchanged).
  - **Step 1, `DIFF_VBD_IMPLICIT_MG_INV32` (`multigrid.py`):**
    - The 4h inverse is formed in float32: Cholesky and a solve against the identity. It falls back to float64 if the float32 factor is not finite, and the result is symmetrised.
    - It is stored with rows padded to a multiple of 32 floats.
    - The fused kernel reads it into double sums with float4 loads and four accumulators.
    - The JAX cycle's product is float32.
  - **Step 2, attempted: `DIFF_VBD_PCGP_MG_SYNC5`.** The V-cycle in `pcgp5`'s skeleton, whose projections are fused per node: 3 syncs fewer per iteration. Its Qᵀv phases were serial over T with one thread per column, so they were made warp-per-column (for `pcgp5`'s block-Jacobi use as well).
  - **Removed: iteration 236's inline fusions** (`DIFF_VBD_PCGP_MG_FUSE`), after the result below. The V-cycle is now `vcycle_t<G>`.
  - **`DIFF_VBD_PCGP_GRP=4` (`tri.cu`, both PCG handlers):**
    - Every block-sparse row product runs on 4 lanes per row: the fine and 2h products in the V-cycle, and the PCG's own product in both skeletons, so also in block-Jacobi `tri_pcgp`.
    - `for_rows<G>` keeps warp-uniform trip counts, and `row_product_g<G>` reduces by shuffles.
  - **Step 3, `DIFF_VBD_IMPLICIT_MG_CCONTACT` (`multigrid.py`, new FFI `tri_ccontact`):**
    - The 2h operator's contact part is now one thread per sample. Each sample computes the PSD Hessian with the same device code as `contact_kernel` (refactored into `contact_sample` / `contact_psd`, same arithmetic) and scatters cb_a cb_b Hp into the coarse blocks with atomics, only if within a collider band.
    - Before, a `vmap(jax.hessian)` over every sample filled a dense (S, kc, kc, 3, 3) array.
  - **`DIFF_VBD_PCGP_MG_L2PIN`:** the launch by `cudaLaunchKernelEx` with the cooperative attribute and an access-policy window persisting A₄⁻¹ in L2. The RTX 4090 reports 51.9 MB persisting and a 134 MB window (queried on linbox01).
  - **`multigrid.py` also:**
    - the setup is split into `stage_2h`, `stage_4h` and `stage_inv` (exposed as `setup.stages`, same operations);
    - the kernel gets the 4h size as an attribute (`n4`), for the padded rows.
  - **Builds:** tri_build28–31, with sources in `src7`–`src10` so that each build's source hash stays valid.
- **Benchmarks** (`cuda/bench237.py` from bench236, plus setup stages and a same-process comparison of the 2h contact restriction both ways; `cuda/run_b237*.sh`; linbox01 with 1–3 foreign GPU apps; gyroid, start of step 5, random working set T = 256, R = 128).
  - Times are µs per PCG iteration. "V-cycle" and "PCG" are the in-kernel phase sums (V-cycle slots 0–10, PCG slots 20+).
  - The SYNC5 runs have no PCG slots, so their PCG work falls into V-cycle slot 0: their split is not comparable.
  - Round 1 is tri_build28, r2 tri_build29, r3 tri_build30, r4 tri_build31.

  | run | projected iterations, fused / JAX | unprojected | one iteration rel. diff | setup (ms) | setup stages 2h / 4h Galerkin / inverse (ms) | dense 4h phase | V-cycle | PCG | sum | foreign apps |
  |---|---|---|---|---|---|---|---|---|---|---|
  | `32_base` (float64, 1 lane) | 1,166 / 1,047 | 34 / 34 | 2.2e-16 | 83.7 | — | 53.8 | 242.5 | 46.3 | 288.8 | 3 |
  | `32_i32` | 1,164 / 1,685 | 34 / 34 | 8.8e-9 | 11.8 | — | 26.9 | 131.1 | 39.2 | 170.3 | 2 |
  | `32_s5i32` | 1,185 / 1,675 | 34 / 34 | 8.8e-9 | 11.4 | — | 26.8 | 210.1 | (in slot 0) | 210.1 | 1 |
  | `32_s5i32f3` (inline fusions) | 1,188 / 1,665 | 34 / 34 | 8.8e-9 | 11.7 | — | 27.1 | 318.3 | (in slot 0) | 318.3 | 3 |
  | `r2_32_i32g4` | 1,166 / 1,677 | 34 / 34 | 8.8e-9 | 11.6 | 7.9 / 0.48 / 3.7 | 26.4 | 92.5 | 32.8 | 125.3 | 3 |
  | `r2_32_s5i32g4` | 1,165 / 1,676 | 34 / 34 | 8.8e-9 | 14.0 | 9.8 / 1.04 / 4.4 | 31.1 | 150.5 | (in slot 0) | 150.5 | 3 |
  | `r3_32_i32g4` (+ ccontact) | 1,160 / 1,691 | 34 / 34 | 8.8e-9 | 6.4 | 3.1 / 0.46 / 3.7 | 26.4 | 93.1 | 32.5 | 125.7 | 3 |
  | `r3_32_i32g4pin` (+ L2 pin) | 1,164 / 1,682 | 34 / 34 | 8.8e-9 | 9.7 | 2.5 / 0.73 / 4.8 | 27.0 | 152.0 | 53.8 | 205.8 | 3 |
  | `r4_32_g4` (float64, float4 n/a) | 1,170 / 1,055 | 34 / 34 | 1.5e-15 | 53.6 | 2.2 / 0.47 / 51.4 | 84.0 | 163.2 | 30.6 | 193.8 | 1 |
  | `r4_32_i32g4` (float4 rows) | 1,163 / 1,680 | 34 / 34 | 8.8e-9 | 6.0 | 2.2 / 0.48 / 3.6 | 27.0 | 89.2 | 29.4 | 118.6 | 1 |
  | `r4_16_i32g4` (res 16) | 309 / 448 | 19 / 19 | 7.0e-8 | 1.4 | 0.8 / 0.17 / 0.7 | 3.5 | 54.0 | 21.2 | 75.2 | 1 |

  - **`tri_ccontact` against the JAX restriction** (`op2h_ccontact`, the same state, one process): equal to ≤ 1.5e-15. The stage takes 2.2–7.2 ms against 7.7–18.6 ms, in all r3/r4 rows.
  - **Correctness.** Every fused solve meets the tolerance, with true projected residual ≤ 1.0e-6.
    - Unprojected counts match JAX in every run at step 5. At step 6, JAX takes one more (35 / 36), from the float32 product.
    - With INV32 the JAX cycle accumulates the product in float32. Its projected count rises from about 1,050 to about 1,680, while the fused kernel's stays at 1,160–1,170. The kernel accumulates in double.
  - **Per-phase effects** (same-build pairs, phases free of spikes):
    - **4 lanes per row:** fine products 23.6 / 24.1 → 14.5 / 15.7 µs, 2h products 18.3 / 18.9 → 6.6 / 7.6, the PCG's product 24.4 → 15.7 (`32_i32` → `r2_32_i32g4`). At res 16 the gains are about 3×.
    - **float32 inverse:** the dense phase 53.8 → 26.9 µs, and the setup's inverse 51.4 → 3.6 ms.
    - **float4 rows and the L2 pin:** no change, 26.4–27.0 µs. 24 MB in 27 µs is about the card's DRAM bandwidth, so the matrix comes from DRAM every cycle. With other contexts time-sliced on the card the L2 is not ours, so the pin is re-tested on an idle GPU (`run_it237t.sh` keeps the flag available; it is off in F).
    - **SYNC5: FAILED.** Its non-V work is 37.6 µs (slot 0 of `r2_32_s5i32g4`) against 32.8 µs in the standard skeleton. It stays off.
    - **Inline fusions (iteration 236): FAILED and removed.** The fine residual phase is 120 µs fused against 25 µs plain (slots 0 + 1 of `32_i32`).
  - **Where an iteration's 119 µs goes** (`r4_32_i32g4`, step 5):
    - row products: 14.6 + 6.2 + 6.9 + 15.8 + 15.0 µs, about 59 µs or half;
    - the dense 4h product: 27 µs;
    - transfers: about 14 µs;
    - projections, reductions and syncs: the rest.
- **Solver windows of F** (`cuda/run_it237f.sh`, shared GPU, CUDA graphs off; correctness only). F is k + HELD_GUARD + MG_FUSED + INV32 + GRP 4 + CCONTACT:

  | case | Newton | CG | stalled | flag-4 | min audit gap | penetrating | accuracy COM / probes rms |
  |---|---|---|---|---|---|---|---|
  | gyroid 1/32 | 292 | 38,488 | 0 | 1 | 4.64e-7 | 0 | 3.267e-3 / 3.241e-3 |
  | bowl 1/32 | 307 | 2,523 | 3 | 0 | 2.55e-6 | 0 | — |
  | gyroid 1/16 | 330 | 17,561 | 1 | 0 | 7.09e-7 | 0 | 9.029e-3 / 1.001e-2 |

  - **Zero penetration and the reference accuracy.**
  - **Counts** are within the spread of the JAX k with guard and of iteration 236's f. Gyroid 1/32 is 38,488 CG against 32,013–37,330: just above, with one host fallback, as in those runs. Gyroid 1/16 is 17,561 against 17,999–18,019. The bowl's 2,523 is above k's 1,780 and f's 1,950, at fa's level (2,525).
- **Timing armed** (`cuda/run_it237t.sh`, launched 06:57 host time; it waits for 2 minutes with no GPU apps and load < 2, with whole-run guards as in iteration 234, up to 4 attempts, on src10 / tri_build31 with CUDA graphs on as in the earlier windows):
  - idle per-iteration benchmarks: F at res 32 (steps 5–7) and 16; F with 1 lane per row;
  - windows for d, g (d + HELD_GUARD: the halted guard-cost measurement), gq (g + 4-lane products), h (JAX k + guard) and F, on gyroid 1/32, bowl 1/32 and gyroid 1/16, with one warm-up and two passes.
- **Checks.** Both tables were recomputed from `cuda/results/b237_*.jsonl` and `c237f_*.jsonl` / `.log` against `win21_gy64.jsonl`. The L2 attributes are from a query program run on linbox01. The outcomes are from `run_b237*.out` and `run_it237f.out`.
- **Next step.**
  - The timings, when they come.
  - Meanwhile, step 4. A direction round on the device is about 30 XLA kernels plus `tri_pchol`'s per-panel kernels plus the PCG (iteration 217: about 4.6 ms of kernels per landing round, 45 % PCG). Count them per round with F, then fold the round's dense steps (Gram assembly, pivoted factor, particular solution, multipliers) into cooperative kernels around the PCG, as newton_mk does for the tet side.
  - The dense 4h product (27 µs) is the largest single phase left. Options: half the storage through symmetry, or a smaller coarse level once a stronger 4h smoother is found (iteration 233's four levels weakened the Newton windows).

## Iteration 238 — idle timing: the fused V-cycle F is the fastest setting on gyroid 1/32 net of compile (−11 % / −39 % against block-Jacobi), and the bowl −34 % / −2 %; HELD_GUARD costs 0–10 %; but the V-cycle's host fallback fails 1 run in 6 (P2 (b), item b) (2026-12-21)

- **Question.**
  - On an idle GPU, is the fused V-cycle (iteration 237's F) faster per window than block-Jacobi (d), at equal accuracy and zero penetration?
  - What do HELD_GUARD (g) and the 4-lane row products (gq) cost or save on the block-Jacobi path?
- **Method** (`cuda/run_it237t.sh`, linbox01, src10 / tri_build31, CUDA graphs on).
  - linbox01's GPU went idle; the script waited from 06:57 and started 08:59 host time.
  - Every run started after 2 minutes with no GPU apps and load < 2, and every timed run passed the whole-run guard: no foreign GPU sample, foreign CPU 0.06–0.24 cores.
  - **Idle per-iteration benchmarks** (`b237t_*`): bench237 as in iteration 237.
  - **Windows** (`c237_*`): one warm-up per setting and case, then two interleaved passes. Settings:
    - d: default;
    - g: d + HELD_GUARD;
    - gq: g + `DIFF_VBD_PCGP_GRP=4`;
    - h: JAX V-cycle k + HELD_GUARD;
    - F: h + MG_FUSED + INV32 + GRP 4 + CCONTACT.
  - Analysed with `an234.py c237 d,g,gq,h,F`: net = total − compile events inside the solve.
- **Per-iteration costs, idle** (µs per PCG iteration, gyroid, random working set T = 256, R = 128; block-Jacobi is `tri_pcgp` with the same settings):

  | run | res | state | fused | JAX V-cycle | block-Jacobi | setup (ms): 2h / 4h / inverse | projected iterations, fused / JAX |
  |---|---|---|---|---|---|---|---|
  | `F32` | 32 | step 5 / 6 / 7 | 121.6 / 121.4 / 121.7 | 163.4 / 160.7 / 158.1 | 44.9 / 45.3 / 45.3 | 2.2–2.3 / 0.44–0.46 / 3.6–3.7 | 1,169 / 1,680, 851 / 1,274, 1,039 / 1,550 |
  | `F32g1` (1 lane per row) | 32 | step 5 | 172.5 | 164.3 | 42.9 | 2.19 / 0.46 / 3.66 | 1,165 / 1,676 |
  | `F16` | 16 | step 5 / 6 / 7 | 74.9 / 74.6 / 74.5 | 149.1–149.4 | 24.3–24.7 | 0.75–0.79 / 0.17–0.19 / 0.67–0.69 | 312 / 451, 385 / 569, 405 / 553 |

  - **The phase profile matches iteration 237's shared-GPU numbers to within 0.1 µs per V-cycle phase** (fine products 14.6 / 15.7, 2h 6.2 / 6.8, dense 26.9 µs at res 32). So the in-kernel timer's V-cycle values were not inflated by contention there.
  - **At res 32, a fused iteration costs 2.7× a block-Jacobi one.** 4 lanes per row save 30 % of the fused iteration (172.5 → 121.6 µs). On `tri_pcgp` they do not help here: 44.9 against 42.9 µs, with this random set's projections.
- **Windows** (seconds; net of compile, then total; passes 1 / 2):

  | case | setting | net (s) | total (s) | compile (s) | Newton | CG | flag-4 | min audit gap | penetrating | accuracy COM / probes rms |
  |---|---|---|---|---|---|---|---|---|---|---|
  | gyroid 1/32 | d | 15.25 / 15.24 | 17.02 / 17.20 | 1.77 / 1.96 | 363 / 359 | 145,721 / 143,899 | 0 / 0 | 4.83e-7 / 5.83e-7 | 0 | 3.265e-3 / 3.241e-3, 3.242e-3 |
  | gyroid 1/32 | g | 16.56 / 16.80 | 18.72 / 18.91 | 2.15 / 2.11 | 384 / 384 | 156,557 / 156,677 | 0 / 0 | 5.10e-7 / 3.88e-7 | 0 | 3.266e-3, 3.265e-3 / 3.241e-3 |
  | gyroid 1/32 | gq | 15.65 / 16.36 | 17.79 / 18.42 | 2.13 / 2.07 | 360 / 376 | 144,456 / 149,431 | 0 / 0 | 5.97e-7 / 2.56e-7 | 0 | 3.266e-3 / 3.241e-3 |
  | gyroid 1/32 | h | FAILED / 21.28 | — / 30.67 | — / 9.38 | — / 299 | — / 37,752 | — / 1 | — / 3.70e-7 | 0 | — / 3.268e-3, 3.241e-3 |
  | gyroid 1/32 | F | **13.56 / 9.26** | 19.30 / 14.86 | 5.73 / 5.60 | 253 / 227 | 36,281 / 26,242 | 2 / 1 | 5.72e-7 / 1.85e-7 | 0 | 3.267e-3, 3.265e-3 / 3.242e-3 |
  | bowl 1/32 | d | 7.94 / 8.29 | 9.85 / 10.29 | 1.91 / 2.00 | 320 / 327 | 45,165 / 47,116 | 0 / 0 | 6.51e-7 | 0 | — |
  | bowl 1/32 | g | 7.40 / 7.63 | 9.37 / 9.54 | 1.97 / 1.90 | 312 / 315 | 42,699 / 43,525 | 0 / 0 | 6.51e-7 | 0 | — |
  | bowl 1/32 | gq | 6.25 / 6.58 | 8.27 / 8.55 | 2.02 / 1.97 | 313 / 318 | 43,008 / 44,463 | 0 / 0 | 6.51e-7 | 0 | — |
  | bowl 1/32 | h | 7.43 / 8.53 | 11.54 / 12.93 | 4.11 / 4.39 | 272 / 291 | 1,781 / 2,133 | 0 / 0 | 2.55e-6 | 0 | — |
  | bowl 1/32 | F | **5.22** / 8.15 | 7.82 / 10.92 | 2.59 / 2.77 | 288 / 386 | 2,009 / 3,166 | 0 / 0 | 2.55e-6 | 0 | — |
  | gyroid 1/16 | d | 3.70 / 3.37 | 5.24 / 4.88 | 1.54 / 1.51 | 325 / 320 | 39,751 / 35,867 | 0 / 0 | 1.50e-7 / 1.80e-6 | 0 | 9.029e-3, 9.030e-3 / 1.001e-2 |
  | gyroid 1/16 | g | 3.79 / 3.38 | 5.39 / 6.36 | 1.59 / 2.99 | 334 / 318 | 39,376 / 33,912 | 0 / 0 | 4.67e-7 / 1.04e-6 | 0 | 9.030e-3 / 1.001e-2 |
  | gyroid 1/16 | gq | 3.37 / **2.97** | 4.95 / 4.52 | 1.58 / 1.56 | 327 / 324 | 43,686 / 35,450 | 0 / 0 | 1.11e-6 / 1.34e-6 | 0 | 9.029e-3 / 1.001e-2 |
  | gyroid 1/16 | h | 5.80 / 4.53 | 9.32 / 8.28 | 3.52 / 3.75 | 321 / 287 | 18,003 / 14,745 | 0 / 0 | 8.15e-7 / 5.78e-7 | 0 | 9.029e-3, 9.030e-3 / 1.001e-2 |
  | gyroid 1/16 | F | 3.62 / FAILED | 8.03 / — | 4.41 / — | 288 / — | 18,267 / — | 0 / — | 1.66e-6 / — | 0 | 9.029e-3 / 1.001e-2 |

- **Result.**
  - **F, net of compile.**
    - Gyroid 1/32: F/d = 0.89 / 0.61. That is 4.0–5.5× less CG and 30–37 % fewer Newton iterations.
    - Bowl: F/d = 0.66 / 0.98. Pass 2 ran 386 Newton iterations against 288.
    - Gyroid 1/16: F/d = 0.98 in the one completed pass; gq is fastest there.
    - **This is the first V-cycle setting that beats block-Jacobi per window.** The JAX V-cycle h stays slower than d on both gyroids, as in iterations 230–234.
  - **Compile:** F compiles 2.6–5.7 s against d's 1.5–2.0. Totals including compile: F/d = 1.13 / 0.86 on gyroid 1/32 and 0.79 / 1.06 on the bowl. The cause is the multigrid index arrays captured as constants (iteration 230); passing them as arguments is the fix.
  - **HELD_GUARD (g/d, net):** gyroid 1/32 +9 % / +10 % (384 Newton against 361), bowl −7 % / −8 %, gyroid 1/16 +2 % / +0 %. Its cost is moderate and it makes zero penetration provable on planes (iteration 235). It stays opt-in until the decision on the default (below).
  - **4 lanes per row on block-Jacobi (gq/g, net):** gyroid 1/32 −5 % / −3 %, bowl −16 % / −14 %, gyroid 1/16 −11 % / −12 %. gq is the fastest block-Jacobi setting in every case.
  - **Accuracy and audits:** all completed runs have zero penetration and the reference accuracy.
- **Failures: the V-cycle's host fallback.**
  - `c237_h_gy32_1` (JAX V-cycle) and `c237_F_gy16_2` (fused) failed the same way. At step 5 the device working set overflowed twice (flag 3: caps raised to [16384, 16384, 128] and [32768, 32768, 2048] for h; [4096, 4096, 128] and [8192, 8192, 512] for F). The step returned flag 4, and its host solve (`GpuProblem`, the JAX reference) did not converge at step 6: ratios 8.4e-2 and 7.9e-1.
  - Iteration 233's f run failed the same way (ratio 0.127, zero line-search steps).
  - **Reading:**
    - The host path has none of the device path's feasibility fixes: no RESTORE, and the held-pair rules differ. It starts from states that the V-cycle's long directions leave near the separation, and its max_step can then be zero.
    - Block-Jacobi's shorter directions rarely reach flag 4: 0 of 18 d, g and gq runs here.
    - **Count:** 1 of 2 timed F gyroid 1/16 runs failed. Over all F-like windows today the count is 1 of 9: iteration 237's three correctness windows, and here 5 of 6 completed.
  - This blocks F as a default until the fallback is fixed. It is a robustness item of track (b).
- **Step 4 measurement** (`cuda/run_prof237.sh`, traces of solve call 7 = step 6 and calls 15–16, gyroid 1/32, F and d with HELD_GUARD + GRP 4; `cuda/results/tr237.py`, `tr237.out`; counts exact):

  | trace | kernels | GPU kernel time (ms) | factorisations | pivoted-factor panel kernels (`pchol_gpanel` + `pchol_update`) | their time (ms) |
  |---|---|---|---|---|---|
  | F, step 6 | 239,190 | 4,465 | 1,319 | 101,056 | 1,150 |
  | d, step 6 | 191,010 | 6,392 | 1,221 | 35,968 | 727 |
  | F, steps 14–15 | 20,371 | 535 | 93 | 5,888 | 62 |
  | d, steps 14–15 | 26,219 | 859 | 94 | 7,520 | 79 |

  - Per factorisation, F launches 38 panel pairs at step 6 against d's 15. F's step-6 factor capacity is larger, set from step 5, which overflowed to tcap 128 then 512 and resumed.
  - The pivoted factor is the largest launch count and the largest non-PCG kernel time of a landing round. It is the first target of the fused round: one cooperative factorisation kernel with in-kernel panel loops, scaled to the rank instead of the capacity.
- **Checks.** The tables were recomputed from `cuda/results/b237t_*.jsonl`, `c237_*_{1,2}.jsonl` / `.log` (an234.py) against `win21_gy64.jsonl`. The guard verdicts and failures are from `run_it237t.out` and the logs. The trace counts are from `tr237.out`, computed on linbox01 (the traces are 22–250 MB and stay there).
- **Next step.**
  1. **The V-cycle fallback (robustness):** reproduce a flag-4 host solve from a saved state, and give the host path the device's feasibility rules (RESTORE, HELD_GUARD), or resolve flag 4 on the device with block-Jacobi before going to the host.
  2. **Compile:** pass the multigrid index arrays as arguments, to remove F's extra 1–4 s.
  3. **Step 4:** a cooperative pivoted-factor kernel.
