# Feasibility: maths for a continuous DAT

Started in iteration 152 (P0 maths check). P4 extends this into the full rule and its proof. Statements marked **checked** were verified numerically by `p0/check_maths.py` (output in `p0/check_maths.json`, run on linbox01, CPU).

## 1. Basis properties that the certification rests on

Displacement field $\boldsymbol\chi(\mathbf X)=\mathbf X+\sum_i B_i(\mathbf X)\,\mathbf q_i$. Three properties are needed:

- (P1) Nonnegativity: $B_i\ge 0$.
- (P2) Partition of unity: $\sum_i B_i=1$ on the body.
- (P3) Linear precision: $\sum_i B_i(\mathbf X)\,\mathbf X_i^\ast=\mathbf X$ for fixed points $\mathbf X_i^\ast$.

For trilinear hats, $\mathbf X_i^\ast$ is the grid node. For uniform B-splines of any degree, $\mathbf X_i^\ast$ is the Greville point, which is the node itself on a uniform grid.

**Consequence (convex hull).** With control positions $\mathbf x_i=\mathbf X_i^\ast+\mathbf q_i$:

$$\boldsymbol\chi(\mathbf X)=\sum_i B_i(\mathbf X)\,\mathbf x_i\in\operatorname{conv}\{\mathbf x_i: B_i(\mathbf X)>0\}.$$

This holds with no further assumption. The **checks** found errors of at most 1.8e-15 (trilinear) and 2.2e-15 (cubic B-spline) over 2000 random points.

**Consequence (norm bound, proposal §6).** $\|\Delta\mathbf u(\mathbf X)\|\le\sum_i B_i\|\Delta\mathbf q_i\|\le\max_{i\in\operatorname{supp}}\|\Delta\mathbf q_i\|$. Correct, and **checked** (bound never exceeded). It is weaker than the hull statement and is implied by it.

**What breaks the properties.** P1–P3 must hold for every point of the body, which means:
- every cell touched by the body keeps all of its basis functions;
- any cut-cell stabilisation must not alter the basis.

Extended B-splines and extrapolation-based aggregation replace ill-supported functions with extrapolations and give negative weights. In the 1D linear example the weight reaches **−1** (**checked**), which destroys the hull property. **P1 must therefore stabilise cut cells without changing the basis:**
- ghost penalty;
- a finite-cell α-method (weak stiffness $\alpha\ll1$ in the empty part of cut cells);
- or eigenvalue/diagonal stabilisation of the assembled blocks.

The α-method has a second benefit (see §4).

## 2. Plane separation along a linear update (the DAT argument, per cell)

During a line search the control points move linearly: $\mathbf x_i(t)=\mathbf x_i+t\,\Delta\mathbf q_i$, $t\in[0,1]$. For a fixed point $\mathbf X$, $\boldsymbol\chi(\mathbf X,t)=\sum_iB_i(\mathbf X)\,\mathbf x_i(t)$, a convex combination for every $t$.

**Claim.** Let $P=\{\mathbf y:\mathbf n\cdot\mathbf y=c\}$. If every control point of cell (or patch) $A$ satisfies $\mathbf n\cdot\mathbf x_i(t)\ge c+g_A$ at $t=0$ and at $t=1$, then every material point of $A$ satisfies $\mathbf n\cdot\boldsymbol\chi(\mathbf X,t)\ge c+g_A$ for all $t\in[0,1]$.

**Proof.** $\mathbf n\cdot\mathbf x_i(t)$ is affine in $t$, so its minimum over $[0,1]$ is attained at an endpoint. A convex combination of values $\ge c+g_A$ is $\ge c+g_A$. ∎

With $A$ on one side and $B$ on the other ($\le c-g_B$), the two material regions keep a distance of at least $g_A+g_B$ throughout the step. **Checked:** 40,000 random points and times on cells whose corners satisfied the endpoint condition gave 0 violations.

This is exactly DAT's structure, with the cell's control points ($8$ for trilinear, $27$/$64$ for quadratic/cubic B-splines) in place of a triangle's three vertices. The per-control-point truncation of DAT carries over unchanged: clamp $\Delta\mathbf q_i$ so that each control point stays on its side.

**Tightening.** Trilinear spaces are nested under 2:1 refinement: the refined control points are the coarse field evaluated at the fine nodes. **Checked:** reproduction error 6.7e-16. B-splines have knot insertion. A cell's hull can therefore be shrunk towards the material it contains by subdividing, which gives the hierarchy of proposal §6 at no approximation cost. The open question for P4 is how *loose* the hull of a mostly empty cut cell is, and how many levels it takes to make it useful.

## 3. Envelope-theorem gradient of the closest distance (proposal §5)

Write $d=\min\|\boldsymbol\chi_A(\mathbf X)-\boldsymbol\chi_B(\mathbf Y)\|$ subject to $\phi_A^0(\mathbf X)=\phi_B^0(\mathbf Y)=0$, and $\mathbf n=\mathbf r/\|\mathbf r\|$, $\mathbf r=\boldsymbol\chi_A(\mathbf X^\ast)-\boldsymbol\chi_B(\mathbf Y^\ast)$. Then

$$\partial d/\partial\mathbf q_i^A=B_i(\mathbf X^\ast)\,\mathbf n,\qquad \partial d/\partial\mathbf q_j^B=-B_j(\mathbf Y^\ast)\,\mathbf n.$$

This is correct under the following conditions:
- $d>0$;
- $|\nabla\phi^0|=1\neq0$ on the surface, so the constraint qualification holds;
- a **unique** minimiser (Danskin's theorem; second-order regularity is not needed for the first derivative).

**Checked** on two deformed unit spheres ($d=0.540$): the largest relative error against central differences is 5.8e-7 over 12 coefficients.

The Hessian ($b'(d)\nabla^2 d$ term) additionally needs a nondegenerate (isolated) minimiser, so that $\mathbf X^\ast,\mathbf Y^\ast$ can be differentiated implicitly.

For flat-on-flat contact, the minimiser is not unique and $d$ is only directionally differentiable. **Surface samples, each with its own distance, remain the first contact model** (directive P2/P3), as in proposal §10.3.

## 4. Open items for P4 (not resolved in P0)

- **Coverage.** The certified pairs must include every pair of cells whose material could come within $\hat d$. This needs a broad phase over cell hulls; the SDF itself bounds where material is inside a cell, which helps.
- **Self-contact and adjacent cells.** Adjacent cells share control points, so their hulls always overlap, and separation cannot certify them. They need local injectivity instead: $\det\nabla\boldsymbol\chi>0$ on the occupied part of each cell throughout the step. Sichetti et al. 2025 give a conservative continuous test for hexahedra of any order along linear trajectories, which should apply to trilinear cells. Local plus boundary injectivity then implies global injectivity: a classical result (a local homeomorphism injective on the boundary of a connected domain is a homeomorphism), to be cited properly.
- **Empty parts of cut cells.** The elastic energy only acts on material. Control points of mostly empty cells are therefore weakly constrained, and the empty part of a cell can fold. This hurts the hull bounds (§2) and any whole-cell Jacobian test. Remedies:
  - restrict the validity test to the occupied region, by subdividing to cells with material;
  - or the finite-cell α-method (§1), which keeps the empty region mildly elastic.

  The α-method is the candidate because it also stabilises cut cells without changing the basis.
- **Stencil density, a speed fact for P1/P6.** A trilinear coefficient couples with $3^3=27$ neighbours (Hessian rows of 27 $3\times3$ blocks). Quadratic and cubic B-splines couple with $5^3=125$ and $7^3=343$. Tetrahedral meshes average about 15 neighbours per vertex. Trilinear is the only basis whose density is comparable.

## 5. Disconnected material in one cell: certification is per piece, never per cell (gyroid amendment)

- With per-piece node duplication (virtual node algorithm), a grid cell can hold several **pieces**. Each piece is a connected component of material within the cell, and each has its own 8 node copies.
- The hull property and the plane-separation argument of §1–2 hold **per piece**:
  - the piece's material lies in the convex hull of *its own* 8 control points;
  - the per-cell continuous DAT must test piece against piece, never cell against cell.
- Two pieces of the same cell have separate control points and may be in contact with each other, e.g. the two sides of a gyroid wall pair closer than h. They therefore form a candidate pair like any two cells.
- A certificate built per cell would union the two hulls. It would then either declare a false contact, or miss that the two pieces approach each other inside the cell.
- **P4 certification works per piece, never per cell.**
- Requirements on the piece labelling (measured in iteration 155):
  1. The sample lattice used to label pieces must have spacing below half the thinnest wall. A coarser lattice can split one wall into two pieces (over-splitting). That opens a crack in the material, which is unsafe and changes the physics.
  2. Under-resolving the opposite case (two walls closer than the lattice spacing are labelled as one piece) only leaves the spurious coupling in place. That is safe for certification: one piece, one hull, which is conservative.
  3. Pieces are connected across faces of adjacent cells (a union of node copies). Coupling can also run through nodes shared by face-adjacent cells, not only within one cell: measured at h = 1/32 in the two-slab test, and removed by the split.
- Open for P4: the labelling is sampled, not exact. A certificate that holds for all geometry needs either a provable lattice resolution from φ's Lipschitz bound and the minimum wall thickness, or an exact piece test. Until then, the guarantee is conditional on (1).

## 6. Convex analytic colliders: a certificate from sub-box corners (found in P2, iteration 158)

**Claim.** Let the allowed region K be convex: a plane's half-space, or the inside of a container sphere. Then the
continuous step from u to u + α d (α ∈ [0, ᾱ]) keeps all material in K, provided:
(i) all corners of every sub-box B that may hold material are in K at α = 0 and at α = ᾱ;
(ii) B ranges over a uniform subdivision of side h/2^k of every kept cell (and piece).

**Proof.**
1. On an axis-aligned sub-box B of a cell, the trilinear map χ(X) = X + Σ_k B_k(X) u_k, restricted to B, is itself
   trilinear in B's local coordinates, with corner values χ(corners of B). Trilinear interpolation restricted to a
   sub-box is trilinear; §1's partition of unity and nonnegativity hold on B.
2. So χ(B ∩ material) ⊂ conv{χ(c) : c a corner of B}.
3. Along the update, every corner moves linearly in α, so χ_α(c) ∈ K for all α ∈ [0, ᾱ], by convexity of K and (i).
4. At any α, χ_α(B ∩ material) lies in the hull of points of K, hence in K.
5. The sub-boxes that may hold material are selected conservatively: φ at the centre is at most the half-diagonal
   (φ 1-Lipschitz), or the sub-box contains a material quadrature point.

∎

**Boundary-only variant (used in the runs).**
- Interior sub-boxes (φ(centre) < −half-diagonal) are dropped. The deformed body then lies in the hull of its deformed
  boundary only if χ_α is injective.
- Injectivity is the open item of §4; a positive local det F is not enough. The full variant (all sub-boxes) needs no
  such assumption and costs O(volume) guards.

**With per-piece duplication.**
- A sub-box's corners are attached to each piece that has material in it (§5), so the claim holds per piece.
- A possibly-material sub-box with no quadrature point takes the cell's nearest piece. With pieces closer than
  h/2^k, this attachment is a heuristic, not proven.

**Does not cover:**
- a ball obstacle (non-convex allowed region): needs the plane-separation argument of §2;
- deformable–deformable contact (P3/P4).

**Measured** (iteration 158): with per-sample feasibility alone, the dense audit of the bowl found penetrations up to
3.7e-3 (h = 0.075) and 1.7e-3 (h = 0.0375). The cause is the marching-tetrahedra chamfer, which leaves the samples a
fraction of δ inside the cube's corners. With guards it found zero.

## 7. The solver's side of the certificate: held pairs must not leave the step rule (found in P2, iteration 235)

§6 certifies the audit from the constraint points (samples and guards): if every constraint point has gap ≥ 0, every
material point of the boundary does. The certificate therefore needs the solver to keep every constraint point at
gap ≥ 0. That is the job of the feasible-step rule, and it holds only for the points the rule sees.

**Held pairs are excluded from the rule.**
- A working-set pair with target 0 is *held*: its row is in the projection, so its gap rate aᵀd is meant to be 0.
- It is excluded from `max_step`. Otherwise a point at the separation that slides along a curved container wall
  would lock the step (iteration 227).

**Dependent rows break aᵀd = 0.**
- The rows of the working set are dependent when many points share an element. Against a plane only the normal
  dofs count, so the rank is at most about the touched dofs / 3: for example, 654 pairs on 213 touched dofs.
- The far pairs carry negative equality targets (sep − gap). With dependent rows those targets can only be met in
  the least-squares sense (W Wᵀ Aᵀ rhs), and the residual lands on the held rows.
- Measured on gyroid 1/32: held pairs lost up to 1.5e-6 of gap per Newton iteration, against a separation of
  4.69e-7. The minimum constraint gap went below zero (−1.88e-7) in 2 of 15 unguarded multigrid runs (iterations 233–235), so the audit
  penetrated with it.
- Not the cause: the rank tolerance of the pivoted factor (1e-15 against 1e-12) and the orthogonality of Q (a second
  Cholesky-QR pass). Neither change removed the losses.

**Rule that restores the invariant** (`DIFF_VBD_IMPLICIT_HELD_GUARD`). For every held pair with aᵀd < 0, cap the
step at α ≤ gap / (2 |aᵀd|).
- **Planes:** the gap is affine along the update, so the pair keeps at least half its gap. A pair that starts the
  iteration at gap > 0 ends it at gap > 0, and by induction over the iterations every constraint point stays at
  gap > 0.
- **Container spheres:** a held pair also drifts at second order along a chord. aᵀd is only the first-order rate, so
  the cap does not bound that drift. For container spheres the argument still rests on the restoration of iteration
  227, which is not a proof.
- **Within-step violations:** without the cap, one Newton iteration lost up to 6.7e-6 (an iterate at −3.5e-6), invisible to the step-end audit.
- **Cost:** a held pair the cap binds on can shrink the step. With the cap active, 8 of 8 runs (gyroid 1/32 and
  1/16, bowl 1/32; block-Jacobi and V-cycle) kept zero penetration at unchanged accuracy, with no added stalls.

**Open for P4.**
- The cap keeps gap > 0, but not gap ≥ separation. The guard argument of §6 needs gap ≥ 0 only, so this suffices.
- The host fallback (the JAX reference solve after flag 4) has the same exclusion. It is not yet checked.
- A cleaner fix is to make the targets consistent: the far targets as inequalities, or the held rows weighted in the
  least-squares solve. Then aᵀd = 0 would hold exactly and the cap would never bind.
