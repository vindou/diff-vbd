<!-- Source: an external assistant's reply to the user, after it read the newton_mk technical report. Pasted by the user on 2026-12-13.
     Kept here as the starting point of the implicit-surface elastodynamics direction. The text is that reply with the formatting fixed
     (math as $$…$$, favicon/footnote junk and utm tracking parameters removed). Its content has not been changed.
     NOTHING HERE IS VERIFIED: the citations, the claims about novelty and the maths all have to be checked (directive.md, phase 0).
     Our own notes are in section 10, after the original text. -->

# SDF-native, variational, implicit elastodynamics: proposal

Having read the `newton_mk` technical report, what is proposed is more specific than Simplicits or conventional mesh-free simulation.

The target is an **SDF-native, variational, implicit elastodynamics solver** that keeps the numerical strengths of the current implementation:

- Newton–Krylov convergence rather than explicit time stepping.
- Spatially local blocks, analogous to VBD.
- GPU-friendly Hessian assembly and preconditioning.
- Intersection-free frictional contact.
- Implicit differentiation through converged time steps.

But without tetrahedralization, surface triangulation, or vertex-triangle and edge-edge collision primitives.

The existing incremental potential, projected Newton system, two-level Galerkin preconditioner and implicit adjoint are particularly amenable to such an extension.

**Keep the optimization framework and replace the underlying spatial discretization and contact representation.** Do not start by replacing Newton with an Eulerian level-set time integrator.

## 1. Literature closest to this formulation

| Paper | Year | Relevance to `newton_mk` |
|---|---|---|
| [Simplicits](https://research.nvidia.com/labs/toronto-ai/simplicits/) | 2024 | Geometry-agnostic variational elasticity with continuous deformation bases |
| [Fast 3D Solvers for Interactive Computational Mechanics](https://link.springer.com/article/10.1186/s13362-024-00160-x) | 2024 | SDF-defined embedded geometry and efficient structured-grid mechanics |
| [Robust and Artefact-Free Deformable Contact with Smooth Surface Representations](https://doi.org/10.1111/cgf.15187) | 2024 | Implicit moving least squares surfaces for smooth deformable contact |
| [Real-time Collision Detection Between General SDFs](https://dlpf.github.io/sdf-collision.github.io/) | 2024 | Direct SDF–SDF collision detection |
| [FreeForm](https://research.nvidia.com/labs/sil/projects/freeform/) | 2026 | Mesh-free hyperelasticity using particle-based eigenmodes |
| [Alternating Spatial-Temporal Optimization for Continuous Collision Detection of Signed Distance Fields](https://doi.org/10.1111/cgf.70570) | 2026 | Mesh-free continuous collision queries between moving implicit objects |

Another relevant, older paper: [ILS-MPM: An Implicit Level-Set-Based Material Point Method for Frictional Particulate Contact Mechanics of Deformable Particles (2020)](https://www.sciencedirect.com/science/article/pii/S0045782520303534). It combines implicit time integration, level-set geometry, large deformation and frictional multibody contact, but uses material points and a background computational grid.

No single paper was found that combines all the properties of this solver with a completely implicit geometric representation and certified, localized feasible updates analogous to DAT.

## 2. What replaces the vertices?

A spatially continuous, compactly supported displacement basis defined in material coordinates.

Let the rest geometry be an SDF:

$$\Omega_0=\{\mathbf X:\phi_0(\mathbf X)<0\}.$$

Define a deformation field:

$$\boldsymbol\chi_{\mathbf q}(\mathbf X) =\mathbf X+\sum_{i=1}^{N}B_i(\mathbf X)\,\mathbf q_i$$

where $B_i$ are compactly supported scalar basis functions, $\mathbf q_i\in\mathbb R^3$ are displacement coefficients, and $N$ is the number of active basis functions.

The basis could be trilinear hat functions, tensor-product B-splines, moving least squares functions or compactly supported radial basis functions.

This decouples the **geometric resolution** of the object from its **mechanical degrees of freedom**: a geometrically detailed SDF with millions of samples, but only a few thousand active displacement coefficients.

Unlike Simplicits, start with local, deterministic basis functions rather than a learned deformation basis. They suit the existing block-sparse architecture, local updates and geometric multigrid better.

## 3. The incremental potential carries over almost unchanged

Optimize the deformation coefficients $\mathbf q$ instead of vertex positions:

$$G(\mathbf q)= \frac{1}{2h^2}\int_{\Omega_0} \rho_0 \left\| \boldsymbol\chi_{\mathbf q}- \widetilde{\boldsymbol\chi} \right\|^2 dV +\int_{\Omega_0}W(\mathbf F_{\mathbf q})\,dV +E_{\mathrm{contact}}(\mathbf q) +E_{\mathrm{friction}}(\mathbf q)$$

The deformation gradient becomes

$$\mathbf F_{\mathbf q}(\mathbf X) =\mathbf I+\sum_i \mathbf q_i\otimes\nabla B_i(\mathbf X).$$

The stable Neo-Hookean, Mooney–Rivlin, Gent and other constitutive models are reused unchanged.

Instead of integrating over tetrahedra, use integration points sampled directly inside the SDF:

$$E_{\mathrm{elastic}}(\mathbf q) \approx\sum_{k=1}^{Q}w_k\, W\!\left(\mathbf F_{\mathbf q}(\mathbf X_k)\right).$$

Mass matrix:

$$M_{ij}= \int_{\Omega_0}\rho_0 B_i B_j\,dV$$

with each scalar entry multiplied by the $3\times3$ identity.

Because the formulation is total-Lagrangian, the material quadrature points, basis gradients and mass matrix can all be precomputed.

## 4. The SDF equivalent of VBD

Vertex Block Descent is block coordinate descent, not a mesh-specific algorithm. The block variable becomes $\mathbf q_i\in\mathbb R^3$ instead of a vertex position, and the local update

$$\Delta\mathbf q_i= -\left(\nabla^2_{\mathbf q_i\mathbf q_i}G\right)^{-1} \nabla_{\mathbf q_i}G$$

is still a $3\times3$ solve.

For elasticity, define $\mathbf A_{ki} =\partial\operatorname{vec}\mathbf F_k / \partial\mathbf q_i$ and let $\mathbf C_k$ be the constitutive Hessian. The elastic Hessian blocks are

$$\mathbf H_{ij}^{e} =\sum_k w_k\,\mathbf A_{ki}^{T} \mathbf C_k\,\mathbf A_{kj},$$

essentially the same structure as the tetrahedral assembly.

| Operation | Existing solver | Proposed solver |
|---|---|---|
| Local DOF | Vertex | Basis coefficient |
| Local block | $3\times3$ | $3\times3$ |
| Elastic integration | Tetrahedra | Material quadrature points |
| Sparsity | Mesh adjacency | Basis support overlap |
| Parallel coloring | Mesh graph | Structured support graph |
| Global solve | Newton–PCG | Newton–PCG |
| Coarse space | Embedded trilinear grid | Nested basis hierarchy |

Based on the VBD experiments in the report, use block descent mainly as a **multigrid smoother or Newton preconditioner**, not as the primary nonlinear solver. Local relaxation struggles with smooth error modes and dense contact when tight convergence is required, and changing the geometry representation will not remove that spectral problem.

## 5. SDF-native contact

For deformable objects $A$ and $B$, the current implicit fields are

$$\psi_A(\mathbf x;\mathbf q_A)= \phi_A^0\!\left(\boldsymbol\chi_A^{-1}(\mathbf x)\right),\qquad \psi_B(\mathbf x;\mathbf q_B)= \phi_B^0\!\left(\boldsymbol\chi_B^{-1}(\mathbf x)\right).$$

Instead of vertex-triangle and edge-edge pairs, search for local minima of separation between the continuous surfaces. The exact Euclidean gap between disjoint bodies:

$$d(\mathbf q_A,\mathbf q_B) =\min_{\mathbf X,\mathbf Y}\ \left\| \boldsymbol\chi_A(\mathbf X) -\boldsymbol\chi_B(\mathbf Y) \right\| \quad\text{s.t.}\quad \phi_A^0(\mathbf X)=0,\ \ \phi_B^0(\mathbf Y)=0.$$

This needs neither triangulation nor SDF reconstruction; it searches over material-space implicit boundaries. In practice, solve localized versions to find multiple contact regions, not just the globally closest pair. Contact locations become optimization variables on continuous implicit surfaces rather than discrete mesh features.

For a locally unique, regular closest-point solution, the envelope theorem gives the first derivative of the gap without differentiating the closest-point iteration:

$$\frac{\partial d}{\partial\mathbf q_i^A} =B_i(\mathbf X^*)\,\mathbf n,\qquad \frac{\partial d}{\partial\mathbf q_j^B} =-B_j(\mathbf Y^*)\,\mathbf n,$$

with $\mathbf n$ pointing from the closest point on $B$ to that on $A$.

The existing cubic contact potential is reused, $E_c=\kappa\max(\hat d-d,0)^3$, with the familiar Hessian structure

$$\nabla^2E_c= b''(d)\,\nabla d\,\nabla d^T+ b'(d)\,\nabla^2d,$$

so the first-pass Gauss–Newton contact block $\mathbf H_c^{GN} =b''(d)\,\nabla d\,\nabla d^T\succeq0$ transfers directly.

The exact second-order term is harder, because the closest points move as the coefficients change; it comes from implicitly differentiating the local closest-point optimality system.

A possible advantage of smooth implicit surfaces: many of the discrete closest-feature transitions of vertex-triangle and edge-edge distances disappear. Nonsmoothness is not eliminated where the closest point is nonunique or contact regions change.

## 6. Can DAT be generalized to continuous fields?

Potentially the strongest research contribution.

Current DAT works because restricting the vertices of a triangle to one side of a dividing plane restricts every point of the triangle to that side. A similar property holds for nonnegative, partition-of-unity bases. If

$$\Delta\mathbf u(\mathbf X) =\sum_i B_i(\mathbf X)\,\Delta\mathbf q_i,\qquad B_i(\mathbf X)\geq0,\qquad \sum_iB_i(\mathbf X)=1,$$

then

$$\|\Delta\mathbf u(\mathbf X)\| \leq\max_{i\in\operatorname{supp}(\mathbf X)} \|\Delta\mathbf q_i\|.$$

So the displacement of an entire continuous material region is bounded by that of its control coefficients, which allows a hierarchical truncation algorithm over basis supports or spatial cells. If two material patches have a certified lower bound $d_{\mathrm{LB}}$ on their initial separation and their maximum possible displacements satisfy $D_A+D_B<d_{\mathrm{LB}}$, they cannot intersect anywhere along the proposed linear coefficient update: a conservative, continuous analogue of per-vertex displacement truncation.

A candidate algorithm would use spatial subdivision and tighter directional bounds so as not to over-restrict tangential motion.

The hard part is making these bounds tight and cheap. Global injectivity or self-intersection must be certified separately: positive local deformation Jacobians alone are not enough.

B-splines and other nonnegative partition-of-unity bases are especially attractive here.

## 7. Why this could be faster than the current implementation

The gains would come from the data layout and possibly the number of mechanical DOFs, not merely from using an SDF.

- Existing `newton_mk`: irregular sparsity, variable adjacency, indirect memory accesses.
- Structured implicit mechanics: predictable support stencils, structured indexing, natural multigrid hierarchy. Contact still adds irregular couplings.

The report names PCG bandwidth, irregular assembly, coarse-system construction, atomics contention and contact processing as large costs. A structured basis could improve several at once:

| Component | Potential improvement |
|---|---|
| Elastic assembly | Regular support patterns |
| Hessian-vector products | Matrix-free quadrature or structured stencil operations |
| PCG | More coalesced memory access |
| Preconditioning | Geometric multigrid instead of a separately built dense coarse inverse |
| Contact detection | Hierarchical implicit field queries |
| Shape resolution | Independent of displacement DOF resolution |
| Preprocessing | No geometry-conforming mesh generation |
| Differentiability | Possible derivatives with respect to implicit geometry parameters |

Risks: cut cells with tiny occupied volumes can cause severe ill-conditioning; wide basis support can increase Hessian density; coarse fields can artificially couple nearby disconnected material regions; implicit closest-point queries might cost more than primitive distances. These have to be measured, not assumed away.

## 8. What to prototype

An incremental extension of `newton_mk`, not a new solver:

1. **Implicit reference geometry**: analytical SDF or sparse voxel SDF.
2. **Mechanical basis**: trilinear coefficients on a sparse reference-space grid.
3. **Quadrature**: precomputed material samples and basis gradients.
4. **Implicit time integration**: reuse projected Newton–PCG and the constitutive kernels.
5. **Implicit contact**: material surface samples, then continuous patch optimization.
6. **Certified feasibility**: hierarchical support-based DAT analogue.
7. **Differentiability**: implicit adjoint with geometry and active-constraint derivatives.

Start with the cantilever bars of the existing benchmark suite (mechanics and linear solver without contact). Then the bowl, whose collider is already analytical. Then the stack and pile scenes, for implicit deformable-deformable contact.

Compare at equal physical accuracy (displacement, strain energy, contact force, deformation error), not at equal DOF counts or equal nonlinear residual tolerances.

## 9. Where the novelty lies

| Concept | Existing literature |
|---|---|
| Mesh-free elasticity | Extensive |
| SDF-defined mechanical domains | Extensive |
| Newton–Krylov elastodynamics | Extensive |
| Local block coordinate descent | Established |
| Direct SDF–SDF collision detection | Established |
| Reduced-order implicit deformation | Established |
| Certified localized truncation of continuous implicit deformation fields | Worth investigating further |

Research question:

> Can a continuously represented elastic solid be simulated with a sparse, GPU-resident Newton–Krylov solver while maintaining certified intersection-free contact, without ever constructing an explicit surface or volumetric mesh?

Working title: **Mesh-Free Intersection-Free Elastodynamics on Implicit Geometry**.

The most compelling contribution would be the continuous-field equivalent of DAT, particularly if it enables independent local updates without giving up contact guarantees.

Also investigate **hierarchical deformation bases**, which connect deformation-aware simplification, spherization and SDF-based elastodynamics: instead of simplifying triangles or generating collision spheres, adapt the resolution of the mechanical deformation field while keeping the original implicit geometry. That could change how simulation cost scales with geometric complexity.

This is a proposed architecture, not a verified novel algorithm. Do not claim intersection-freedom until the continuous support bounds, candidate coverage, self-contact handling and deformation injectivity conditions have been formally established.

---

## 10. Our notes (added 2026-12-13, not part of the pasted text)

Things to check or exploit, found while filing the proposal. Each is a hypothesis until a phase of the directive confirms it.

1. **A convex-hull property, stronger than the norm bound of section 6.** Trilinear hats (and B-splines of any degree) reproduce linear functions: $\sum_i B_i(\mathbf X)\,\mathbf X_i=\mathbf X$. So $\boldsymbol\chi(\mathbf X)=\sum_i B_i(\mathbf X)\,(\mathbf X_i+\mathbf q_i)=\sum_i B_i(\mathbf X)\,\mathbf x_i$: every deformed material point lies in the convex hull of the deformed control points of its cell (for B-splines, of its support). Along a linear update $\mathbf x_i+t\,\Delta\mathbf q_i$, $t\in[0,1]$, the whole cell stays inside the convex hull of the control points' segments. This is exactly the property DAT uses for triangles, so DAT's plane-separation argument may carry over per cell with the cell's 8 (trilinear) or 27/64 (quadratic/cubic B-spline) control points in place of a triangle's 3 vertices. The cost is looseness: a cell's hull is much larger than its material surface when the cell is mostly empty (cut cells). Hierarchical subdivision of the basis (B-spline knot insertion gives the refined control points exactly) can tighten it.
2. **Section 5's current-configuration fields $\psi=\phi^0\circ\boldsymbol\chi^{-1}$ need $\boldsymbol\chi$ to be invertible**, which is what we are trying to certify. Work in material space (the constrained closest-point problem of section 5, or surface samples) and never evaluate $\boldsymbol\chi^{-1}$.
3. **The envelope-theorem gradient needs $d>0$ and an isolated, regular minimiser** (nondegenerate second-order conditions on both surfaces). Flat-on-flat contact, the common case in stacks, has non-isolated minimisers. Surface quadrature samples (a distance per sample, as with vertices now) avoid this and should be the first contact model; continuous patch optimisation only if samples are measured to be inadequate.
4. **Cut-cell conditioning** (section 7 risks) is a known problem of embedded/immersed FEM; standard remedies are cell aggregation/agglomeration, ghost-penalty stabilisation and extended B-splines. Survey before inventing.
5. **The existing coarse space already is an embedded trilinear grid** (`newton_mk` coarse cells). With a trilinear fine basis the two-level preconditioner becomes nested geometric multigrid, possibly reusing `coarse.auto_cells`.
6. **"Equal physical accuracy" needs a reference.** Use a fine tetrahedral `newton_mk` solve of the same SDF (and, for the bars, the analytic or converged-FEM tip deflection) as ground truth; quote error against it, not against each solver's own converged answer as the StiffGIPC comparison did.
