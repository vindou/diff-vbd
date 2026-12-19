# Literature: implicit-surface elastodynamics

Started iteration 151 (2026-12-13, P0). Every entry says how it was checked. "Search summary" means it was checked from search-result abstracts and project pages; the full text has not been read.

## 1. Citations of proposal §1, checked

| Paper | Exists | What it is (checked) | Matches the proposal's description? |
|---|---|---|---|
| Simplicits, Modi, Sharp, Perel, Sueda, Levin; ACM TOG 43(4), SIGGRAPH 2024 ([page](https://research.nvidia.com/labs/toronto-ai/simplicits/), [arXiv 2407.09497](https://arxiv.org/abs/2407.09497)) | yes | Any representation is treated as an occupancy function. A per-object neural field gives skinning-weight handles, trained on random perturbations with Monte Carlo energy. The simulation runs in the reduced handle space. | yes |
| Fast 3D solvers for interactive computational mechanics, Gavranovic, Hassan, Failer, Hartmann; J. Math. Industry 14:22, 2024 ([DOI](https://doi.org/10.1186/s13362-024-00160-x)) | yes | An immersed-boundary structural solver (linear elasticity, industrial setting) using GPU MINRES/CG with a GPU geometric multigrid preconditioner. | yes; note it is linear and static |
| Robust and Artefact-Free Deformable Contact with Smooth Surface Representations, Du, Li, Coros, Thomaszewski; CGF 43(8), SCA 2024 ([DOI](https://doi.org/10.1111/cgf.15187)); preprint "No Free Slide", arXiv 2308.01696 | yes | IMLS surfaces built *from a mesh*, giving a smooth distance for deformable contact with implicit Euler, plus self-collision detection for IMLS. Motivated by spurious tangential forces of C0 (piecewise-linear) contact in IPC. | yes; the elasticity is still mesh-based |
| Real-time Collision Detection between General SDFs, Liu, Zhang, Wang, Yip, Liu, Jin; GMP 2024, best paper ([page](https://dlpf.github.io/sdf-collision.github.io/)) | yes | Discrete SDF–SDF detection: parts in bounding volumes, then penetration depth, contact points and normals. Handles continuous and discrete SDFs. | yes; discrete (not continuous) detection, rigid shapes |
| FreeForm: Reduced-Order Deformable Simulation from Particle-Based Skinning Eigenmodes; NVIDIA, CVPR 2026 ([arXiv 2605.29318](https://arxiv.org/abs/2605.29318)) | yes | RKPM (mesh-free particle) discretisation. Skinning weights come from generalized eigenmodes of the elastic Hessian, for reduced-order hyperelasticity without meshes. | yes (search summary) |
| Alternating Spatial-Temporal Optimization for CCD of SDFs, Nielsen, Erleben; CGF 45(8), 2026 ([DOI](https://doi.org/10.1111/cgf.70570)) | yes | SDF–SDF CCD as an alternating space/time optimisation over sampled surface points moved along SDF tangent spaces. Often under 1 ms on one CPU core. Authors call it the first practical SDF–SDF CCD. | yes; rigid motion (search summary) |
| ILS-MPM, Liu, Sun; CMAME 369:113168, 2020 ([arXiv 2001.02412](https://arxiv.org/abs/2001.02412)) | yes | Level sets on a structured grid as particle boundaries, MPM bodies, penalty contact with Coulomb return mapping, and Hamilton–Jacobi level-set transport. | yes; penalty contact, so not intersection-free |

All seven citations exist and are described fairly. None of them combines a continuous (non-mesh) elasticity basis with *certified* intersection-free contact.

## 2. Closest prior work, found in iteration 151

These were not in the proposal. Ordered by how much they threaten the novelty claim.

1. **Embedded IPC**, Du, Yu, Ma, Jiang et al., arXiv 2409.16385, 2024 ([page](https://sites.google.com/view/embedded-ipc)). Elasticity, inertia and gravity live on a coarse *embedding mesh*. Barrier and friction are evaluated on the original fine surface mesh. The embedding is linear in the reduced coordinates, so the fine mesh's trajectories are linear and ACCD clamps each line search. This is the closest mesh analogue of our plan: elasticity on a coarse basis with contact at fine resolution. **Difference:** it needs a fine surface mesh and certifies with CCD on it, whereas we have no surface mesh. It does show that "coarse mechanics plus fine contact, with certified steps" is published *when a surface mesh exists*. It is a baseline we must compare against or explain away. Medial IPC (reduced subspace plus CCD) is related.
2. **Immersed Incremental Potential Contact (IIPC)**, Y. Mi (IHPC), IGA 2025 conference abstract ([abstract](https://iga2025.cimne.com/event/contribution/438f8a69-df79-11ef-94cb-000c29ddfc0c)). Immersed isogeometric (B-spline) elasticity combined with IPC. This is close to our P1 + P2 combination. Only the abstract has been found. It is unknown how the contact surface is represented (probably a boundary mesh or quadrature points) and whether steps are certified. **Watch item:** search again for a full paper at each P-gate.
3. **High-Order IPC on curved meshes**, Ferguson, Jain, Zorin, Schneider, Panozzo; SIGGRAPH 2023 ([arXiv 2205.13727](https://arxiv.org/abs/2205.13727)). High-order bases and geometry. Contact runs on a dense *linear collision proxy* whose trajectories stay linear under a linear map of the DOFs. They chose a proxy precisely because conservative CCD between curved surfaces is expensive. This is exactly the cost our convex-hull approach would face, and evidence that the hull is a known but avoided route.
4. **High-Order Continuous Geometrical Validity**, Sichetti, Huang, Attene, Zorin, Puppo, Panozzo; ACM TOG 44(5):171, 2025 ([arXiv 2406.03756](https://arxiv.org/abs/2406.03756)). A conservative test that high-order elements (tets, hexes, any order) stay valid (positive Jacobian) along a piecewise-linear trajectory. It is directly relevant to P4's injectivity part (local validity), *not* to contact. It is probably reusable for trilinear and B-spline cells, which are hexahedral elements.
5. **Geometric Contact Potential**, Huang et al., 2025 ([arXiv 2402.00719](https://arxiv.org/abs/2402.00719)). A surface-integral barrier for smooth and piecewise-smooth surfaces, demonstrated with NURBS contact surfaces. Intersection-freedom still depends on a CCD step. This is relevant if we move to continuous patch contact (proposal §5).
6. **Immersed / cut-cell stabilisation**, for P1:
   - Rüberg, Cirak, García Aznar, immersed FE for nonlinear (neo-Hookean) solids, 2016 ([PMC7175676](https://pmc.ncbi.nlm.nih.gov/articles/PMC7175676));
   - extended B-splines (boundary control points reassigned to interior neighbours; e.g. [arXiv 2610.36349](https://arxiv.org/abs/2610.36349));
   - eigenvalue stabilisation for immersed explicit dynamics (Bürchner et al., [arXiv 2509.07632](https://arxiv.org/abs/2509.07632));
   - boundary-conformal quadrature for finite-deformation immersed IGA (Elbadry, Antolín, Weeger 2025, [PMC12399451](https://pmc.ncbi.nlm.nih.gov/articles/PMC12399451));
   - scalable multigrid for immersed FE/IGA ([arXiv 1903.10977](https://arxiv.org/abs/1903.10977)), relevant to the P6 preconditioner.
7. **Point/triangle–SDF CCD**: Xu & Barbič 2014 (point–SDF); Pelletier-Guénette et al., SCA 2025 (triangle–SDF real-time CCD). These are rigid-SDF building blocks.
8. **Dynamic SDF reconstruction for deformable contact**, CMAME 2025 ([ScienceDirect S0045782525005092](https://www.sciencedirect.com/science/article/abs/pii/S0045782525005092)). This is FE dynamics with a rapidly rebuilt SDF for detection. It is penalty-style and mesh-based.

## 3. Novelty table (updated iteration 151)

| Concept | Status |
|---|---|
| Mesh-free / immersed elasticity, incl. B-spline, hyperelastic | established (immersed FE/IGA, Simplicits, FreeForm) |
| Coarse mechanics basis + fine contact with certified (CCD) steps | **published when a fine surface mesh exists** (Embedded IPC, High-Order IPC proxy) |
| Immersed IGA + IPC | **announced** (IIPC abstract, 2025); details unknown |
| SDF–SDF detection and CCD | established for rigid motion (GMP 2024, CGF 2026) |
| Certified validity of high-order elements along a trajectory | established (Sichetti et al. 2025) |
| **Certified intersection-free steps for a continuous deformation field with no surface mesh**, from basis-level bounds (convex hull of control points, hierarchically refined) | **not found**: still open, and still our main candidate contribution |
| SDF-native deformable–deformable contact inside a Newton–Krylov IPC-style solver on GPU | not found as one system |

**P0 gate verdict (provisional, after the literature part):** the novelty has *narrowed*, but it has not collapsed. The contribution has to be framed against Embedded IPC and High-Order IPC: "we certify without any surface mesh, from the basis itself". IIPC needs to be watched.

## 4. Gyroid / TPMS follow-up (amendment of 2026-12-13; iteration 154)

The external note the amendment cites was not filed on disk, so its citations could not be checked one by one. These are from a fresh search (search summaries only, no full texts read).

- **TPMS crash with body-fitted FE is standard and has known gaps.**
  - "Gyroid structures for crash energy management", *Computation* 12(12):248, 2024 ([MDPI](https://www.mdpi.com/2079-3197/12/12/248)): meshing the real gyroid geometry captures the high-strain-rate force peak but **does not predict densification correctly**; a reduced 125-element model is used instead. Check this in the full text before quoting it.
  - Explicit-FE 316L TPMS impact validated against experiments, theory up to densification ([USP repository](https://repositorio.usp.br/directbitstream/c3f5873c-d351-4473-b95c-f7c6802a1290/3253465.pdf)).
  - A UTS study where the timing of **internal self-contact** explains energy absorption ([UTS](https://opus.lib.uts.edu.au/bitstream/10453/185181/3/Experimental%20and%20numerical%20studies%20on%20mechanical%20properties%20of%20TPMS%20structures.pdf)).
  - A review note: solid models suit the plateau and densification; shell models suit the elastic range. This bears on the shell-baseline scope question.

  Densification is self-contact dominated, so our P4 adversarial gyroid case matches a documented weakness of current practice.
- **Immersed or implicit TPMS.**
  - "Variable offsets and processing of implicit forms … heterogeneous conforming microstructure" ([arXiv 2408.14068](https://arxiv.org/abs/2408.14068)): TPMS implicit trivariates immersed in a background analysis mesh. Closest to our P1, but static and without contact.
  - "Efficient Fine-Scale Simulation of Nonlinear Hyperelastic Lattice Structures" ([arXiv 2603.10741](https://arxiv.org/abs/2603.10741)): fine-scale nonlinear hyperelastic lattices. Read at the P1 gate (iteration 155). Guillet, Hirschler, Jolivet, Antolin and Bouclier, March 2026:
    - spline-composed IGA lattices (truss, BCC, auxetic cells; no TPMS), quasi-static neo-Hookean;
    - Newton with a reduced-basis, EIM-like choice of principal cells feeding an inexact FETI-DP preconditioner;
    - serial on one CPU core (Apple M2);
    - largest 3D case: 2048 BCC cells, 1.33M DOFs, about 3.5 h and 10.5 GB, where the standard solver runs out of memory;
    - no contact, self-contact, dynamics or derivatives, and no comparison with body-fitted FE.

    **Not a competitor on our novelty axes.** It is a mechanics-speed reference point for P6 only.
  - Voxel-to-hex mapping of TPMS and Abaqus isosurface models are the common baselines.
- **Graphics.** No SIGGRAPH/TOG work found on deformable gyroid or TPMS contact.
  - Barbič & James (SCA 2007; IEEE ToH 2008): point proxies against deformable distance fields, for haptics. This is the classic precedent for sample-vs-distance-field contact (our P2/P3 first model).
  - Hierarchical hp-adaptive SDFs (Koschier et al., SCA 2016): an SDF representation option.
- **Node duplication for disconnected material** (amendment requirement), established precedent:
  - virtual node algorithm, Molino, Bao, Fedkiw, SIGGRAPH 2004 ([DOI](https://doi.org/10.1145/1015706.1015734)): duplicate cut elements, one replica per material piece;
  - Sifakis et al. 2007 (arbitrary cuts);
  - Wang, Jiang, Schroeder, Teran 2014 (adaptive VNA);
  - a robust grid-based embedding of self-intersecting surfaces ([arXiv 2201.06256](https://arxiv.org/abs/2201.06256));
  - TUM hexahedral multigrid cutting.

  Our per-piece trilinear duplication is that idea on a hex grid. The new part is using it to keep the hull property per piece for certification.
- **Novelty after this follow-up:** unchanged. Nothing found does SDF-native, intersection-free gyroid contact. The crash literature names self-contact and densification as hard for body-fitted FE, which strengthens the case for the demonstration.
