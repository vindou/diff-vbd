# diff-vbd

Differentiable soft-body simulation on tetrahedral meshes, built on
[JAX](https://github.com/jax-ml/jax). It loads a mesh, assembles boundary conditions from
selector geometry, and steps an implicit time integrator with frictional contact. The
default solver is **Vertex Block Descent (VBD)**, with optional Chebyshev acceleration
and line search.

What is in the package:

| | | |
|---|---|---|
| **Solvers** | VBD (default), a learned solver (NeDO), and an experimental CUDA Newton-Krylov solver (`newton_mk`). All minimise the same incremental potential and are swapped per run. | [Solvers](#solvers) |
| **Materials** | Stable Neo-Hookean (default) and seven more laws in inversion-stable form: Mooney-Rivlin, Yeoh, polynomial, Arruda-Boyce, Gent, Ogden, St. Venant-Kirchhoff. | [Material models](#material-models) |
| **Contact** | Barrier or cubic contact against colliders and between meshes, with friction. | [Contact](#contact) |
| **Static solves** | The equilibrium of a loaded body, with a certificate that it is one. | [Static equilibrium](#static-equilibrium) |
| **Gradients** | The energies are JAX functions; `newton_mk` provides an implicit gradient of a whole time step in the material parameters and the previous state. | [Newton-Krylov megakernel](#newton-krylov-megakernel-experimental) |
| **Output** | NPZ archives and streaming XDMF/HDF5 for ParaView. | [Visualization](#visualization) |

## Installation

The repository is a [uv](https://docs.astral.sh/uv/) project with a committed lockfile:

```bash
uv sync --extra dev --extra train --extra viz                # laptop / CPU
uv sync --extra dev --extra train --extra viz --extra cuda   # Linux + NVIDIA GPU
uv run pytest
```

| Extra | Brings in | Needed for |
|---|---|---|
| `dev` | pytest | the tests |
| `train` | Equinox, optax | the NeDO solver |
| `viz` | h5py, scipy | XDMF/HDF5 export (and its tests) |
| `cuda` | JAX GPU wheels: CUDA 13 on Python 3.12+, CUDA 12 below | running on a GPU |

`cuda` is marked Linux-only, so the one lockfile serves both a Mac and a GPU host. Plain
pip still works:

```bash
pip install -e .          # CPU
pip install -e ".[cuda]"  # GPU wheels
pip install -e ".[dev,train,viz]"   # + what the tests import (pytest, Equinox/optax, h5py)
```

An installed wheel contains the package only. The example configs, the validation meshes
(`assets/validation`) and the NeDO checkpoint (`assets/nedo`) are files of the repository:
work from a checkout to use them (`$DIFF_VBD_VALIDATION_ASSETS` points the validation
suite at a copy of `assets/validation`).

Requires Python 3.10+. The experimental `newton_mk` solver also needs its CUDA libraries
compiled once on the GPU machine; see [its section](#newton-krylov-megakernel-experimental).

## Quickstart (library API)

```python
import diff_vbd as dv

# Build a problem from a YAML config (see examples/ for the schema)
problem = dv.load_problem_from_yaml("examples/cantilever_beam.yaml")

state = dv.initial_state(problem)
final_state, history = dv.simulate(problem, state, num_steps=100)

dv.export_simulation_npz("out.npz", problem, history)
```

Everything in the public API is re-exported from the top-level package — see
[`src/diff_vbd/__init__.py`](src/diff_vbd/__init__.py) for the full surface
(`assemble_problem`, `step`, `simulate`, boundary-condition builders, exporters, etc.).

## Quickstart (CLI)

Installing the package registers a `diff-vbd` console script:

```bash
diff-vbd --config examples/cantilever_beam.yaml --platform cpu --out out.npz
```

Key flags: `--platform {cpu,gpu}` (default `gpu`), `--steps N` (override the config),
`--out PATH` (NPZ trajectory output), `--solver {vbd,newton_mk}` (override the
config's `solver.type`; NeDO is chosen in the config, where its checkpoint is named),
`--precision float64` (needed for contact), and GPU memory
controls (`--gpu-preallocate`, `--gpu-mem-fraction`).

## Visualization

Trajectories stream to XDMF + HDF5 as they are computed, which ParaView opens directly:

```bash
pip install 'diff-vbd[viz]'
diff-vbd --config examples/block_on_plane.yaml --precision float64 \
         --paraview-out runs/block --volume-stride 10 --no-npz
```

```
runs/block/
  surface.xdmf      open this to scrub the trajectory
  volume.xdmf       open this to clip into the interior or threshold J < 0
  traj.h5           both indices point here; the only large file
  colliders.vtp     static plane/sphere geometry, load alongside either index
  diagnostics.csv   min_toi, active pairs, minimum Jacobian per frame
  config.yaml       copy of the input, so the run can say what produced it
```

Or from the library, composing sinks yourself:

```python
from diff_vbd.export import open_run_directory

sink = open_run_directory("runs/block", volume_stride=10)
final_state, _ = dv.simulate(problem, state, num_steps=1000, sink=sink)
```

**Two streams, two strides.** The surface is what you scrub through and it is cheap —
boundary vertices grow as V^(2/3), so a million-vertex mesh has roughly forty thousand of
them, about 1 MB a frame. The volume carries the tets and per-element fields, is tens of MB
a frame, and is rarely needed at full temporal resolution. Writing both at every frame for a
million-vertex, thousand-step run costs ~76 GB; the surface every frame plus the volume every
fiftieth costs ~2.6 GB and loses nothing you would routinely look at.

Fields are chosen, not assumed — see `POINT_FIELDS` and `CELL_FIELDS` in
[`export/fields.py`](src/diff_vbd/export/fields.py). The one worth knowing about is
`jacobian`: stable Neo-Hookean is finite and smooth through inversion by construction, so an
inverted element raises nothing and keeps simulating. Thresholding `J < 0` in ParaView is the
only thing that will tell you it happened, and `diagnostics.csv` carries the same signal as
`min_jacobian`/`inverted_tets` per frame.

Frames are written and forgotten, so `keep_history` defaults to `False` whenever a sink is
attached — retaining the trajectory is the cost the sink exists to avoid. Pass
`keep_history=True` for both, which is what the CLI does unless you give it `--no-npz`.
`sink.close()` runs in a `finally`: `_audit_step` raising mid-run is designed behaviour here,
and the run that stopped at step 37 leaves 36 readable frames plus the diagnostics explaining
why it stopped.

## Configuration

Simulations are described by a YAML config. Minimal cantilever example
([`examples/cantilever_beam.yaml`](examples/cantilever_beam.yaml)):

```yaml
mesh:
  path: beam.msh                 # Gmsh 2.2 binary tetrahedral mesh
selectors:
  clamp:
    path: bc_selector.stl        # binary STL used to select vertices
material:
  mu: 4.638e5                    # Lamé parameters + density
  lam: 4.174e6
  density: 1.04
simulation:
  steps: 100
solver:
  dt: 0.02
  num_iterations: 3
  eps: 1.0e-6
  acceleration: { enabled: false, rho: 0.95 }
  line_search: { enabled: true, num_alphas: 9 }   # on by default
body_force: [0.0, 0.0, -9.81]
dirichlet:
  - selector: clamp
    mode: position
    components: ["0.0", "0.0", "0.0"]
```

The cantilever example ships with its mesh assets (`examples/beam.msh`,
`examples/bc_selector.stl`), so it runs as-is. For your own simulations, supply tetrahedral
meshes and selector geometry and point the config `path` fields at them (relative paths
resolve against the config file's directory).

### Material models

`material.model` selects the constitutive law. The default, `stable_neo_hookean`, needs
nothing beyond `mu`, `lam` and `density`. The others take their own parameters next to `lam` and
`density`:

| `model` | parameters | `mu` |
|---|---|---|
| `mooney_rivlin` | `c10`, `c01` | optional, defaults to `2 (c10 + c01)` |
| `yeoh` | `c10`, `c20`, `c30` | optional, defaults to `2 c10` |
| `polynomial` (generalised Rivlin) | `coefficients` as nested lists, `C[p][q]` | optional, defaults to `2 (C10 + C01)` |
| `ogden` | `moduli`, `exponents`, optional `stretch_floor` (0.5) | optional, defaults to `sum(mu_p a_p) / 2` |
| `arruda_boyce` | `chain_segments` | required |
| `gent` | `limit` (Jm), optional `fraction` (0.9) | required |
| `st_venant_kirchhoff` | none | required |

```yaml
material:
  model: mooney_rivlin
  c10: 3.0e4
  c01: 1.0e4
  lam: 4.0e5
  density: 1.04
```

`mu` and `lam` are always the small-strain Lamé parameters; a law's own coefficients set the
shape of its response and are rescaled to that `mu`. In Python, pass
`material_law=constitutive.mooney_rivlin(c10, c01)` (from `diff_vbd.solver.constitutive`) to
`assemble_problem`.

These are the inversion-stable forms, not the textbook ones. Each law's distortion energy is
written in unnormalised invariants and paired with the stable Neo-Hookean volume term
`lam'/2 (J - alpha)^2`, following Smith, de Goes and Kim (2018), so the energy and its
derivatives are finite for every deformation, including inverted and collapsed elements.
They match the textbook laws in the incompressible limit and differ under large volume
change. Two laws need one more device: Gent follows a quadratic continuation beyond
`fraction * Jm`, where the textbook energy is singular, and Ogden does the same below
`stretch_floor`. Assembly rejects a shear modulus that is not positive, a law with no
shear stiffness of its own, a law whose stiffness the construction's origin term uses up
(the message says which; for Ogden a different `stretch_floor` changes that term), and a
volumetric modulus that is not positive. It warns if, under uniaxial stretch or uniform
scaling up to a stretch of 30, the energy has a second rest state or falls below its rest
value (a polynomial with a negative leading coefficient is unbounded below). The Ogden
energy and its first two derivatives are finite everywhere, but differentiating its
Hessian once more with JAX returns NaN wherever two principal stretches coincide, the rest
state included.
The experimental `newton_mk` solver has CUDA kernels for every model listed here (see its section).

Dirichlet `components` are sandboxed expressions evaluated per step. Besides time `t` they
may reference the constrained vertices' *reference* coordinates `x`, `y`, `z` and the
cylindrical radius `r = hypot(x, y)`, so a single expression can prescribe a field that
varies over the selector — e.g. a cylinder bore driven radially outward by 0.05:

```yaml
dirichlet:
  - selector: bore
    mode: position
    components: ["0.05 * x / r", "0.05 * y / r", "0.0"]
```

`body_force` accepts the same expression language: three numbers are a uniform
acceleration (gravity), three strings are a spatially varying acceleration field
evaluated per vertex over the reference coordinates at assembly — e.g.
`body_force: ["0.0", "0.0", "-9.81 * r / 10.0"]`. Time dependence is rejected: the
field is baked into the problem once, and an expression in `t` would silently freeze
at its initial value. This is the config face of manufactured-solution loading
(`diff_vbd.validation.manufactured` derives the exact body force for an analytic
displacement field; see `examples/spatial_body_force.yaml` for the YAML side).

A Dirichlet entry may also constrain only some axes: `axes: [x, y, z]` booleans, default
all `true`. `axes: [false, false, true]` with zero components is a **roller** — the
frictionless sliding support that symmetry planes, plane-strain end faces, and uniaxial
platens need, with the unconstrained axes left to the solver:

```yaml
dirichlet:
  - selector: end_faces
    mode: position
    components: ["0.0", "0.0", "0.0"]
    axes: [false, false, true]      # pin u_z only; radial slip is free
```

Programmatic callers can instead supply an explicit per-vertex displacement array
(`mode: "array"` plus `dirichlet_values={...}` in `assemble_boundary_conditions`) — the
escape hatch for fields easier to state as data, such as manufactured solutions. The load a
prescribed motion transmits is read back with `reaction_forces(problem, state)`: the
constraint reaction at every vertex, summing to the total load over any driven set
(displacement-controlled indentation measures `P` this way; a roller's reaction is normal
to its sliding plane).

### Contact

Intersection-free contact via the IPC log barrier: continuous collision detection, lagged
Coulomb friction, analytic colliders (plane / sphere), and mesh self-collision. Colliders and
mesh-mesh pairs go through the same barrier, the same friction model and the same
time-of-impact filter — they are one code path, not two.

```yaml
contact:
  enabled: true
  d_hat: 1.0e-3          # activation distance: the barrier turns on inside this gap
  # kappa: 1.0e3         # omit to derive a stiffness matched to the inertia term
  friction_mu: 0.3       # Coulomb coefficient; 0 for frictionless
  eps_v: 1.0e-4          # sliding speed below which a contact is treated as stuck
  self_collision: false  # also detect the mesh against itself
  colliders:
    - kind: plane
      normal: [0.0, 0.0, 1.0]   # points into the free half-space
      offset: 0.0
    - kind: sphere
      center: [0.0, 0.0, -2.0]
      radius: 1.0
      outside: true             # false to be contained *inside* the sphere
```

See [`examples/block_on_plane.yaml`](examples/block_on_plane.yaml). A body supported by a
collider needs **no Dirichlet constraint** — resting on the ground is well-posed on its own,
so that example has no `dirichlet` block at all.

**Contact needs float64.** Pass `--precision float64`. The barrier resolves a gap orders of
magnitude smaller than the mesh coordinates, and it obtains that gap by *subtracting* them:
in float32, at a coordinate of 100, the absolute resolution is `1.2e-5`, so a small positive
gap can round to zero or below — and `log(gap / d_hat)` is then NaN, losing
intersection-freedom to rounding before any solver logic runs. `assemble_problem` rejects a
`d_hat` the float type cannot resolve rather than letting it fail later as a NaN.

#### What "intersection-free" actually guarantees

The guarantee is enforced by a **time-of-impact filter on the whole sweep**, not per vertex.
A per-vertex bound certifies one vertex moving against frozen geometry, but VBD solves a
whole colour in parallel from one snapshot — if a contact pair's endpoints share a colour,
both move and neither certificate covers their combined motion. Worse, Chebyshev acceleration
extrapolates *after* every local solve has finished, where no per-vertex check can see it.
Scaling the entire update by a single conservative factor bounds where the mesh actually ended
up, whatever the interior did.

For analytic colliders the bound is closed-form and holds unconditionally. For mesh-mesh it
rests on the pair set being complete, and that needs two things that work only as a pair:

* the detection band is derived from how far the mesh is about to move, not from `d_hat`, so
  every pair that could reach contact this step is in the set; and
* the sweep clamps each vertex's **cumulative** displacement, so none can leave the band it
  was detected under.

The cost is real and it is the honest limit: the band grows with speed, and past roughly one
body-length of travel per step no once-per-step candidate set can be both bounded and
complete. At that point the pair capacity overflows and says so. **That is by design** — the
alternative is a band that quietly under-covers and lets a surface tunnel unseen. Reduce
`solver.dt`, or set `self_collision_ccd: false` to trade the guarantee for speed (it warns).

Two limits worth stating plainly:

* *"No **non-adjacent** surface primitive pair intersects."* Primitives that share a vertex are
  excluded from detection — a vertex always touches its own triangles — so a triangle inverting
  through its own neighbour is a tet-inversion problem, not a contact one.
* Grazing motion at speed is **over-throttled**, not unsafe. The conservative advance is
  proportional to the gap, so two surfaces sliding past each other fast at a tiny separation
  exhaust the iteration budget and the step gets shorter than it needed to be. The solver
  reports this rather than silently freezing.

`self_collision` also requires a **conforming** tetrahedralisation, and checks it: a
non-conforming split leaves interior faces unpaired, they get reported as *surface* faces, and
self-collision then finds phantom contacts deep inside a solid body at rest. Every surface
edge must be shared by exactly two triangles, or assembly fails. (For a structured grid, use
the Kuhn 6-tet split, which conforms unconditionally, rather than the 5-tet one.)

`self_collision` allocates fixed-capacity pair buffers (`capacity`, `max_per_vertex`).
They are fixed because rebuilding them each step at the *same* shape is a jit cache hit,
whereas a capacity that grew with the contact count would recompile the solver every step.
Overflow is a hard error, never a silent drop of whichever pairs happened to be last.

**`max_per_vertex` is a direct linear multiplier on solve cost**, not just a memory bound —
every vertex evaluates all of its slots on every local solve, of which there are
(colours × sweeps) per step, and the whole thing sits inside a Hessian. Measured on
[`examples/two_blocks.yaml`](examples/two_blocks.yaml): 128 → 9 s/step, 256 → 19 s/step. Size
it tightly; the overflow error names the exact number you need. `capacity` is much cheaper (it
only feeds the time-of-impact filter, a shallow kernel), so give that one room.

Flat-on-flat contact between two coincident faces is the case that stresses `max_per_vertex`:
it generates a large edge-edge fan at a single vertex.

See [`examples/two_blocks.yaml`](examples/two_blocks.yaml) for the mesh-mesh path end to end —
a block dropped onto a fixed block, with no analytic colliders at all. Its assets are generated
by `python examples/make_two_blocks.py`.

### Line search

`num_alphas: N` builds a linear step-size grid from `1.0` down to `0.0` inclusive; raise it to
refine the search. Refining is cheap — the per-vertex gradient, Hessian and solve dominate, so
9 alphas cost only ~9% more than 4, and every alpha is evaluated in parallel under `jax.vmap`.

The `0.0` endpoint matters: it lets a vertex decline to move when every positive step would
increase its local objective. Without it the search is forced to return an objective-*increasing*
step for such vertices, which pumps energy into the mesh and makes the solve diverge as
`num_iterations` grows. Set `alphas: [...]` instead to pin the grid explicitly.

### Energy API

The solver never forms a global energy — VBD's premise is a 3×3 solve per vertex against a
frozen block — but the energies it descends are also stated once, whole-mesh, in
`solver/potential.py`:

```python
import diff_vbd as dv

E = dv.potential_energy(problem, positions, previous_positions)          # elastic + contact
G = dv.variational_energy(problem, positions, inertial_target, previous_positions)
```

`elastic_potential` and `inertia_potential` are the individual terms; `variational_energy`
is G(x), the implicit-Euler objective a VBD sweep decreases. One energy definition, two
consumers: the local vertex objective and this global view share the same kernels
(`tet_energy`, the contact energies), so the forward solve and a future tangent-stiffness
or adjoint path cannot silently disagree about what the energy *is*. The local objective
sums the elements *incident to* a vertex, so it counts each tet (and each contact pair)
four times; the tests pin that factor exactly rather than assuming it.

Two limits worth stating: gradients of these potentials do not differentiate through
contact *detection* (the active set and classifications are frozen inputs, refreshed by
`redetect_contacts`), and monotone descent of G is only guaranteed in the regime the VBD
paper's argument covers — line search on, Chebyshev acceleration off, no contact filter
rescaling the sweep.

## Solvers

`simulate` takes a `solver=` argument. Leave it out and you get VBD, exactly as before.
A solver is any object with two methods (`solver/stepping.py`):

```python
carry = solver.init_carry(problem, state)                 # whatever it remembers between steps
problem_seen, state, carry, min_toi = solver.step(problem, state, carry)
```

Everything a timestep needs *around* the solve -- the inertial target, Dirichlet targets,
host-side contact detection, velocity update, sinks -- lives in `stepping` and is shared.

| Solver | Select with | Runs on | Use it when | Limits |
|---|---|---|---|---|
| VBD | default (`solver.type: vbd`) | CPU or GPU | always works; the reference path | approaches the minimiser, does not reach it |
| [NeDO](#nedo-a-learned-iterative-solver) | `solver.type: nedo` + a checkpoint | CPU or GPU | trying the learned optimizer | no convergence guarantee; needs the `train` extra |
| [`newton_mk`](#newton-krylov-megakernel-experimental) | `solver.type: newton_mk` or `--solver newton_mk` | NVIDIA GPU only | steps converged to a tolerance, fast, with a step gradient | experimental; float64, cubic contact, a one-time CUDA build |

### Static equilibrium

`solve_static` returns the equilibrium of a problem under its load and Dirichlet data,
for any material model: a VBD warm start at a very large time step, then a Newton-CG
polish to the exact discrete minimiser.

```python
import diff_vbd as dv

result = dv.solve_static(problem)
result.position          # (V, 3) equilibrium positions
result.converged         # whether the certificate reached its target
result.gradient_ratio    # the certificate: about 1e-10 or below after a successful polish
result.reason            # "converged", "round-off floor", "line search failed", ...
```

The call does not raise when it stops short: check `converged` (or `gradient_ratio`)
instead of assuming convergence. The ratio is the largest free-vertex gradient over the
load scale, or, for a body held deformed by its Dirichlet data with no load, over the
elastic force scale (`force_scale`). It needs float64 and does not handle active contact
or rigid regions (`solver/static.py`).

### NeDO: a learned iterative solver

`solver/nedo/` implements the Neural Deformable Optimizer (Zhou, Zhou, Cao, Macklin, Chen).
It minimises the same incremental potential G(x) as VBD -- `variational_energy` -- but each
iteration is one global gradient and one small graph-network pass instead of a 3x3 Newton
solve per vertex:

```
g      = grad G(x)                                   # the only physics the network sees
d, l   = network(g, last 3 gradients, last 3 updates)    # direction per vertex, log-scale per body
s      = s * exp(l)
x      = DAT(x + s * d)                              # penetration-free truncation
```

```python
from diff_vbd.solver.nedo import NedoSolver
from diff_vbd.solver.nedo.checkpoint import load_network

solver = NedoSolver(load_network("assets/nedo/nedo.eqx"))
final_state, history = dv.simulate(problem, state, num_steps=100, solver=solver)
```

or `solver.type: nedo` in YAML -- see
[`examples/block_on_plane_nedo.yaml`](examples/block_on_plane_nedo.yaml).

**Contact is different under NeDO, deliberately.** The paper's choices are followed:

* the contact energy is the cubic penalty `kappa * max(d_hat - gap, 0)^3`
  (`contact.model: cubic`), which is finite under penetration -- the network is trained on
  it, and `NedoSolver` refuses a log-barrier problem. Its default stiffness is 100x the
  inertia stiffness at touching (`cubic_stiffness`): matched 1:1 it cannot hold up a
  resting body's weight;
* penetration-freedom comes from **Divide and Truncate** (`solver/contact/dat.py`): every
  nearby primitive pair gets a dividing plane, and each vertex's displacement is scaled back
  along its own ray so it stays on its side. The scale factor is *per vertex*, so one vertex
  pressed against an obstacle does not slow the rest of the mesh -- unlike VBD's sweep filter,
  which scales the whole mesh by one number;
* pairs are detected within a query radius `r_q` (default `3.5 * d_hat`) and re-detected
  mid-step whenever a vertex has moved `0.85 * r_q / 2` since the last detection.

Three things this implementation does that the paper does not specify or does not have:
analytic colliders (given a tangent half-space; the inside of a sphere is cut against the
ball), Dirichlet vertices (moved to their targets *through* the truncation, so a prescribed
vertex that would be pushed into contact lags its target), and the correction of the step
scale after truncation (multiplied by applied/proposed displacement). The learned step scale
is also bounded -- per iteration and overall -- and the update-history inputs are clipped,
because over a long rollout an unbounded scale does run away (a body in free fall has
nothing to solve, and its scale is walked down to rounding level). Rigid regions are not
supported.

**What to expect.** NeDO has no convergence guarantee: it is a network trained to reduce G,
and the only hard guarantees are the truncation and a check for non-finite output. A body
whose gradient is already at rounding level is left alone, so an equilibrium is a fixed
point. The carry (step scale and history) persists across timesteps, so a step is not a
function of position and velocity alone.

#### Measured results

`assets/nedo/nedo.eqx` is the shipped checkpoint: 105,028 parameters, 500,000 training
steps (about four hours on one RTX 4090), Adam at 3e-4 with cosine decay. Against VBD on
twelve held-out procedural scenes (150-1085 vertices, 20 timesteps each, float64, RTX
4090), as the factor by which one timestep's solve reduces the RMS gradient of G:

| iterations | NeDO residual | VBD residual | NeDO ms/step | VBD ms/step |
|-----------:|--------------:|-------------:|-------------:|------------:|
|          5 |        0.030  |       0.041  |          5.1 |        15.6 |
|         10 |        0.0025 |       0.0099 |          7.4 |        29.8 |
|         20 |        9.8e-5 |       2.5e-3 |         12.5 |        58.3 |
|         30 |        4.0e-6 |       6.8e-4 |         17.3 |        87.3 |

(geometric mean over scenes; no scene failed under either solver). Reproduce with
`python -m diff_vbd.solver.nedo.evaluate --checkpoint assets/nedo/nedo.eqx`.

What the average hides:

* **Soft, small problems belong to VBD.** Where VBD converges to rounding in a few
  sweeps, NeDO is orders of magnitude behind it at the same count (a 150-vertex block
  dropped on a plane, 5 iterations: 4.8e-4 against 3.8e-9), though still converging.
* **Stiff problems belong to NeDO, given enough iterations.** On a 25x3x3-node
  cantilever at 1 MPa and 60 Hz: 0.30 against 0.96 at 10 iterations, 0.029 against 0.90
  at 30.
* **At 5 iterations on the stiffest scenes NeDO can make a step worse.** Two cantilever
  scenes average a residual ratio just above 1 at that budget, with single steps as bad
  as 100x. Ten iterations is the practical minimum.
* A Muon-trained network (the paper's optimiser, same budget) was consistently a
  little worse here than Adam: 0.0062 at 10 iterations and 2.2e-5 at 30.
* The parameter count is 105,028 against the paper's 113,574; the architecture
  follows the paper's description, and the difference is unexplained.

#### Training

```bash
uv run python -m diff_vbd.solver.nedo.train --out runs/nedo --steps 500000
uv run python -m diff_vbd.solver.nedo.evaluate --checkpoint runs/nedo/latest.eqx
```

The command above uses the trainer's defaults (Muon, learning rate 1e-4, two templates per
scene kind, seed 0). The shipped checkpoint was trained with `--optimizer adam
--learning-rate 3e-4 --templates-per-kind 3 --seed 1`; a checkpoint's header records the
arguments of its run. `--resume CHECKPOINT` continues from the checkpoint's weights and
step count (learning-rate schedule and horizon curriculum included; `--steps` stays the
total); the optimizer's moments are not saved and start fresh.

Training is unsupervised, as in the paper: a pool of simulation instances each advance one
optimisation iteration per training step, and the loss is G after that one learned update.
No reference solver and no simulation data are involved. The scenes are procedural
tetrahedral bodies (`solver/nedo/scenes.py`): cantilevers, pulled and twisted bars, bodies
dropped on a plane or a sphere, and stacked bodies in mesh-mesh contact, with material,
density, timestep, gravity, friction and initial state re-drawn per instance. The paper
trains on garments; this package has no cloth. The log records, per training step, the
milliseconds spent issuing device calls, waiting for them, and building instances --
the loop is arranged to read from the device once per step, which is what its speed
depends on when the host is slow.

### Newton-Krylov megakernel (experimental)

`solver.type: newton_mk` selects a projected Newton-Krylov solver whose whole time step
runs as one CUDA kernel: contact detection, element and pair Hessian blocks, a two-level
preconditioned conjugate gradient (single precision inside a double-precision Newton
loop), Divide-and-Truncate and an energy line search. It is **experimental and opt-in**.
VBD remains the default, and nothing on the VBD path changes when this solver is not
selected.

```bash
# once, on the machine with the GPU (needs nvcc of the JAX plugin's CUDA major version)
python -m diff_vbd.solver.newton_mk.build            # --nvcc PATH  --out DIR  --arch sm_NN

diff-vbd --config examples/block_on_plane_newton_mk.yaml --precision float64
diff-vbd --config my_cubic_scene.yaml --solver newton_mk --precision float64   # override
```

```python
from diff_vbd.solver.newton_mk import NewtonMkOptions, NewtonMkSolver, differentiable_step

solver = NewtonMkSolver(NewtonMkOptions(coarse_rebuild_interval=2))
final_state, _ = simulate(problem, state, 100, solver=solver)
solver.last_report      # converged, passes, cg_iterations, residual, threshold, stalled, ...
```

**Build.** The libraries are compiled from `src/diff_vbd/solver/newton_mk/cuda/` into
`$DIFF_VBD_NEWTON_MK_BUILD` (default `~/.cache/diff_vbd/newton_mk/<source hash>`) together
with a `manifest.json` recording the source hash, compiler, flags, jaxlib version and the
SHA-256 of each library. The
build looks for an nvcc whose CUDA major version is the JAX plugin's (`$NVCC`, `PATH`,
`/usr/local/cuda*/bin`; `--nvcc` names one, which matters when several toolkits of that
major version are installed) and targets the least capable GPU `nvidia-smi` lists; on a
machine without the GPU, pass `--arch`. At load time a missing directory, a manifest
that does not match the sources or the running jaxlib, a library file that is not the one
the manifest records (an interrupted rebuild leaves no manifest at all), or a build for a
newer GPU than this machine's raises `NewtonMkLibraryError` with the build command in the
message. The libraries are native code loaded into the process: keep the build directory
writable by you alone. A directory or library that every user can write to, or that
belongs to another user, is refused.
`tools/newton_mk_gpu_check.sh` builds and runs the GPU tests in one command.

**Options** (`solver.newton_mk` in the YAML, or `NewtonMkOptions`). The defaults are the
settings the speed table was measured at (`benchmarks/newton_mk`).

| Option | Default | Meaning |
| --- | --- | --- |
| `query_radius_factor` | 1.5 | contact query radius in units of `contact.d_hat` |
| `near_separations`, `probe_separations` | 0.1 | the tight contact frame on analytic colliders |
| `gap_fraction` | 0.99 | share of a gap one update may close (DAT) |
| `initial_guess` | `previous` | or `adaptive` (the table used it on the bars) |
| `coarse_cells` | 1 | coarse grid cells per axis (table: 1 contact scenes, 4 drops, 16 bars) |
| `coarse_rebuild_interval` | 4 | rebuild the coarse inverse every Nth step (table: stack of ten 1, pile 2) |
| `single_precision_pcg` | true | PCG in single precision inside the kernel |
| `stop_ratio` | 1e-6 | stop when the free residual has fallen by this factor |
| `round_off_ratio` | 1e-8 | floor of the stop threshold, as a fraction of the start residual |
| `stall_passes` | 6 | leave the Newton loop after this many passes without progress (0: off) |
| `stop_absolute` | 0 | absolute floor of the stop test |
| `max_newton_passes`, `max_cg`, `forcing`, `max_backtracks` | 100, 300, 1e-3, 60 | budgets |
| `pair_capacity`, `pair_capacity_max` | 16384, 1048576 | mesh-pair buffer at the start, and the size it may grow to |
| `on_not_converged` | `raise` | or `accept`: keep the step and report its residual in `last_report` |

**Differentiable step.** `differentiable_step(solver, problem, state)` returns one
`jax.custom_vjp` function `x = step(mu, lam, previous_position, previous_velocity)`.
The forward pass is the solver; the backward pass is the implicit rule at the converged
state (one adjoint solve with the step's Hessian, one VJP of the residual).

```python
step = differentiable_step(solver, problem, state)
grad_mu = jax.grad(lambda mu: loss(step(mu, lam, state.position, state.velocity)))(mu)
```

- *Not differentiated:* the Newton and PCG iterations, the Divide-and-Truncate cut, the
  line search, the contact frame and the pair set. They are taken as found at the
  converged state and held fixed.
- *Trust tolerance:* the rule is exact only at a converged state. It is checked against
  finite differences at `stop_ratio` 1e-6 (relative error 2.4e-7 or better on the
  checked scenes; at 1e-4 it rises to as much as 7.8e-6), so `differentiable_step` refuses a solver
  with a looser stop ratio, and by default refuses any step whose final residual is above
  1e-6 of its start residual, whatever the solver reported: a step accepted through the
  stall exit, the round-off floor or `stop_absolute` can end above it. With
  `require_converged=False` it takes the step and the adjoint as they are, whatever
  `on_not_converged` says; `step.last.carry.report` holds the residual.
- *Eager only:* the forward pass runs on concrete values. Use it under `jax.grad` or
  `jax.vjp`, not inside `jit`, `vmap` or `scan`.

**Driving a boundary, and the forward derivative.** `solver.step(problem, state, carry,
prescribed_position=targets)` sets the Dirichlet targets of one step explicitly, `(V, 3)`,
in place of the boundary conditions' own expressions: a caller moves a boundary along a
trajectory it computes itself (`prescribed_velocity` defaults to the discrete one,
`(targets - state.position) / dt`).

`tangent_step` is the forward-mode counterpart of `differentiable_step`: the derivative of
the whole step along one input direction, at one linear solve per direction. It is the
cheap way round when the inputs are few and the outputs many, as in sensitivity analysis.

```python
from diff_vbd.solver.newton_mk import linearize_step

result = solver.step(problem, state, carry, prescribed_position=targets)
lin = linearize_step(solver, problem, state, result)       # assemble once
d = lin.tangent(d_mu=jnp.ones_like(problem.material.mu))   # one solve per direction
d.position, d.velocity, d.reaction                         # each (V, 3)
```

- *Directions:* `d_mu`, `d_lam`, `d_previous_position`, `d_previous_velocity`,
  `d_prescribed_position`, `d_prescribed_velocity`; any left out is zero. Feed a step's
  `(d.position, d.velocity)` to the next step as its previous-state directions to carry a
  sensitivity through a rollout.
- *`d.reaction`* is the derivative of the incremental potential's gradient at every vertex:
  on prescribed components, the derivative of the constraint reaction
  (`reaction_forces` with the inertial target), which is what a force measured at a driven
  boundary differentiates to.
- *Reference geometry:* `d_rest_positions` moves the undeformed mesh (rest shapes, volumes
  and, through them, the lumped masses): the first-order shape derivative of a step.
- *Second derivatives:* `lin.pull(directions, position_bar=..., direction_bars=...)` is reverse
  mode through the step *and* through forward tangents taken at it (`reaction_bar=...` adds a
  cotangent of the step's own constraint reaction, for scalars of the reaction itself). It returns cotangents of
  the previous state, the rest positions and each tangent's previous-state inputs, so a scalar
  built from sensitivities (a Fisher information of `d reaction / d material`, say) can be
  differentiated with respect to shape: forward over the few tangent directions, reverse over
  everything else, at one adjoint solve per tangent plus one for the state. Checked against
  finite differences of the whole computation to 1e-8.
- *Same operator as the adjoint* (`newton_mk/linearization.py`), so the two are transposes:
  the tests check `<w, dx> == <dL/dtheta, dtheta>` to 1e-10 with no finite difference, and
  the tangent against finite differences to 5e-8 or better.
- *Trust:* `linearize_step` refuses a step that is not resolved to 1e-6 of the larger of its
  start residual and the residual at its first iterate (`resolved_ratio`,
  `resolved_absolute`). The second reference matters: a step that starts at equilibrium and
  is driven only by its boundary has a start residual of round-off, so the adjoint's test
  (and the solver's own relative stop test) has nothing to measure against. Such steps
  should be stopped on `stop_absolute`.

**Materials.** Every `material.model` runs. The default stable Neo-Hookean keeps its own
code path in the kernels. The other laws share one: per tet, the kernel evaluates the
law's second Piola-Kirchhoff stress and material tangent (in closed form from the
invariants for the polynomial family, Gent and St. Venant-Kirchhoff; from the eigenvalues
of `C - I` with divided differences for Ogden) and builds the gradient and Hessian rows
from them, with the model constants `constitutive.model_constants` gives the JAX energy.
The kernels agree with `jax.grad` and `jax.hessian` of the JAX energy to rounding (Ogden's
Hessian to 3e-11 of its largest entry). The general path costs more than the default: on
the benchmark scenes (RTX 4090, 2026-12-11) the whole step is up to 0.8 ms slower below
10K vertices for Mooney-Rivlin and Gent (2.5 ms for Ogden), 15 to 19% slower on the 37K
bar and the 64K drop (Ogden 44 to 46%) and 11% slower on the 280K bar (Ogden 28%), at
iteration counts within 6% of the default law's.

**Limits.**

- `contact.model: cubic` only; float64 only. The loader rejects anything else before a
  library is loaded.
- The step gradient is taken in `mu`, `lam` and the previous state. A law's own
  coefficients (`c10`, `limit`, `moduli`, ...) are not differentiated through the solver,
  and they are read once, when the solver's carry is made.
- Rigid regions are not supported; a problem that has them is refused.
- An NVIDIA GPU is required: contact detection runs in the kernel (no CPU detector).
  The start state must be free of penetration.
- The problem a step returns (what the exporters see) carries the mesh pairs of the
  kernel's last detection, near the end of the step, not those of the step's start.
- A step is not repeatable to the last bit: the kernel adds element and pair contributions
  with floating-point atomics, in the order the threads arrive. Two runs from the same
  state agree to about 1e-8 in position and can differ by one Newton pass or a few CG
  iterations, and so by about a millisecond.
- A step that finds more mesh pairs than the buffer holds is run again with a buffer of
  twice the count found; the kernel binding is compiled again for the new size, so the
  first such step is slow. Past `pair_capacity_max` the step raises.
- The line search compares energies and cannot resolve a decrease below their rounding
  (free residual about 1e-9 to 5e-9 on the test scenes). A step that sits on that floor
  (`stall_passes` passes in a row without progress whose step left the energy unchanged
  to rounding) leaves through the stall exit and is reported with `stalled=True`; it counts as
  converged only if its residual is within `stop_ratio` of the step's start residual or
  every stalled pass had a sound Newton direction.
- Run-to-run results differ at round-off (atomic sums in the kernel); on scenes with
  several stationary points (a stack of ten blocks) rollouts can therefore diverge
  visibly while each step still converges.

**Choosing the per-scene settings.** Three options have no single best value; the speed
table tuned them per scene, and these are the measurements to go by.

- `coarse_rebuild_interval`: ms per step when rebuilding every step / every 2nd / every
  4th: stack of three 8.4 / 7.7 / 7.6, stack of ten 22.9 / 24.1 / 27.4, pile of twenty
  16.8 / 14.9 / 15.8, bowl 3.0 / 2.7 / 2.6. Start from 4; lower it when many bodies
  change contact from step to step (the sign is `last_report.cg_iterations` climbing on
  the steps without a rebuild).
- `coarse_cells`: 1 for small compact bodies (cubes of 64 to 125 vertices each), 4 for one
  cube of 1K to 64K vertices, 16 for an 8:1 bar of 5K to 280K. More cells for larger or
  more slender bodies; too few shows as many CG iterations per Newton pass, too many as a
  slow rebuild.
- `initial_guess`: `previous` where contact changes during the step (stacks, pile, bowl,
  drops), `adaptive` where it does not (the bars).

**Open items.**

- `coarse_cells`, `coarse_rebuild_interval` and `initial_guess` were chosen per scene in
  the speed table; no single default is best. The stack of ten is fastest only with the
  coarse inverse rebuilt every step, and its gradient is not covered by finite differences.
- The backward pass has not been timed or optimised.
- The coarse rebuild runs outside the kernel (2.3 to 4.8 ms when it runs on the contact
  scenes); handing it over from the previous step did not work.
- The kernel measures its stop threshold in two gradient-only evaluations before the
  first pass (0.4 to 1.8 ms on scenes up to 64K vertices, 6 ms at 280K). With the
  previous-state guess and no moving boundary condition the first of them repeats the
  gradient the first pass computes; that reuse has not been done. Outside the kernel 2 to
  4 ms a step remain on scenes up to 64K (three compiled calls, one read-back, and the
  coarse rebuild on the steps that have one).
- Why the barrier between the narrow phase and the tet rows speeds the kernel up is not
  established; the layout costs the double-precision kernel 0.4 to 0.8 ms on small scenes.

**Tests.** `tests/test_newton_mk_config.py` runs anywhere. `tests/test_newton_mk.py`
(marker `cuda`) needs a GPU and the built libraries and is skipped otherwise, so the
ordinary test run does not exercise the solver: run `tools/newton_mk_gpu_check.sh` on a
GPU machine after any change to it. It checks the converged step against a plain-JAX
reference (`newton_mk/reference.py`); the first Newton update against the linear system
assembled outside the kernel; a stack of ten cubes converging at every step; the
`custom_vjp` against the direct rule; finite differences on a small scene; the growth
of the pair buffer; and, for every constitutive law, the elastic kernel against
`jax.hessian` of the JAX energy, a contact step against the reference, and the gradient.

**Benchmark.** `python -m benchmarks.newton_mk.speed_table` (from the repository root, on
an idle GPU) times the solver on the ten scenes of the speed table at the settings each
was tuned to, and prints the recorded figures beside the new ones. It reports two times:
the kernel call alone, and the whole `solver.step`. The recorded figures cover the kernel
loop, detection and the coarse rebuild, but not the stop threshold's two residual
evaluations (the kernel now makes them itself) or reading the result back. On an RTX 4090
the whole step is between 1.8 ms below and 1.3 ms above the recorded figure on scenes up
to 64K vertices and 5.4 ms above at 280K (measured 2026-12-11: stack of three 6.6 ms a
step against 7.6 recorded, stack of ten 21.1 against 22.9, 280K bar 184.7 against 179.3).
`--model NAME` runs the same scenes with another constitutive law.

## Testing

```bash
uv sync --extra dev --extra train --extra viz
uv run pytest                          # the CPU suite
uv run pytest tests/test_materials.py  # one file
```

Most tests synthesize small meshes in temp directories. The validation suite
(`tests/test_validation.py`) reads the meshes under `assets/validation`, and the trained-NeDO
tests read `assets/nedo/nedo.eqx`; both ship with the repository, and those tests skip when
the files are absent. The whole suite takes over an hour on one machine;
`tests/test_validation.py` and `tests/test_contact.py` are most of that.

**CI.** Every pull request and every push to `main` runs the suite on CPU
(`.github/workflows/cpu-tests.yml`), one job per test file, in about 50 minutes. The
final job, `CPU tests`, is the check that `main` requires before a merge.

**GPU tests are not in CI.** The tests of the `newton_mk` solver (`tests/test_newton_mk.py`,
marker `cuda`) skip themselves without a CUDA device. After any change under
`src/diff_vbd/solver/newton_mk/`, run them on a GPU machine:

```bash
tools/newton_mk_gpu_check.sh           # builds the CUDA libraries, then runs the GPU tests
```

## Validation

`tests/test_validation.py` checks the solver against closed-form results, in three tiers that
fail for different reasons and are fixed in different places.

**Constitutive and reference verification** needs no mesh and always runs. The stable
Neo-Hookean energy is compared against its plain textbook statement — `solver/materials.py`
rearranges it to avoid cancellation near `F = I` and claims the result is algebraically
identical, which is checked rather than assumed (it agrees to ~4e-15, including at `det F < 0`).
The 4/3 and 5/6 parameter remapping is validated by asserting that the small-strain error
against linear elasticity falls at first order in strain — the *rate*, not a magnitude, which
is what distinguishes a correct remapping from a small constant offset.

**Mesh and kinematic verification** runs against the author-supplied asset. It checks the
mesh first — orientation, volume, clamp planarity, aspect ratios — then makes exact statements
about the discretisation: the classical patch test (`u = A x + b` must give every element
exactly `F = I + A`), rigid translation and rotation costing no energy, uniform scaling giving
`J = s³`, and lumped mass equalling `density × volume`.

**Analytical validation** compares a solved cantilever deflection to Timoshenko beam theory.
This one is `xfail(strict=True)`: the solver does not currently reach static equilibrium, so
it records the gap rather than confirming agreement. Strict means fixing convergence makes the
test XPASS and turn the suite red, forcing the marker off.

### Quadratic tetrahedra

Linear tetrahedra lock as the material approaches incompressible: at a Poisson ratio of 0.45
a bending bar with 3000 unknowns reaches 61% of its converged deflection, at 0.499 6%
(`validation/locking.py`, `tests/test_quadratic_tets.py`). A connectivity array with **ten
columns** selects quadratic (10-node) tetrahedra instead: the four corners, then a node on
each edge in the order 01, 12, 02, 03, 13, 23. On the same benchmark they reach 98.6% and
96.7%.

```python
from diff_vbd.setup.topology import quadratic_mesh

positions, tets = quadratic_mesh(positions, tets)      # a node at the midpoint of every edge
problem = assemble_problem(positions, tets, free_mask, ...)
```

- The element is *subparametric*: its rest geometry is the straight-edged tetrahedron of its
  corners (mid-edge rest nodes must sit at the corners' midpoints, and `assemble_problem`
  checks it), displacements are quadratic, and the energy density is integrated with a
  four-point rule. A derivative with respect to rest positions is therefore a derivative with
  respect to the corners.
- Masses are lumped by diagonal scaling (1/36 of an element on each corner, 4/27 on each
  mid-edge node); row sums would make the corner masses negative.
- `newton_mk` runs it natively: the megakernel has its own quadratic element
  (`elastic.cu`, `tet10_*`; a hundred 3 x 3 blocks an element into the same block-sparse
  matrix). The step's derivative, `tangent` and `pull` work unchanged, with the element
  blocks of the linearization taken from `jax.hessian` of the same energy. Checked against
  the plain-JAX reference step and against finite differences with the tolerances of the
  linear element's tests.
- Limits: stable Neo-Hookean only, no mesh contact (the surface of a quadratic mesh is not
  built), and only `newton_mk` (VBD and NeDO take linear tets).

### Meshes are authored, not generated

Validation geometry lives in [`assets/validation/`](assets/validation/): CAD surfaces under
`surfaces/`, boundary-condition selector volumes under `selectors/`, and the tetrahedral
`.msh` files the loader reads at the root. Surfaces are tetrahedralised with
[fTetWild](external/fTetWild/), vendored as a submodule, which writes the **Gmsh 2.2 binary**
the parser requires by default.

`REQUIRED_ASSETS` in [`validation/assets.py`](src/diff_vbd/validation/assets.py) is the
specification for each mesh — purpose, geometry, meshing, export — and is quoted verbatim into
the error message when one is missing, so the requirements cannot drift from the code that
consumes them. Tests that need geometry *skip* with that spec rather than substituting a
generated mesh.

The geometry is constrained because beam theory is only valid inside a three-sided envelope —
slenderness `L/h ≥ 20`, small deflection `δ/L < 5%`, and Poisson ratio below ~0.40 (linear
tets lock near incompressibility). Fixing one side by hand tends to break another:
`examples/beam.msh` is 100×20×20, slenderness **5**, so it is not usable as a beam-theory
case; thinning it to 100×5×5 at the same stiffness makes it sag **45%** of its length, which
is geometrically nonlinear. `BeamReference.violations` checks all three and reports which one
a case fails:

```python
from diff_vbd.validation import beam_reference
print(beam_reference(length=100., height=5., depth=5.,
                     mu=1.1772e7, lam=1.7658e7, density=1.04).describe())
# L/h=20.0, delta/L=2.01%, nu=0.300, shear=0.26% -> 2.0052 +-2%
```

## Repository layout

```
src/diff_vbd/        # the installable package
  config/            #   YAML config loading
  setup/             #   mesh & selector I/O, topology, boundary conditions
  problems/          #   ready-made problem builders (e.g. cantilever)
  solver/            #   materials, energies, contact, time stepping
    constitutive.py  #     the material models beyond stable Neo-Hookean
    static.py        #     static equilibrium: VBD warm start and Newton-CG polish
    stepping.py      #     solver-agnostic timestep scaffolding and the Solver interface
    vbd.py           #     Vertex Block Descent
    nedo/            #     Neural Deformable Optimizer: network, solver, training, evaluation
    newton_mk/       #     experimental Newton-Krylov megakernel: CUDA sources, build, solver, gradient
    contact/         #     barrier / cubic energies, friction, detection, CCD, DAT truncation
  export/            #   NPZ archives, and streaming XDMF/HDF5 for ParaView
  validation/        #   closed-form references, mesh QA, asset loading
  cli.py             #   `diff-vbd` command-line runner
  runtime_config.py  #   JAX/XLA backend configuration
examples/            # example YAML configs
assets/validation/   # author-supplied validation meshes (Gmsh 2.2 binary)
assets/nedo/         # trained NeDO checkpoint
tests/               # unit tests
benchmarks/          # speed table of the experimental newton_mk solver
tools/               # newton_mk_gpu_check.sh: build the CUDA libraries and run the GPU tests
.github/workflows/   # CI: the CPU test suite on every pull request
```
