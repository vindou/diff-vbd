# Experiment suite: infrastructure

Code for the suite designed in [`../experiment-suite.md`](../experiment-suite.md). It holds stage 0 of that plan (the benchmark, the measurement driver, the reference solver, the job runner and the collector) and stage 1 (classical baselines, oracles, safeguards and probes, none of which train anything). The trained variants of stage 2 are not here.

Nothing in `src/diff_vbd` was changed and nothing there imports this code.

## Layout

| File | What it is | Runs where |
|---|---|---|
| `bench.py` | The benchmark: 53 scene specs in four tiers, each rebuilt deterministically from its spec | host |
| `methods.py` | Update rules for the trace driver: `NedoMethod`, and the projected Newton-CG reference solver | host |
| `classical.py` | Classical solvers behind the same interface: block Jacobi, Barzilai-Borwein, nonlinear CG, L-BFGS, Anderson, Chebyshev (E1) | host |
| `oracles.py` | Wrappers around NeDO: oracles for step length, quasi-Newton span, affine correction and curvature (O1, O2, O3, O6), and energy-check safeguards (E4) | host |
| `probes.py` | The cost profile (E7) and the mean-flow bound (O5) | host |
| `trace.py` | One timestep of any method with a row of measurements per iteration; the `forced` and `free` protocols | host |
| `reference.py` | Reference trajectories: generate, store, load, verify | host |
| `cli.py` | Remote entry point: `scenes`, `reference`, `trace`, `parity`, `profile`, `meanflow` | host |
| `collect.py` | Suite output to tables (NumPy and JSON only) | anywhere |
| `manifest.py` | The experiments, the chains they run in, the hosts, where existing checkpoints live | laptop |
| `run.py` | Preflight, sync, launch, chain, status, fetch | laptop |

"Host" means a linbox GPU machine. The laptop only runs `run.py` and `collect.py`, which are light.

## Running an experiment

```bash
python research/suite/run.py list                  # what the manifest defines
python research/suite/run.py preflight             # GPU memory and disk on each host
python research/suite/run.py launch smoke --wait   # sync, start, wait, fetch
python research/suite/run.py status calibration    # what is running; tail of the log
python research/suite/run.py fetch calibration     # results into research/results/calibration
.venv/bin/python -m research.suite.collect research/results/calibration
```

`launch` copies the working tree to `~/diff-vbd-suite` on the host (separate from `~/diff-vbd-nedo`), makes sure the environment exists, and starts the job detached. Results go to `~/nedo-runs/suite/<name>/` and the log to `~/nedo-runs/suite/<name>.log`, which ends with `SUITE_EXIT <status>`.

The GPUs are shared. `launch` refuses to start if the GPU has under 6 GB free or the disk under 20 GB, and it gives JAX 80% of the memory that is free at that moment instead of JAX's default share of the whole card.

To add an experiment, add an entry to `EXPERIMENTS` in `manifest.py`.

## Stage 1

Two chains run all of stage 1, one per host, each experiment after the previous one:

```bash
python research/suite/run.py chain stage1-linbox01   # references (T1, T4), E1 on T1, oracles, O4, O7, E4, O5, E3
python research/suite/run.py chain stage1-linbox03   # references (all tiers), E7, E5, E2, E1 on T3, E6
```

A chain keeps going if a link fails; each experiment has its own log and exit status. A trace is resumable, so relaunching an experiment continues where it stopped.

| Experiment | Design item | What it runs |
|---|---|---|
| `e1-t1`, `e1-t3` | E1 kill test | NeDO and every classical method from the same recorded states |
| `e2-anatomy` | E2, E6 sweeps | The shipped checkpoint on every tier with a line scan per iteration |
| `e3-safe` | E3 | Free rollouts over budget × time step for NeDO, VBD and two classical methods |
| `e4-safeguard`, `e4-free` | E4 | Energy-check wrappers, same-state and in free rollouts |
| `e5-scaling` | E5 | Iterations to tolerance on the T2 size ladders |
| `e6-drift` | E6 | 500-step rollouts |
| `e7-profile` | E7 | Time per component; the GE weights |
| `oracles` | O1, O2, O3, O6 | Wrappers that use Hessian-vector products to bound a proposal's gain |
| `o4-guess` | O4 | Initial guesses, including ones a fraction of the way to the reference solution |
| `o7-anchor` | O7 | The two truncation anchor rules |
| `o5-meanflow` | O5 | The mean-flow bound |

Summarise with measured costs and per-scene tables:

```bash
python research/suite/run.py fetch e7-profile
python research/suite/run.py fetch e1-t1
.venv/bin/python -m research.suite.collect research/results/e1-t1 --profile research/results/e7-profile --per-scene
```

Method names for `trace --methods` are listed in the docstring of `cli.py`. Driver options: `--reanchor travel always`, `--guess ...`, `--dt ...` (free protocol, generated scenes only), `--stop-ratio`.

Not built from the design: the tiny coefficient network of O2, the eigenmode subspaces of O3, the curvature-exponent fit of O6, and the third variant of O7 (removing gradient components that point into active contact planes).

## What a trace records

`trace` writes two files.

- `steps.jsonl`, one row per timestep: gradient RMS and energy at the previous position (`*_start`), at the shared initial guess (`*_guess`, the baseline the summaries divide by) and at the end; the contact-aware residual at the guess and at the end (`free_*`); the reference's minimum energy for that step (forced protocol); re-detections, seconds, and a `failure` row if the rollout stopped.
- `iterations.jsonl`, one row per iteration (methods only; VBD is a black box): the fields in `trace.ROW_FIELDS`. These include the inner product of the gradient with the proposed and the applied update, the share of vertices for which each is not a descent direction, energy before and after, truncation statistics, NeDO's scale, and evaluation counts.

**The residual is contact-aware.** On a hard impact the cubic penalty is too soft to stop a vertex before the truncation floor, so vertices end up resting on the floor and the timestep is in effect a constrained minimisation: the plain gradient cannot vanish there, for any solver. The residual the suite reports (`free_*`) therefore leaves out contact reactions: the normal component of the gradient at a vertex resting on an analytic collider, and the whole gradient of a vertex blocked by a mesh pair (`trace.contact_frame`). The plain gradient RMS is still recorded.

Measurement level 0 records what the production solver would; level 1 (default) adds energies, the after-gradient and the descent quantities; level 2 adds a line scan along the applied update.

## The two protocols

- **Forced.** Every timestep starts from the reference trajectory's state and the solver's own result is discarded. All methods solve identical problems. NeDO's carry (scale and history) still persists from step to step, so it is warm after the first few steps. Use `collect --skip-steps N` to leave the warm-up out.
- **Free.** The solver rolls its own trajectory. For stability questions.

## Adding a method

A method supplies one iteration's proposal; the driver does the rest identically for every method.

```python
class MyMethod:
    name = "mine"
    def init(self, problem, state): ...                          # host side -> mstate
    def propose(self, params, problem, x, g, mstate, env): ...   # -> update, mstate, counts
    def commit(self, mstate, g, proposed, applied, env): ...     # -> mstate
    def diagnostics(self, mstate): ...                           # -> (2,) array
```

`env` provides `energy(x)`, `gradient(x)`, `hvp(x, v)`, `locked`, the detected `problem`, and the contact frame. `counts` is what the proposal cost beyond the driver's one gradient: gradient, energy, Hessian-vector, network and block evaluations (a block is one pass of per-vertex Hessian assembly and solves). An optional `begin_step(mstate)` runs at the start of each timestep; the classical methods use it to clear their memory. Register a new method in `classical.build` or `oracles.build`.

## Lagged, two-level and learned-coefficient methods

Added after stage 1; results are in `research/architecture-review.md`, sections 7 and 8.

- `pncg-lag`, `bb-lag`: nonlinear CG and Barzilai-Borwein with the block-Jacobi inverse built once per timestep.
- `pncg-lag-cN`, `bb-lag-cN`: the same with a coarse-grid Newton step added, on a grid of `N` cells along each body's longest side (`coarse.py`). The coarse Hessian is built with one Hessian-vector product per coarse unknown and charged that way.
- `lc:LABEL=PARAMS.npz`, `lc-cN:LABEL=PARAMS.npz`: learned coefficients on that iteration (`learned.py`). `LABEL` must not contain `@`.
- Training them: `cli reference --tiers TR` (training scenes), then `cli train-lc --reference DIR --out DIR --cells N`. Trained parameters from the first run are kept in `research/results/lc-train` and `lc-train-c2`.
- `run.py after RUNNING NAME...` queues experiments behind one already running on the same host.
- `cli flowgate --modes smooth frozen live --cells N...`: the mean-flow bound with truncation in the flow and after a coarse step (`probes.flowgate`); `adhoc_flowgate.py DIR...` tabulates it. Result: review section 9.

## Checks that guard the measurements

- `launch parity` runs `NedoMethod` through the trace driver beside the production `NedoSolver.step` and fails if positions or scales differ by more than 1e-9 relative. Rerun it whenever `solver/nedo/solver.py` changes, because `NedoMethod.commit` restates part of it.
- The reference solver is a projected Newton method: it removes the normal gradient component at vertices resting on an analytic collider, holds vertices blocked by a mesh pair, clips each step to the room the truncation grants, and re-anchors the truncation every iteration. `cli reference` prints the worst contact-aware residual per scene; anything above about 1e-6 means that reference should not be trusted.
- A reference stores a fingerprint of its mesh and starting state; loading it for a different scene is an error.
- A scene that starts inside an analytic collider is recorded as invalid and skipped, not solved.

## Known limits

- Gradient-evaluation equivalents use placeholder weights (`GE_WEIGHTS`) unless `collect` is given `--profile`. Measured weights are JAX-on-GPU timings of this testbed, not CUDA costs.
- VBD is a black box to the driver: it starts from its own initial guess, and it has per-step numbers only, so it is absent from the iterations-to-tolerance and scaling tables.
- For a vertex blocked by a mesh pair the contact-aware residual drops the whole gradient, tangential part included, because a pair has no single normal.
- `--dt` cannot change a T1 scene; the free-rollout experiments use generated scenes.
- There is no stiffness-contrast scene: the package has one material for the whole mesh.
- The unstructured-mesh scene (`examples/beam.msh`) is not in the benchmark yet.
- The collector writes tables only, no plots.
- The coarse grid's weights are stored dense (coarse nodes by vertices) and its set-up differentiates in chunks of 32 products; the 20-body pile with 2 cells a body does not fit in 7 GB.
- `bb-lag-cN` and `lc-cN` have no safeguard and can produce non-finite positions (seen at Poisson ratio 0.499 with contact).
- `collect` has no table for iterations or cost to a tolerance that sets the coarse set-up aside; the numbers in the review's sections 7 and 8 came from two unpolished scripts kept beside it: `adhoc_reach.py THRESHOLDS DIR...` (iterations and cost to a residual ratio, with the cost without coarse set-up in brackets) and `adhoc_geo.py TIER METHODS DIR...` (geometric-mean ratio and cost per budget). Give `adhoc_geo.py` each method from one directory only, or its costs are added twice.
