"""The experiments ``run.py`` knows how to launch.

Each entry is the arguments of one ``research.suite.cli`` invocation plus where it runs.
``{runs}`` expands to the remote results root (``~/nedo-runs/suite``) and ``{name}`` to
the experiment's own name; ``--out {runs}/{name}`` is appended unless ``out`` is False.

``needs`` lists files that must exist on the host first; ``run.py stage`` copies
checkpoints between hosts.
"""

HOSTS = {
    "linbox01": "chang940@linbox01",
    "linbox03": "linbox03",
}

REMOTE_TREE = "~/diff-vbd-suite"
REMOTE_RUNS = "~/nedo-runs/suite"

#: Trained runs that already exist, by the host they live on.
CHECKPOINT_RUNS = {
    "adam3e4_seed1": ("linbox01", "~/nedo-runs/adam3e4_seed1"),
    "paper_seed1": ("linbox01", "~/nedo-runs/paper_seed1"),
    "adam_seed0": ("linbox03", "~/nedo-runs/adam_seed0"),
    "paper_seed0": ("linbox03", "~/nedo-runs/paper_seed0"),
}

CALIBRATION_STEPS = (50_000, 100_000, 150_000, 250_000, 500_000)


def _checkpoint(run: str, step: int) -> str:
    return f"{{runs}}/checkpoints/{run}/step_{step:07d}.eqx"


SHIPPED = "nedo:shipped=assets/nedo/nedo.eqx"
CLASSICAL = (
    "jacobi bb ncg pncg lbfgs3 lbfgs10 plbfgs3 plbfgs10 anderson3 cheb:0.9 cheb:0.95 cheb:0.99 "
    "vbd vbd-cheb:0.9 vbd-cheb:0.95 newton"
)
T1_SCENES = " ".join(
    f"T1-{kind}-{index}"
    for kind in ("cantilever", "twisted_bar", "pulled_bar", "drop_on_plane", "drop_on_sphere", "stacked_bodies")
    for index in (0, 1)
    if (kind, index) != ("drop_on_sphere", 1)  # starts inside its collider
)


#: Scenes whose time step can be overridden (T1 instances are drawn whole and cannot).
FREE_SCENES = "T2-cantilever-k4 T2-twist-k4 T2-drop-n10 T3-cantilever-poisson0.49 T3-drop-poisson0.49 T4-stack3 T4-bowl"


def _wrapped(*wrappers: str) -> str:
    return " ".join(f"{wrapper}@{SHIPPED}" for wrapper in wrappers)


#: Stage 1 in the order it should run on each host; ``run.py chain`` takes these lists.
CHAINS = {
    "stage1-linbox01": [
        "reference-t1", "e1-t1", "oracles", "o4-guess", "o7-anchor", "e4-safeguard", "o5-meanflow", "e3-safe", "e4-free",
    ],
    "stage1-linbox03": ["reference", "e7-profile", "e5-scaling", "e2-anatomy", "e1-t3", "e6-drift"],
    "o3-coarse": ["o3-coarse-bars", "o3-coarse-drops", "o3-affine"],
    "step1-linbox03": ["s1-bars", "s1-drops", "s1-t3"],
}

#: Stage 2 trainings (``run.py train``): arguments of ``diff_vbd.solver.nedo.train``. All
#: use the shipped setting and its 500K-step schedule, so the 250K checkpoint compares
#: with the 250K checkpoints of the calibration.
_SHIPPED_TRAINING = "--optimizer adam --learning-rate 3e-4 --templates-per-kind 3 --steps 500000"
TRAINING_HOST = "linbox01"
TRAININGS = {
    "v0-w96-seed0": f"{_SHIPPED_TRAINING} --width 96 --seed 0",
    "v1-w48-seed0": f"{_SHIPPED_TRAINING} --width 48 --seed 0",
    "v1-w48-seed1": f"{_SHIPPED_TRAINING} --width 48 --seed 1",
    "v1-w32-seed0": f"{_SHIPPED_TRAINING} --width 32 --seed 0",
    "v1-w32-seed1": f"{_SHIPPED_TRAINING} --width 32 --seed 1",
}

EXPERIMENTS = {
    # ---- stage 0 ---------------------------------------------------------------------
    "smoke": dict(
        host="linbox01",
        command="trace",
        args="--scenes T1-cantilever-0 T1-drop_on_plane-0 --methods nedo:shipped=assets/nedo/nedo.eqx vbd "
        "--budgets 5 10 --steps 3 --reference {runs}/reference-smoke",
        about="End-to-end check: two scenes, two methods, three steps.",
    ),
    "reference-smoke": dict(
        host="linbox01",
        command="reference",
        args="--scenes T1-cantilever-0 T1-drop_on_plane-0 --steps 3",
        about="References for the smoke test.",
    ),
    "parity": dict(
        host="linbox01",
        command="parity",
        args="--tiers T1 --checkpoint assets/nedo/nedo.eqx",
        out=False,
        about="The trace driver must reproduce NedoSolver.step.",
    ),
    "limits": dict(
        host="linbox03",
        command="scenes",
        args="--tiers T1 T2 T3 T4 --include-optional --build",
        about="C3: build every scene, including the optional large ones; record sizes and failures.",
    ),
    "reference": dict(
        host="linbox03",
        command="reference",
        args="--tiers T1 T2 T3 T4 --overwrite",
        about="I1: reference trajectories for the whole benchmark (optional scenes excluded).",
    ),
    "reference-t1": dict(
        host="linbox01",
        command="reference",
        args="--tiers T1 T4 --overwrite",
        out="{runs}/reference",
        about="I1 on the second host: the in-distribution and contact tiers.",
    ),
    "calibration": dict(
        host="linbox01",
        command="trace",
        args="--tiers T1 --budgets 5 10 20 30 --reference {runs}/reference --methods vbd "
        + " ".join(
            f"nedo:{run}@{step // 1000}k={_checkpoint(run, step)}"
            for run in CHECKPOINT_RUNS
            for step in CALIBRATION_STEPS
        ),
        needs=[_checkpoint(run, step) for run in CHECKPOINT_RUNS for step in CALIBRATION_STEPS],
        about="C1 and C2: every existing run at five training lengths, plus VBD, on T1.",
    ),
    # ---- stage 1: gates -----------------------------------------------------------------
    "e1-t1": dict(
        host="linbox01",
        command="trace",
        args=f"--tiers T1 --budgets 5 10 20 30 50 --reference {{runs}}/reference --methods {SHIPPED} {CLASSICAL}",
        about="E1, kill test: classical baselines against NeDO from the same states, in distribution.",
    ),
    "e1-t3": dict(
        host="linbox03",
        command="trace",
        args=f"--tiers T3 --steps 20 --budgets 10 30 --reference {{runs}}/reference --methods {SHIPPED} {CLASSICAL}",
        about="E1 out of distribution: the same methods on the one-factor sweeps.",
    ),
    "e2-anatomy": dict(
        host="linbox03",
        command="trace",
        args=f"--tiers T1 T2 T3 T4 --steps 40 --level 2 --budgets 5 10 20 30 --reference {{runs}}/reference --methods {SHIPPED}",
        about="E2 and E6 sweeps: every NeDO iteration on every tier, with the line scan.",
    ),
    "e3-safe": dict(
        host="linbox01",
        command="trace",
        args=f"--scenes {FREE_SCENES} --protocol free --level 0 --steps 100 --budgets 3 5 10 20 "
        f"--dt {1 / 30:.8f} {1 / 60:.8f} {1 / 120:.8f} {1 / 300:.8f} --methods {SHIPPED} vbd pncg plbfgs10",
        about="E3: free rollouts over budget and time step; which settings are safe.",
    ),
    "e4-safeguard": dict(
        host="linbox01",
        command="trace",
        args=f"--tiers T1 --budgets 5 10 20 30 --reference {{runs}}/reference --methods {SHIPPED} "
        + _wrapped("safe-halve1", "safe-halve2", "safe-halve4", "safe-jacobi1", "safe-jacobi2", "safe-jacobi4"),
        about="E4: an energy check around the shipped checkpoint; what it costs per iteration.",
    ),
    "e4-free": dict(
        host="linbox01",
        command="trace",
        args=f"--scenes {FREE_SCENES} --protocol free --level 0 --steps 100 --budgets 3 5 10 "
        f"--dt {1 / 30:.8f} {1 / 60:.8f} --methods " + _wrapped("safe-halve1", "safe-jacobi1"),
        about="E4: whether the safeguard widens the safe range (compare with e3-safe).",
    ),
    "e5-scaling": dict(
        host="linbox03",
        command="trace",
        args=f"--tiers T2 --steps 6 --budgets 300 --stop-ratio 5e-5 --reference {{runs}}/reference "
        f"--methods {SHIPPED} jacobi bb pncg plbfgs10 anderson3 cheb:0.95 newton",
        about="E5: iterations to tolerance against mesh size, up to 64K vertices.",
    ),
    "e6-drift": dict(
        host="linbox03",
        command="trace",
        args=f"--scenes T3-long-freefall T3-long-rest T3-long-cantilever --budgets 10 --reference {{runs}}/reference "
        f"--methods {SHIPPED} vbd",
        about="E6: 500-step rollouts; does NeDO's carried scale drift.",
    ),
    "e7-profile": dict(
        host="linbox03",
        command="profile",
        args="--scenes T2-drop-n20 T2-cantilever-k16 T2-drop-n40 --checkpoint assets/nedo/nedo.eqx",
        about="E7: time per component; the GE weights for every cost column.",
    ),
    # ---- stage 1: oracles -----------------------------------------------------------------
    "oracles": dict(
        host="linbox01",
        command="trace",
        args=f"--tiers T1 --budgets 5 10 20 --reference {{runs}}/reference --methods {SHIPPED} pncg "
        + _wrapped("oracle-ls", "oracle-qn", "oracle-qn+", "oracle-affine", "swap-jlen", "swap-nlen"),
        about="O1, O2, O3, O6: step length, quasi-Newton span, affine correction, curvature swap.",
    ),
    "o4-guess": dict(
        host="linbox01",
        command="trace",
        args=f"--tiers T1 --budgets 5 10 20 --reference {{runs}}/reference --methods {SHIPPED} "
        "--guess adaptive previous velocity acceleration inertial oracle:0.3 oracle:0.1 oracle:0.01",
        about="O4: how much a better initial guess is worth.",
    ),
    "o7-anchor": dict(
        host="linbox01",
        command="trace",
        args=f"--tiers T1 T4 --budgets 5 10 20 30 --reference {{runs}}/reference --methods {SHIPPED} pncg "
        "--reanchor travel always",
        about="O7: truncating the accumulated displacement against truncating only the current update.",
    ),
    "o5-meanflow": dict(
        host="linbox01",
        command="meanflow",
        args="--tiers T1 --reference {runs}/reference",
        about="O5: the stride a k-ring-local map can represent, and what it would buy.",
    ),
    # ---- stage 2 ------------------------------------------------------------------------------
    "v1-screen": dict(
        host="linbox01",
        command="trace",
        args=f"--tiers T1 T4 --budgets 5 10 20 30 --reference {{runs}}/reference --methods {SHIPPED} pncg ncg "
        f"nedo:w96-s1-250k={_checkpoint('adam3e4_seed1', 250_000)} "
        + " ".join(
            f"nedo:{name.split('-', 1)[1]}-250k={{runs}}/stage2/{name}/step_0250000.eqx" for name in TRAININGS
        ),
        needs=[f"{{runs}}/stage2/{name}/step_0250000.eqx" for name in TRAININGS]
        + [_checkpoint("adam3e4_seed1", 250_000)],
        about="V0/V1 screen: widths 96, 48 and 32 at their 250K checkpoints, on T1 and T4.",
    ),
    "e1-lagged": dict(
        host="linbox01",
        command="trace",
        args="--tiers T1 T4 --budgets 5 10 20 30 50 --reference {runs}/reference --methods pncg-lag pncg ncg",
        about="E1 addendum: preconditioned CG with the preconditioner built once per timestep.",
    ),
    "e5-lagged": dict(
        host="linbox03",
        command="trace",
        args="--tiers T2 --steps 6 --budgets 300 --stop-ratio 5e-5 --reference {runs}/reference --methods pncg-lag",
        about="E5 addendum: lagged preconditioned CG on the mesh-size ladder (compare with e5-scaling).",
    ),
    "e1-t3-lagged": dict(
        host="linbox03",
        command="trace",
        args="--tiers T3 --steps 20 --budgets 10 30 --reference {runs}/reference --methods pncg-lag",
        about="E1 addendum: lagged preconditioned CG out of distribution (compare with e1-t3).",
    ),
    # ---- step 1: lagged two-level classical methods ----------------------------------------------
    "s1-bars": dict(
        host="linbox03",
        command="trace",
        args="--scenes " + " ".join(f"T2-{kind}-k{k}" for kind in ("cantilever", "twist") for k in (4, 8, 16))
        + " --steps 6 --budgets 300 --stop-ratio 5e-5 --reference {runs}/reference --methods "
        "bb-lag pncg-lag-c4 pncg-lag-c8 pncg-lag-c16 bb-lag-c8 bb-lag-c16",
        about="Step 1: lagged CG and BB with a coarse grid built once per timestep, bar ladders.",
    ),
    "s1-drops": dict(
        host="linbox03",
        command="trace",
        args="--scenes T2-drop-n10 T2-drop-n20 T2-drop-n40 --steps 6 --budgets 300 --stop-ratio 5e-5 "
        "--reference {runs}/reference --methods bb-lag pncg-lag-c2 pncg-lag-c4 bb-lag-c4",
        about="Step 1: the same on the drop ladder.",
    ),
    "s1-t3": dict(
        host="linbox03",
        command="trace",
        args="--tiers T3 --steps 20 --budgets 10 30 --reference {runs}/reference --methods bb-lag pncg-lag-c4 bb-lag-c4",
        about="Step 1: out of distribution.",
    ),
    "s1-small": dict(
        host="linbox01",
        command="trace",
        args="--tiers T1 T4 --budgets 5 10 20 30 50 --reference {runs}/reference --methods bb-lag pncg-lag-c2 bb-lag-c2",
        about="Step 1: small and contact-rich scenes, where the setup has to pay for itself quickly.",
    ),
    "s1-t4": dict(
        host="linbox03",
        command="trace",
        args="--tiers T4 --budgets 10 20 30 50 --reference {runs}/reference "
             "--methods pncg-lag-c1 bb-lag-c1 pncg-lag-c2 bb-lag-c2",
        about="Step 1: contact-rich scenes with the smallest grids (c1 is 24 unknowns a body), "
              "since on these small bodies c2 is most of the degrees of freedom.",
    ),
    # ---- step 2: learned coefficients -----------------------------------------------------------
    "reference-tr": dict(
        host="linbox01",
        command="reference",
        args="--tiers TR",
        out="{runs}/reference",
        about="Step 2: references for the training scenes (tier TR).",
    ),
    "lc-train": dict(
        host="linbox01",
        command="train-lc",
        args="--reference {runs}/reference --cells 0 --steps 4000",
        about="Step 2: learned coefficients on the lagged block-Jacobi iteration.",
    ),
    "lc-train-c2": dict(
        host="linbox01",
        command="train-lc",
        args="--reference {runs}/reference --cells 2 --steps 4000",
        about="Step 2: the same with a 2-cell coarse grid in the basis.",
    ),
    "lc-eval": dict(
        host="linbox01",
        command="trace",
        args="--tiers T1 T4 T3 --budgets 5 10 20 30 --reference {runs}/reference "
             "--methods bb-lag lc:v0={runs}/lc-train/latest.npz",
        about="Step 2: learned coefficients against the step length they start from.",
    ),
    "lc-eval-c2": dict(
        host="linbox01",
        command="trace",
        args="--tiers T1 T3 --budgets 5 10 20 30 --reference {runs}/reference "
             "--methods bb-lag-c2 pncg-lag-c2 lc-c2:v0={runs}/lc-train-c2/latest.npz",
        about="Step 2: the same with the 2-cell coarse grid.",
    ),
    "lc-eval-t4": dict(
        host="linbox01",
        command="trace",
        args="--tiers T4 --budgets 5 10 20 30 50 --reference {runs}/reference "
             "--methods bb-lag lc:v0={runs}/lc-train/latest.npz",
        about="Step 2: learned coefficients without a coarse grid on the contact-rich scenes.",
    ),
    "lc-eval-c2-t4": dict(
        host="linbox01",
        command="trace",
        args="--scenes T4-stack3 T4-stack10 T4-bowl --budgets 10 20 30 50 --reference {runs}/reference "
             "--methods lc-c2:v0={runs}/lc-train-c2/latest.npz",
        about="Step 2: coarse-grid coefficients on the contact-rich scenes that fit in memory.",
    ),
    "lc-eval-t3t4": dict(
        host="linbox03",
        command="trace",
        args="--tiers T3 T4 --budgets 5 10 20 30 --reference {runs}/reference "
             "--methods bb-lag lc:v0={runs}/lc-train/latest.npz "
             "bb-lag-c2 pncg-lag-c2 lc-c2:v0={runs}/lc-train-c2/latest.npz",
        about="Step 2: both trained rules out of distribution and on the contact-rich scenes "
              "(the references for these tiers are on linbox03; the parameters were copied there).",
    ),
    # ---- flow-matching gate (no training) ----------------------------------------------------
    "fg-contact": dict(
        host="linbox03",
        command="flowgate",
        args="--scenes T4-stack3 T4-stack10 T4-pile20 T4-bowl T2-drop-n10 T2-drop-n20 T2-drop-n40 "
             "--at 1 3 5 8 14 --modes frozen live --cells 0 1 --reference {runs}/reference",
        about="Flow gate: does the truncated flow converge, and can a local stride follow it.",
    ),
    "fg-bars": dict(
        host="linbox03",
        command="flowgate",
        args="--scenes T2-cantilever-k8 T2-twist-k8 T2-cantilever-k16 T2-twist-k16 "
             "--at 1 3 5 --modes smooth --cells 0 8 --reference {runs}/reference",
        about="Flow gate: the stride a local map can take at scale, before and after a coarse step.",
    ),
    # ---- loop queue a: re-detect and re-anchor every iteration ------------------------------
    "ra-t4": dict(
        host="linbox03",
        command="trace",
        args="--tiers T4 --budgets 10 20 30 50 --reanchor always --reference {runs}/reference "
             "--methods pncg-lag pncg-lag-c1",
        about="Queue a: contact-rich scenes with the contact set and anchor renewed every iteration "
              "(the travel-rule rows are in e1-lagged and s1-t4).",
    ),
    "ra-drops": dict(
        host="linbox03",
        command="trace",
        args="--scenes T2-drop-n10 T2-drop-n20 T2-drop-n40 --steps 6 --budgets 300 --stop-ratio 5e-5 "
             "--reanchor always --reference {runs}/reference --methods pncg-lag pncg-lag-c2",
        about="Queue a: the same on the drop ladder (travel-rule rows in e5-lagged and s1-drops).",
    ),
    # ---- loop queue b: why contact-limited steps stall -----------------------------------------
    "gd-drops": dict(
        host="linbox01",
        command="trace",
        args="--scenes T2-drop-n10 T2-drop-n20 T2-drop-n40 --steps 6 --budgets 300 --stop-ratio 5e-5 "
             "--reanchor always travel --guess adaptive previous --reference {runs}/reference "
             "--methods pncg-lag pncg-lag+g pncg-lag-c2 pncg-lag-c2+g",
        about="Queue b: starting point (truncated adaptive guess or previous position) and the "
              "truncation-aware guard, on the drops.",
    ),
    "gd-t4": dict(
        host="linbox01",
        command="trace",
        args="--tiers T4 --budgets 10 20 30 50 --reanchor always travel --guess adaptive previous "
             "--reference {runs}/reference --methods pncg-lag-c1 pncg-lag-c1+r pncg-lag-c1+g",
        about="Queue b: the same on the contact-rich scenes, with the 1-cell grid.",
    ),
    "gb-drops": dict(
        host="linbox01",
        command="trace",
        args="--scenes T2-drop-n10 T2-drop-n20 T2-drop-n40 --steps 6 --budgets 300 --stop-ratio 5e-5 "
             "--reanchor always --guess best --reference {runs}/reference "
             "--methods pncg-lag+g pncg-lag-c1+g pncg-lag-c2+g",
        about="Queue b: the repaired guard (every iteration, local fallback) from the lower-energy "
              "starting point, contact renewed every iteration, on the drops.",
    ),
    "gb-t4": dict(
        host="linbox01",
        command="trace",
        args="--tiers T4 --budgets 10 20 30 50 --reanchor always --guess best --reference {runs}/reference "
             "--methods pncg-lag+g pncg-lag-c1+g",
        about="Queue b: the same on the contact-rich scenes.",
    ),
    "gb-t1": dict(
        host="linbox01",
        command="trace",
        args="--tiers T1 --budgets 5 10 20 30 50 --reanchor always --guess best --reference {runs}/reference "
             "--methods pncg-lag+g pncg-lag-c2+g",
        about="Queue b: what the guard and the renewal cost where contact does not limit the step.",
    ),
    "o3-coarse-bars": dict(
        host="linbox03",
        command="trace",
        args="--scenes " + " ".join(f"T2-{kind}-k{k}" for kind in ("cantilever", "twist") for k in (4, 8, 16))
        + " --steps 6 --budgets 300 --stop-ratio 5e-5 --reference {runs}/reference --methods "
        + _wrapped("oracle-coarse4", "oracle-coarse8", "oracle-coarse16"),
        about="O3 at scale: NeDO with an exact coarse-grid correction on the bar ladders (compare with e5-scaling).",
    ),
    "o3-affine": dict(
        host="linbox03",
        command="trace",
        args=f"--tiers T1 --budgets 5 10 20 --reference {{runs}}/reference --methods {SHIPPED} "
        + _wrapped("oracle-affine"),
        about="O3 again on T1, with the network told only its own part of the step was applied.",
    ),
    "o3-coarse-drops": dict(
        host="linbox03",
        command="trace",
        args="--scenes T2-drop-n10 T2-drop-n20 T2-drop-n40 --steps 6 --budgets 300 --stop-ratio 5e-5 "
        "--reference {runs}/reference --methods " + _wrapped("oracle-coarse2", "oracle-coarse4"),
        about="O3 at scale: the same on the drop ladder.",
    ),
}
