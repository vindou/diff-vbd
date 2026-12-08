"""Reference trajectories: every scene solved tightly, once, and stored.

A reference is what the ``forced`` protocol starts every solver from, and what an
energy gap is measured against. It is produced by ``methods.NewtonCG`` through the same
driver as everything else (same truncation, same re-detection), run until the gradient
RMS has fallen to ``tolerance`` times its value at the step's start.

One ``.npz`` per scene: positions and velocities at every step boundary, and per step
the minimum energy reached, the residual ratio reached, and the iterations it took. The
scene's fingerprint is stored and checked on load, so a reference cannot be silently
applied to a mesh it was not computed on.
"""

import dataclasses
import json
import pathlib

import jax.numpy as jnp
import numpy as np

from diff_vbd.model import SimulationState
from diff_vbd.solver.nedo.solver import force_scale
from research.suite import trace
from research.suite.methods import NewtonCG


@dataclasses.dataclass
class Reference:
    positions: np.ndarray  # (S + 1, V, 3)
    velocities: np.ndarray  # (S + 1, V, 3)
    times: np.ndarray  # (S + 1,)
    energy_min: np.ndarray  # (S,)
    ratio: np.ndarray  # (S,) residual ratio the reference reached
    iterations: np.ndarray  # (S,)
    fingerprint: str

    @property
    def steps(self) -> int:
        return int(self.energy_min.shape[0])

    def state(self, index: int, like: SimulationState) -> SimulationState:
        dtype = like.position.dtype
        return SimulationState(
            position=jnp.asarray(self.positions[index], dtype=dtype),
            velocity=jnp.asarray(self.velocities[index], dtype=dtype),
            time=jnp.asarray(self.times[index], dtype=like.time.dtype),
        )


def path_for(directory, scene_id: str) -> pathlib.Path:
    return pathlib.Path(directory) / f"{scene_id}.npz"


def generate(scene, steps: int, *, tolerance: float = 1.0e-10, max_iterations: int = 200, log=print) -> Reference:
    method = NewtonCG()
    problem, state = scene.problem, scene.state
    mstate = method.init(problem, state)
    previous_velocity = state.velocity
    # Where the gradient is certainly rounding noise. The NeDO solver stops a thousand
    # times higher; a reference should not, so the stall test does the rest.
    floor = float(np.finfo(np.asarray(state.position).dtype).eps) * force_scale(problem)
    positions, velocities, times = [np.asarray(state.position)], [np.asarray(state.velocity)], [float(state.time)]
    energy_min, ratio, iterations = [], [], []
    for step in range(steps):
        out = trace.run_step(
            method, None, problem, state, mstate, previous_velocity, max_iterations, level=1, stop_ratio=tolerance, stop_absolute=floor,
            reanchor="always", stall=40,
        )
        # Contact-aware residual over the larger of the two natural scales of the step.
        # A body at rest starts with a residual that is itself rounding noise, and a ratio
        # to that says nothing; the scale is therefore never taken below 1e6 floors.
        scale = max(out.rms_start, out.rms_guess, 1.0e6 * floor)
        reached = out.free_final / scale if scale > 0.0 else 0.0
        energy_min.append(out.energy_final)
        ratio.append(reached)
        iterations.append(out.rows.shape[0])
        previous_velocity, state, mstate = state.velocity, out.state, out.mstate
        positions.append(np.asarray(state.position))
        velocities.append(np.asarray(state.velocity))
        times.append(float(state.time))
        log(
            f"  step {step:4d}: ratio {reached:.2e} in {out.rows.shape[0]:3d} Newton iterations, "
            f"{out.redetections} re-detections, {out.seconds:.1f}s"
        )
    return Reference(
        positions=np.stack(positions),
        velocities=np.stack(velocities),
        times=np.asarray(times),
        energy_min=np.asarray(energy_min),
        ratio=np.asarray(ratio),
        iterations=np.asarray(iterations),
        fingerprint=scene.fingerprint,
    )


def save(directory, scene, reference: Reference) -> pathlib.Path:
    path = path_for(directory, scene.spec.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        positions=reference.positions,
        velocities=reference.velocities,
        times=reference.times,
        energy_min=reference.energy_min,
        ratio=reference.ratio,
        iterations=reference.iterations,
        fingerprint=np.asarray(reference.fingerprint),
        spec=np.asarray(json.dumps(scene.spec.as_dict())),
    )
    temporary.replace(path)
    return path


def load(directory, scene) -> Reference:
    path = path_for(directory, scene.spec.id)
    if not path.exists():
        raise FileNotFoundError(
            f"no reference for {scene.spec.id} in {directory}; run `cli reference` for it first"
        )
    with np.load(path) as data:
        reference = Reference(
            positions=data["positions"],
            velocities=data["velocities"],
            times=data["times"],
            energy_min=data["energy_min"],
            ratio=data["ratio"],
            iterations=data["iterations"],
            fingerprint=str(data["fingerprint"]),
        )
    if reference.fingerprint != scene.fingerprint:
        raise ValueError(
            f"the reference for {scene.spec.id} was computed on a different mesh or start "
            f"({reference.fingerprint} against {scene.fingerprint}); regenerate it"
        )
    return reference
