"""Mesh and instance helpers of the benchmark scenes.

A Kuhn-split tetrahedral box, a scene template (everything that is a shape or a string) and an
instance of it (everything that is a number: material, density, time step, gravity, friction,
contact stiffness, initial state). Plain JAX and NumPy.
"""

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.model import SimulationProblem, SimulationState


def kuhn_box(nx, ny, nz, spacing, origin=(0.0, 0.0, 0.0), jitter=0.0, rng=None):
    """A Kuhn-split tetrahedral box, optionally with its vertices jittered.

    The jitter is a fraction of the spacing; 0.1 keeps every tetrahedron well clear of
    inverting. Returns ``(positions float64 (V, 3), tets int32 (T, 4))``.
    """
    grid = np.stack(
        np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1
    )
    positions = grid.reshape(-1, 3).astype(np.float64) * spacing
    if jitter > 0.0:
        positions = positions + rng.uniform(-jitter, jitter, positions.shape) * spacing
    positions = positions + np.asarray(origin, dtype=np.float64)

    def index(i, j, k):
        return (i * ny + j) * nz + k

    tets = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                c = [
                    index(i + a, j + b, k + d)
                    for a in (0, 1)
                    for b in (0, 1)
                    for d in (0, 1)
                ]
                v000, v001, v010, v011, v100, v101, v110, v111 = c
                tets += [
                    [v000, v100, v110, v111],
                    [v000, v101, v100, v111],
                    [v000, v110, v010, v111],
                    [v000, v010, v011, v111],
                    [v000, v001, v101, v111],
                    [v000, v011, v001, v111],
                ]
    return positions, np.asarray(tets, dtype=np.int32)


@dataclasses.dataclass(frozen=True)
class SceneTemplate:
    name: str
    problem: SimulationProblem
    #: Per-vertex lumped mass at unit density, to rescale when density is re-drawn.
    unit_mass: np.ndarray
    spacing: float
    #: Whether the body is held by Dirichlet vertices (so it must not be moved bodily).
    anchored: bool
    # Host-side copies of what drawing an instance reads, so that it reads nothing back
    # from the device.
    rest: np.ndarray
    free: np.ndarray
    d_hat: float




class InstanceDraw(NamedTuple):
    """One instance's numbers, on the host. ``instantiate`` turns them into a problem."""

    mu: float
    lam: float
    density: float
    dt: float
    kappa: float
    friction: float
    eps_v: float
    gravity: np.ndarray  # (3,)
    position: np.ndarray  # (V, 3)
    velocity: np.ndarray  # (V, 3)



_SCALARS = ("mu", "lam", "density", "dt", "kappa", "friction", "eps_v")


@jax.jit
def _instantiate(problem: SimulationProblem, packed: jnp.ndarray):
    scalars = {name: packed[index] for index, name in enumerate(_SCALARS)}
    count = problem.mesh.rest_positions.shape[0]
    offset = len(_SCALARS)
    gravity = packed[offset : offset + 3]
    position = packed[offset + 3 : offset + 3 + 3 * count].reshape(count, 3)
    velocity = packed[offset + 3 + 3 * count :].reshape(count, 3)
    problem = dataclasses.replace(
        problem,
        # The template is assembled at unit density, so its mass is the unit mass.
        topology=dataclasses.replace(
            problem.topology, mass=problem.topology.mass * scalars["density"]
        ),
        material=dataclasses.replace(
            problem.material,
            mu=scalars["mu"],
            lam=scalars["lam"],
            density=scalars["density"],
        ),
        solver=dataclasses.replace(
            problem.solver,
            dt=scalars["dt"],
            external_acceleration=jnp.broadcast_to(gravity, (count, 3)),
        ),
        contact=dataclasses.replace(
            problem.contact,
            params=dataclasses.replace(
                problem.contact.params,
                kappa=scalars["kappa"],
                friction_mu=scalars["friction"],
                eps_v=scalars["eps_v"],
            ),
        ),
    )
    state = SimulationState(
        position=position, velocity=velocity, time=jnp.zeros((), packed.dtype)
    )
    return problem, state


def instantiate(
    template: SceneTemplate, draw: InstanceDraw
) -> tuple[SimulationProblem, SimulationState]:
    """Build the problem and starting state of a draw.

    Everything the draw changes is sent to the device as one array and unpacked there:
    a dozen separate small uploads cost far more than the problem they describe.
    """
    dtype = template.problem.mesh.rest_positions.dtype
    packed = np.concatenate(
        [
            np.asarray([getattr(draw, name) for name in _SCALARS], dtype=np.float64),
            draw.gravity,
            draw.position.ravel(),
            draw.velocity.ravel(),
        ]
    )
    return _instantiate(template.problem, jnp.asarray(packed, dtype=dtype))


