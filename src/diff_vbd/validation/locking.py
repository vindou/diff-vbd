"""A locking benchmark: a clamped bar bending under a transverse body force, small strain.

Linear tetrahedra lock as the Poisson ratio approaches one half: the one volumetric constraint
per element outnumbers the displacement unknowns, and a bending mode, which a thin body can only
follow by changing element volumes on a coarse mesh, is suppressed. The measure is the tip
deflection: with a locking element it falls further and further below the converged value as the
Poisson ratio rises at a fixed mesh, and with a sound element it does not.

This solves the linearized static problem once (stiffness at the rest state, assembled from the
element Hessians ``jax.hessian`` gives of the same energies the solvers use), so it tests the
discretization and nothing about a solver. Meshes are Kuhn-split boxes; the quadratic mesh is the
linear one with mid-edge nodes added (``topology.quadratic_mesh``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import spsolve

from diff_vbd.model import MaterialParams
from diff_vbd.setup.topology import build_lumped_masses, quadratic_mesh
from diff_vbd.solver.kinematics import (
    TET10_QUADRATURE_POINTS,
    TET10_QUADRATURE_WEIGHTS,
    tet10_shape_functions,
    tet_volume,
)
from diff_vbd.solver.materials import tet10_energy, tet_energy


def kuhn_box(cells, size):
    """A box of ``size`` (3,) split into ``cells`` (3,) cubes of six tets each: ``(positions, tets)``."""
    nx, ny, nz = (int(c) + 1 for c in cells)
    grid = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1)
    positions = grid.reshape(-1, 3).astype(np.float64) * (np.asarray(size, dtype=np.float64) / np.asarray(cells))
    index = lambda i, j, k: (i * ny + j) * nz + k  # noqa: E731
    tets = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                v000, v001, v010, v011, v100, v101, v110, v111 = (
                    index(i + a, j + b, k + d) for a in (0, 1) for b in (0, 1) for d in (0, 1))
                tets += [[v000, v100, v110, v111], [v000, v101, v100, v111], [v000, v110, v010, v111],
                         [v000, v010, v011, v111], [v000, v001, v101, v111], [v000, v011, v001, v111]]
    return positions, np.asarray(tets, dtype=np.int32)


def lame(youngs_modulus: float, poisson_ratio: float) -> tuple[float, float]:
    mu = youngs_modulus / (2.0 * (1.0 + poisson_ratio))
    return mu, 2.0 * mu * poisson_ratio / (1.0 - 2.0 * poisson_ratio)


def consistent_body_load(positions, tets, force) -> np.ndarray:
    """Nodal loads ``(V, 3)`` of a uniform body force per unit volume ``force`` (3,)."""
    positions, tets = np.asarray(positions), np.asarray(tets)
    volumes = np.asarray(jax.vmap(tet_volume)(jnp.asarray(positions[tets[:, :4]])))
    if tets.shape[1] == 10:  # integral of each shape function: the quadrature is exact for it
        shares = TET10_QUADRATURE_WEIGHTS @ tet10_shape_functions(TET10_QUADRATURE_POINTS)
    else:
        shares = np.full(4, 0.25)
    nodal = np.zeros(positions.shape[0])
    np.add.at(nodal, tets.reshape(-1), (volumes[:, None] * shares[None, :]).reshape(-1))
    return nodal[:, None] * np.asarray(force, dtype=np.float64)[None, :]


def rest_stiffness(positions, tets, mu: float, lam: float) -> sparse.csr_matrix:
    """The stiffness matrix at the rest state, ``(3 V, 3 V)``, from the element Hessians."""
    positions, tets = jnp.asarray(positions), np.asarray(tets)
    material = MaterialParams(mu=jnp.asarray(mu), lam=jnp.asarray(lam), density=jnp.asarray(1.0))
    energy = tet10_energy if tets.shape[1] == 10 else tet_energy
    nodes = tets.shape[1]
    hessian = jax.jit(jax.vmap(lambda rest: jax.hessian(lambda x: energy(material, rest, x))(rest)))
    blocks = np.asarray(hessian(positions[tets])).reshape(len(tets), 3 * nodes, 3 * nodes)
    dofs = (3 * tets[:, :, None] + np.arange(3)[None, None, :]).reshape(len(tets), 3 * nodes)
    rows = np.repeat(dofs, 3 * nodes, axis=1).reshape(-1)
    cols = np.tile(dofs, (1, 3 * nodes)).reshape(-1)
    size = 3 * positions.shape[0]
    return sparse.coo_matrix((blocks.reshape(-1), (rows, cols)), shape=(size, size)).tocsr()


def bending_bar_tip_deflection(cells, *, quadratic: bool, poisson_ratio: float, size=(10.0, 1.0, 1.0),
                               youngs_modulus: float = 1.0, body_force: float = 1.0e-6) -> dict:
    """Tip deflection of the bar clamped at ``x = 0`` under a uniform body force along ``z``.

    Returns the mean ``z`` displacement of the nodes on the far face, the Euler-Bernoulli value
    for the same load (``q L^4 / (8 E I)``; a slender-beam estimate, not the reference: use a
    converged mesh for that), and the number of unknowns.
    """
    positions, tets = kuhn_box(cells, size)
    if quadratic:
        positions, tets = quadratic_mesh(positions, tets)
    mu, lam = lame(youngs_modulus, poisson_ratio)
    stiffness = rest_stiffness(positions, tets, mu, lam)
    load = consistent_body_load(positions, tets, (0.0, 0.0, body_force)).reshape(-1)
    free = np.repeat(positions[:, 0] > 1.0e-12, 3)
    displacement = np.zeros(load.shape)
    displacement[free] = spsolve(stiffness[free][:, free].tocsc(), load[free])
    tip = np.abs(positions[:, 0] - size[0]) < 1.0e-9
    length, width, height = size
    beam = body_force * width * height * length**4 / (8.0 * youngs_modulus * width * height**3 / 12.0)
    return {"tip": float(displacement.reshape(-1, 3)[tip, 2].mean()), "beam_theory": beam,
            "unknowns": int(free.sum()), "nodes": int(positions.shape[0]),
            "mass": float(build_lumped_masses(jnp.asarray(positions), jnp.asarray(tets)).sum())}
