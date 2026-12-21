"""Small synthetic meshes shared by the solver-interface and NeDO tests."""

import jax.numpy as jnp
import numpy as np

from diff_vbd import assemble_problem


def kuhn_grid(nx=3, ny=3, nz=3, spacing=0.25, origin=(0.0, 0.0, 0.0)):
    """A Kuhn-split tetrahedral box: conforming, positively wound, binary-exact spacing."""
    grid = np.stack(
        np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1
    )
    positions = grid.reshape(-1, 3).astype(np.float64) * spacing + np.asarray(origin)
    index = lambda i, j, k: (i * ny + j) * nz + k  # noqa: E731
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
    return (
        jnp.asarray(positions, dtype=jnp.float64),
        jnp.asarray(np.array(tets), dtype=jnp.int32),
    )


def cantilever_problem(quadratic=False, **kwargs):
    """A soft beam clamped at x = 0 under gravity; no contact. ``quadratic``: 10-node tets."""
    positions, tets = kuhn_grid(5, 2, 2, spacing=0.5)
    if quadratic:
        from diff_vbd.setup.topology import quadratic_mesh

        positions, tets = quadratic_mesh(np.asarray(positions), np.asarray(tets))
        positions, tets = jnp.asarray(positions, dtype=jnp.float64), jnp.asarray(tets, dtype=jnp.int32)
    free_mask = (np.asarray(positions)[:, 0] > 0.0).astype(np.float64)
    options = dict(
        dt=0.01,
        external_acceleration=(0.0, 0.0, -9.81),
        num_iterations=8,
        mu=50.0,
        lam=50.0,
        eps=1.0e-8,
    )
    options.update(kwargs)
    return assemble_problem(
        positions, tets, jnp.asarray(free_mask, dtype=jnp.float64), **options
    )


def block_on_plane_problem(z0=5.0e-3, **kwargs):
    """A free block starting just above a ground plane, so contact is live at once."""
    positions, tets = kuhn_grid(3, 3, 3, spacing=0.25, origin=(0.0, 0.0, z0))
    options = dict(
        dt=0.02,
        external_acceleration=(0.0, 0.0, -9.81),
        num_iterations=10,
        mu=50.0,
        lam=50.0,
        eps=1.0e-8,
        density=1.0,
        colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}],
        contact_d_hat=1.0e-2,
    )
    options.update(kwargs)
    return assemble_problem(
        positions, tets, jnp.ones((positions.shape[0],), dtype=positions.dtype), **options
    )
