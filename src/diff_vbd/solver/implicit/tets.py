"""Linear tetrahedra as a ``QuadratureModel``: the baseline and ground-truth discretisation of the research programme."""

import numpy as np

from diff_vbd.solver.implicit.model import QuadratureModel


def build_tetrahedral(rest: np.ndarray, tets: np.ndarray) -> QuadratureModel:
    rest = np.asarray(rest, dtype=np.float64)
    tets = np.asarray(tets, dtype=np.int64)
    x = rest[tets]  # (T, 4, 3)
    dm = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=-1)  # columns
    volume = np.abs(np.linalg.det(dm)) / 6.0
    inv = np.linalg.inv(dm)  # rows are the gradients of barycentric coordinates 1..3
    grads = np.concatenate([-inv.sum(axis=1, keepdims=True), inv], axis=1)  # (T, 4, 3)
    return QuadratureModel(
        rest=rest,
        point_nodes=tets.astype(np.int32),
        basis=np.full((tets.shape[0], 4), 0.25),
        grad_basis=grads,
        weight=volume,
        mass_weight=volume,
        points=x.mean(axis=1),
    )


def kuhn_box(nx, ny, nz, spacing, origin=(0.0, 0.0, 0.0)):
    """An unjittered Kuhn-split box (six tetrahedra per cube), the same split as ``benchmarks.newton_mk.generator``."""
    grid = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1)
    positions = grid.reshape(-1, 3).astype(np.float64) * spacing + np.asarray(origin, dtype=np.float64)
    i, j, k = (a.reshape(-1) for a in np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), np.arange(nz - 1),
                                                  indexing="ij"))

    def v(a, b, d):
        return ((i + a) * ny + (j + b)) * nz + (k + d)

    v000, v001, v010, v011 = v(0, 0, 0), v(0, 0, 1), v(0, 1, 0), v(0, 1, 1)
    v100, v101, v110, v111 = v(1, 0, 0), v(1, 0, 1), v(1, 1, 0), v(1, 1, 1)
    tets = np.stack([
        np.stack([v000, v100, v110, v111], -1), np.stack([v000, v101, v100, v111], -1),
        np.stack([v000, v110, v010, v111], -1), np.stack([v000, v010, v011, v111], -1),
        np.stack([v000, v001, v101, v111], -1), np.stack([v000, v011, v001, v111], -1),
    ], axis=1).reshape(-1, 4)
    return positions, tets.astype(np.int32)
