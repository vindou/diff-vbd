"""P1 (iteration 155): spurious coupling of two parallel walls closer than a cell, with and without piece splitting.

Slab A: x in [0.30, 0.40]; slab B: x in [0.42, 0.52] (gap 0.02); both y, z in [0, 0.5]. Bottom z = 0 clamped for both.
The top z = 0.5 of A is sheared by 0.02 along y: every node on the top plane that a material point of A uses is
prescribed. Physically B does not move. Reported: B's mean and max |u_y| over its material points as a fraction of
the applied shear, and the energy stored in B, for the unsplit and the split basis at h = 1/16 and 1/32.
"""

import json

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from diff_vbd.model import MaterialParams  # noqa: E402
from diff_vbd.solver.implicit import sdf  # noqa: E402
from diff_vbd.solver.implicit.grid import build_trilinear  # noqa: E402
from diff_vbd.solver.implicit.model import deformation_gradients, point_displacements  # noqa: E402
from diff_vbd.solver.implicit.newton import NewtonOptions, Problem  # noqa: E402
from diff_vbd.solver.materials import energy_density  # noqa: E402

E, NU = 1.0e6, 0.3
MATERIAL = MaterialParams(mu=jnp.asarray(E / (2 * (1 + NU))), lam=jnp.asarray(E * NU / ((1 + NU) * (1 - 2 * NU))),
                          density=jnp.asarray(1.0e3))
PHI = sdf.union(sdf.box((0.35, 0.25, 0.25), (0.05, 0.25, 0.25)), sdf.box((0.47, 0.25, 0.25), (0.05, 0.25, 0.25)))
SHEAR = 0.02


def run(res, split):
    h = 1.0 / res
    stats = {}
    model = build_trilinear(PHI, (0, 0, 0), (1, 0.5, 0.5), h, depth=2, split_pieces=split, stats=stats)
    material = model.weight > 1e-3 * model.weight.max()
    in_a = material & (model.points[:, 0] < 0.41)
    in_b = material & (model.points[:, 0] > 0.41)
    a_nodes = np.unique(model.point_nodes[in_a])
    bottom = model.rest[:, 2] < 1e-9
    top_a = np.zeros(model.num_nodes, bool)
    top_a[a_nodes] = True
    top_a &= model.rest[:, 2] > 0.5 - 1e-9
    fixed = bottom | top_a
    u0 = np.zeros(model.rest.shape)
    u0[top_a, 1] = SHEAR
    report = Problem(model, MATERIAL, (0, 0, 0), fixed=fixed).solve(u0, options=NewtonOptions(tol=1e-9))
    u = jnp.asarray(report.u)
    uq = np.asarray(point_displacements(model, u))
    f = deformation_gradients(model, u)
    w = np.asarray(jax.vmap(lambda x: energy_density(MATERIAL, x))(f)) * model.weight
    return dict(res=res, split=split, nodes=model.num_nodes, cells_split=stats.get("cells_split", 0),
                shared_ab_nodes=int(len(set(model.point_nodes[in_a].ravel()) & set(model.point_nodes[in_b].ravel()))),
                converged=report.converged, b_mean_uy=float(np.mean(np.abs(uq[in_b, 1])) / SHEAR),
                b_max_uy=float(np.max(np.abs(uq[in_b, 1])) / SHEAR), a_mean_uy=float(np.mean(uq[in_a, 1]) / SHEAR),
                energy_a=float(w[in_a].sum()), energy_b=float(w[in_b].sum()))


def main():
    for res in (16, 32):
        for split in (False, True):
            print(json.dumps(run(res, split)), flush=True)


if __name__ == "__main__":
    main()
