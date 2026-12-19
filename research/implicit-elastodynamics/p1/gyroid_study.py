"""P1 (iteration 155): sheet-gyroid cube under 5% compression, trilinear SDF basis against fTetWild tets.

Body: sheet gyroid {|g| <= 0.3}, period 1, intersected with the unit cube (wall thickness t = 0.0626, volume fraction
0.1935). Bottom face z = 0 clamped; top face z = 1 moved by (0, 0, -0.05) (clamped plates). No gravity. Material as the
bar (E = 1e6, nu = 0.3, stable Neo-Hookean). Static equilibrium, tol 1e-8, from the linear guess u_z = -0.05 z.

Trilinear: h = 1/res with the quadrature sub-cell fixed at 1/64 (depth = log2(64 h)), so every level integrates the
geometry equally finely; ``--alpha`` sets the finite-cell weight. Tets: meshes from gyroid_mesh.py (marching cubes at
spacing 1/res + fTetWild); Dirichlet vertices are those on the plates (the mesher snaps vertices within fTetWild's envelope
back onto the cube faces).

Records per run: reaction force on the top plate (sum of dE/du_z over top nodes), elastic energy, displacements at
3000 material sample points (fixed seed), model sizes, cut-cell statistics (trilinear), Newton/CG counts, wall-clock.
"""

import argparse
import json
import math
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from diff_vbd.model import MaterialParams  # noqa: E402
from diff_vbd.solver.implicit import sdf  # noqa: E402
from diff_vbd.solver.implicit.grid import build_trilinear, evaluate_trilinear  # noqa: E402
from diff_vbd.solver.implicit.newton import NewtonOptions, Problem  # noqa: E402
from diff_vbd.solver.implicit.tets import build_tetrahedral  # noqa: E402

E, NU, RHO = 1.0e6, 0.3, 1.0e3
MATERIAL = MaterialParams(mu=jnp.asarray(E / (2 * (1 + NU))), lam=jnp.asarray(E * NU / ((1 + NU) * (1 - 2 * NU))),
                          density=jnp.asarray(RHO))
PHI = sdf.intersection(sdf.sheet_gyroid(1.0, 0.3), sdf.box((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
SQUEEZE = 0.05


def material_samples(count=3000, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (count * 8, 3))
    inside = pts[np.asarray(PHI(jnp.asarray(pts))) < -1e-3]  # keep a little inside so both geometries contain them
    return inside[:count]


def evaluate_tets(rest, tets, u, points, k=24):
    x = rest[tets]
    tree = cKDTree(x.mean(axis=1))
    _, cand = tree.query(points, k=k)
    best = np.full(points.shape[0], -np.inf)
    out = np.zeros((points.shape[0], 3))
    for j in range(k):
        t = cand[:, j]
        xt = x[t]
        dm = np.stack([xt[:, 1] - xt[:, 0], xt[:, 2] - xt[:, 0], xt[:, 3] - xt[:, 0]], axis=-1)
        lam = np.linalg.solve(dm, (points - xt[:, 0])[..., None])[..., 0]
        bary = np.concatenate([1 - lam.sum(axis=1, keepdims=True), lam], axis=1)
        score = bary.min(axis=1)
        better = score > best
        best[better] = score[better]
        out[better] = np.einsum("pk,pki->pi", bary[better], u[tets[t[better]]])
    return out, float(best.min())


def solve(model, bottom, top, options):
    fixed = bottom | top
    u0 = np.zeros(model.rest.shape)
    u0[:, 2] = -SQUEEZE * np.clip(model.rest[:, 2], 0.0, 1.0)
    u0[bottom] = 0.0
    u0[top] = (0.0, 0.0, -SQUEEZE)
    problem = Problem(model, MATERIAL, (0.0, 0.0, 0.0), fixed=fixed)
    report = problem.solve(u0, options=options)
    full_grad = np.asarray(jax.grad(problem.elastic)(jnp.asarray(report.u)))
    reaction = float(full_grad[top, 2].sum())
    return report, reaction


def run_trilinear(res, alpha, options, subcell=64):
    h = 1.0 / res
    depth = max(0, int(round(math.log2(subcell * h))))
    t0 = time.perf_counter()
    model = build_trilinear(PHI, (0, 0, 0), (1, 1, 1), h, depth=depth, alpha=alpha)
    build_seconds = time.perf_counter() - t0
    bottom = model.rest[:, 2] < 1e-9
    top = model.rest[:, 2] > 1 - 1e-9
    report, reaction = solve(model, bottom, top, options)
    # cut-cell statistics: occupied fraction per kept cell (full-weight points only; alpha points excluded)
    cell_of_point = np.unique(model.point_nodes[:, 0], return_inverse=True)[1]  # node 0 of a cell identifies it
    material = np.where(model.weight > 2 * alpha * model.weight.max(), model.weight, 0.0)
    occupied = np.bincount(cell_of_point, weights=material) / h**3
    values = evaluate_trilinear((0, 0, 0), h, model.rest, report.u, material_samples())
    return dict(kind="trilinear", res=res, alpha=alpha, depth=depth, subcell=subcell, nodes=model.num_nodes, points=model.num_points,
                cells=int(occupied.size), min_occupied=float(occupied.min()),
                p1_occupied=float(np.percentile(occupied, 1)), cells_below_1pct=int((occupied < 0.01).sum()),
                volume=float(np.sum(material)), build_seconds=build_seconds, converged=report.converged,
                newton=report.newton_iterations, cg=report.cg_iterations, ratio=report.ratio, seconds=report.seconds,
                elastic=report.elastic_energy, reaction=reaction, samples=values.tolist())


def run_tet(res, mesh_dir, options):
    data = np.load(f"{mesh_dir}/gyroid_tetwild_{res}.npz")
    rest, tets = data["rest"], data["tets"]
    # snapping face vertices can flatten a tet; a zero-volume tet has a singular gradient (0 * inf energy): drop it
    x = rest[tets]
    det = np.abs(np.linalg.det(np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=-1)))
    keep = det > 1e-10 * det.mean()
    dropped = int((~keep).sum())
    used, tets = np.unique(tets[keep], return_inverse=True)
    rest, tets = rest[used], tets.reshape(-1, 4)
    model = build_tetrahedral(rest, tets)
    tol = 1e-9  # the mesher snaps face vertices onto the cube faces
    bottom = rest[:, 2] < tol
    top = rest[:, 2] > 1 - tol
    report, reaction = solve(model, bottom, top, options)
    values, worst = evaluate_tets(rest, tets, report.u, material_samples())
    return dict(kind="tet", res=res, dropped_degenerate=dropped, nodes=model.num_nodes, points=model.num_points, volume=model.volume(),
                worst_barycentric=worst, converged=report.converged, newton=report.newton_iterations,
                cg=report.cg_iterations, ratio=report.ratio, seconds=report.seconds, elastic=report.elastic_energy,
                reaction=reaction, samples=values.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["trilinear", "tet"], required=True)
    parser.add_argument("--res", type=int, nargs="+", required=True)
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--subcell", type=int, default=64, help="quadrature sub-cell = 1/subcell (trilinear)")
    parser.add_argument("--mesh-dir", default="meshes")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    options = NewtonOptions(tol=1e-8, max_newton=200, cg_max=20000)
    for res in args.res:
        row = run_trilinear(res, args.alpha, options, args.subcell) if args.kind == "trilinear" else run_tet(res, args.mesh_dir,
                                                                                              options)
        row["device"] = str(jax.devices()[0])
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "samples"}), flush=True)


if __name__ == "__main__":
    main()
