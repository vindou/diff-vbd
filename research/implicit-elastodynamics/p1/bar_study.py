"""P1 (iteration 154): equal-accuracy study of the clamped bar, trilinear SDF basis against linear Kuhn tets.

Bar 1 x 1/8 x 1/8 clamped at x = 0, E = 1e6, nu = 0.3, rho = 1e3, g = 9.81 (the speed table's material), stable
Neo-Hookean. Both discretisations go through the same projected Newton-PCG (src/diff_vbd/solver/implicit/newton.py).

  static : equilibrium from rest under full gravity, tol 1e-8;
  dynamic: ``steps`` implicit-Euler steps at dt = 1/60 from rest, tol 1e-6 per step (the speed table's ratio).

Per run it records tip displacement at (1, 1/16, 1/16), elastic energy, the displacement at fixed sample points (for
an L2 error against the reference computed afterwards), Newton/CG counts and wall-clock excluding compilation.
Writes one JSON line per run to ``--out``.

Usage: python bar_study.py --mode static|dynamic --kind trilinear|tet --res 8 16 32 ... --out file.jsonl
(res = cells per unit length: h = 1/res).
"""

import argparse
import json
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from diff_vbd.model import MaterialParams  # noqa: E402
from diff_vbd.solver.implicit import sdf  # noqa: E402
from diff_vbd.solver.implicit.grid import build_trilinear, evaluate_trilinear  # noqa: E402
from diff_vbd.solver.implicit.newton import NewtonOptions, Problem  # noqa: E402
from diff_vbd.solver.implicit.tets import build_tetrahedral, kuhn_box  # noqa: E402

E, NU, RHO = 1.0e6, 0.3, 1.0e3
MATERIAL = MaterialParams(mu=jnp.asarray(E / (2 * (1 + NU))), lam=jnp.asarray(E * NU / ((1 + NU) * (1 - 2 * NU))),
                          density=jnp.asarray(RHO))
GRAVITY = (0.0, 0.0, -9.81)
SIZE = np.array([1.0, 1 / 8, 1 / 8])
TIP = np.array([[1.0, 1 / 16, 1 / 16]])


def samples(count=2000, seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate([TIP, rng.uniform(0, 1, (count, 3)) * SIZE])


def evaluate_kuhn(rest, tets, n_cells, h, u, points):
    """Linear-tet displacement at points of an unjittered Kuhn box with n_cells = (nx-1, ny-1, nz-1)."""
    n_cells = np.asarray(n_cells)
    cell = np.minimum(np.floor(points / h).astype(np.int64), n_cells - 1)
    cube = (cell[:, 0] * n_cells[1] + cell[:, 1]) * n_cells[2] + cell[:, 2]
    out = np.zeros((points.shape[0], 3))
    found = np.zeros(points.shape[0], bool)
    for t in range(6):
        idx = tets[cube * 6 + t]  # (P, 4)
        x = rest[idx]
        dm = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=-1)
        lam = np.linalg.solve(dm, (points - x[:, 0])[..., None])[..., 0]
        bary = np.concatenate([1 - lam.sum(axis=1, keepdims=True), lam], axis=1)
        inside = (bary >= -1e-10).all(axis=1) & ~found
        out[inside] = np.einsum("pk,pki->pi", bary[inside], u[idx[inside]])
        found |= inside
    assert found.all()
    return out


def build(kind, res):
    h = 1.0 / res
    if kind == "trilinear":
        model = build_trilinear(sdf.box(SIZE / 2, SIZE / 2), (0, 0, 0), SIZE, h)

        def evaluate(u, pts):
            return evaluate_trilinear((0, 0, 0), h, model.rest, u, pts)
    else:
        nx, ny = res + 1, res // 8 + 1
        rest, tets = kuhn_box(nx, ny, ny, h)
        model = build_tetrahedral(rest, tets)

        def evaluate(u, pts):
            return evaluate_kuhn(rest, tets, (nx - 1, ny - 1, ny - 1), h, u, pts)
    fixed = model.rest[:, 0] < 1e-9
    return model, fixed, evaluate


def run(mode, kind, res, steps, dt):
    t0 = time.perf_counter()
    model, fixed, evaluate = build(kind, res)
    build_seconds = time.perf_counter() - t0
    pts = samples()
    common = dict(mode=mode, kind=kind, res=res, nodes=model.num_nodes, points=model.num_points,
                  build_seconds=build_seconds, device=str(jax.devices()[0]))
    if mode == "static":
        problem = Problem(model, MATERIAL, GRAVITY, fixed=fixed)
        r = problem.solve(np.zeros(model.rest.shape), options=NewtonOptions(tol=1e-8, max_newton=200))
        values = evaluate(r.u, pts)
        return dict(common, converged=r.converged, newton=r.newton_iterations, cg=r.cg_iterations, ratio=r.ratio,
                    seconds=r.seconds, elastic=r.elastic_energy, tip=values[0].tolist(), samples=values.tolist())
    problem = Problem(model, MATERIAL, GRAVITY, fixed=fixed, dt=dt)
    u = np.zeros(model.rest.shape)
    v = np.zeros(model.rest.shape)
    rows = []
    for step in range(steps):
        u_tilde = u + dt * v
        r = problem.solve(u_tilde, u_tilde, NewtonOptions(tol=1e-6, max_newton=100), warm_up=(step == 0))
        v = (r.u - u) / dt
        u = r.u
        rows.append(dict(step=step + 1, converged=r.converged, newton=r.newton_iterations, cg=r.cg_iterations,
                         seconds=r.seconds, tip=evaluate(u, TIP)[0].tolist(), elastic=r.elastic_energy))
    values = evaluate(u, pts)
    return dict(common, dt=dt, steps=rows, final_samples=values.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["static", "dynamic"], required=True)
    parser.add_argument("--kind", choices=["trilinear", "tet"], required=True)
    parser.add_argument("--res", type=int, nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--dt", type=float, default=1 / 60)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    for res in args.res:
        row = run(args.mode, args.kind, res, args.steps, args.dt)
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        brief = {k: row[k] for k in ("mode", "kind", "res", "nodes", "points")}
        if args.mode == "static":
            brief.update(converged=row["converged"], newton=row["newton"], cg=row["cg"],
                         seconds=round(row["seconds"], 3), tip=np.round(row["tip"], 5).tolist(),
                         elastic=row["elastic"])
        else:
            brief.update(newton=sum(s["newton"] for s in row["steps"]), cg=sum(s["cg"] for s in row["steps"]),
                         seconds=round(sum(s["seconds"] for s in row["steps"]), 3),
                         unconverged=sum(not s["converged"] for s in row["steps"]),
                         tip=np.round(row["steps"][-1]["tip"], 5).tolist())
        print(json.dumps(brief), flush=True)


if __name__ == "__main__":
    main()
