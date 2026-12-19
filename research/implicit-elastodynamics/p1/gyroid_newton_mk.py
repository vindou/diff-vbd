"""P1 tet reference with ``newton_mk`` (user, at the P1 gate: "Use newton_mk").

Same scene as gyroid_study.py: sheet gyroid c = 0.3, period 1, unit cube, bottom plate fixed, top plate moved by
(0, 0, -0.05), no gravity, E = 1e6, nu = 0.3, density 1e3, the package's default law (as the JAX path).
The same fTetWild meshes, with degenerate tets dropped exactly as gyroid_study.run_tet does.

Static equilibrium as one backward-Euler step of the megakernel solver with dt = DT (inertia weight m/dt^2 about 1e-7
of the elastic stiffness here), starting from the same linear guess u_z = -0.05 z with zero velocity. Tight stop
(stop_ratio 1e-10 of the start gradient RMS, double-precision PCG). The step is run twice: the first compiles,
the second is timed.

The reaction and elastic energy are evaluated afterwards with the JAX tet model on the newton_mk positions (the same
energy and the same reaction definition as gyroid_study.py), together with the 3000 material samples.
"""

import argparse
import json
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from diff_vbd.model import DirichletSpec, SimulationState  # noqa: E402
from diff_vbd.setup.boundary_conditions import assemble_boundary_conditions  # noqa: E402
from diff_vbd.setup.problem_builder import assemble_problem  # noqa: E402
from diff_vbd.setup.selector_io import SelectorVertexMembership  # noqa: E402
from diff_vbd.solver.implicit.newton import Problem  # noqa: E402
from diff_vbd.solver.implicit.tets import build_tetrahedral  # noqa: E402
from diff_vbd.solver.newton_mk.options import NewtonMkOptions  # noqa: E402
from diff_vbd.solver.newton_mk.solver import NewtonMkSolver  # noqa: E402

import gyroid_study as gs  # noqa: E402

DT = 100.0


def load_mesh(mesh_dir, res):
    data = np.load(f"{mesh_dir}/gyroid_tetwild_{res}.npz")
    rest, tets = data["rest"], data["tets"]
    x = rest[tets]
    det = np.abs(np.linalg.det(np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=-1)))
    keep = det > 1e-10 * det.mean()
    used, tets = np.unique(tets[keep], return_inverse=True)
    return rest[used], tets.reshape(-1, 4).astype(np.int32), int((~keep).sum())


def group(name, mask):
    return SelectorVertexMembership(selector_name=name, vertex_mask=jnp.asarray(mask),
                                    vertex_indices=jnp.asarray(np.flatnonzero(mask), dtype=jnp.int32))


def run(res, mesh_dir, coarse_cells, single):
    rest, tets, dropped = load_mesh(mesh_dir, res)
    # The JAX tet model orients tets itself; newton_mk wants positive orientation: flip negative ones.
    x = rest[tets]
    det = np.linalg.det(np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=-1))
    flipped = int((det < 0).sum())
    tets[det < 0] = tets[det < 0][:, [0, 2, 1, 3]]
    bottom, top = rest[:, 2] < 1e-9, rest[:, 2] > 1 - 1e-9
    boundary = assemble_boundary_conditions(
        rest, [group("bottom", bottom), group("top", top)],
        [DirichletSpec("bottom", "position", ("0.0", "0.0", "0.0")),
         DirichletSpec("top", "position", ("0.0", "0.0", str(-gs.SQUEEZE)))])
    problem = assemble_problem(jnp.asarray(rest), jnp.asarray(tets), boundary, dt=DT,
                               external_acceleration=(0.0, 0.0, 0.0), mu=float(gs.MATERIAL.mu),
                               lam=float(gs.MATERIAL.lam), density=gs.RHO, contact_enabled=False)
    guess = rest.copy()
    guess[:, 2] += -gs.SQUEEZE * np.clip(rest[:, 2], 0.0, 1.0)
    state = SimulationState(position=jnp.asarray(guess), velocity=jnp.zeros_like(jnp.asarray(guess)),
                            time=jnp.asarray(0.0))
    options = NewtonMkOptions(stop_ratio=1e-10, round_off_ratio=1e-12, max_newton_passes=1000, max_cg=2000,
                              coarse_cells=coarse_cells, coarse_rebuild_interval=1, single_precision_pcg=single,
                              initial_guess="previous", on_not_converged="accept")
    solver = NewtonMkSolver(options)
    times = []
    carry = solver.init_carry(problem, state)
    for _ in range(2):  # the first call compiles; the same carry (fresh coarse rebuild each call) is reused
        jax.block_until_ready(state.position)
        t0 = time.perf_counter()
        result = solver.step(problem, state, carry)
        jax.block_until_ready(result.state.position)
        times.append(time.perf_counter() - t0)
    report = solver.last_report
    u = np.asarray(result.state.position) - rest
    # Evaluate with the JAX tet model: same energy law and reaction as gyroid_study.py.
    model = build_tetrahedral(rest, tets)
    jp = Problem(model, gs.MATERIAL, (0.0, 0.0, 0.0), fixed=bottom | top)
    grad = np.asarray(jax.grad(jp.elastic)(jnp.asarray(u)))
    free = ~(bottom | top)
    values, worst = gs.evaluate_tets(rest, tets, u, gs.material_samples())
    return dict(kind="tet_newton_mk", res=res, dropped_degenerate=dropped, flipped=flipped, nodes=int(rest.shape[0]),
                tets=int(tets.shape[0]), coarse_cells=coarse_cells, single_precision_pcg=single,
                converged=report.converged, passes=report.passes, cg=report.cg_iterations,
                residual=report.residual, start_residual=report.start_residual, threshold=report.threshold,
                stalled=report.stalled, seconds=times[-1], seconds_first=times[0],
                free_grad_rms=float(np.sqrt(np.mean(grad[free] ** 2))),
                elastic=float(jp.elastic(jnp.asarray(u))), reaction=float(grad[top, 2].sum()),
                worst_barycentric=worst, samples=values.tolist(), device=str(jax.devices()[0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=int, nargs="+", required=True)
    parser.add_argument("--mesh-dir", default="meshes")
    parser.add_argument("--coarse-cells", type=int, nargs="+", default=[0])
    parser.add_argument("--single", action="store_true", help="single-precision PCG (the solver's default)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    for res in args.res:
        for cells in args.coarse_cells:
            row = run(res, args.mesh_dir, cells, args.single)
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k != "samples"}), flush=True)


if __name__ == "__main__":
    main()
