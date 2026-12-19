"""P2 (iteration 157): a cube dropped onto a plane, trilinear SDF + surface samples against newton_mk tets.

Scene: the drop1k geometry of the speed table, a cube of side 0.5 whose bottom face starts 0.05 above the plane z = 0, at
rest. E = 1e6, nu = 0.3, density 1e3, dt = 1/60, gravity -9.81, friction 0.5, the package's default law. Run for STEPS
steps (1 s).

The contact parameters are fixed in physical units across resolutions, so every run solves the same continuous
problem:
- d_hat = 0.15 s0 with s0 = 0.5/(n-1), the table's spacing (--table-n: drop1k 10, the default; drop8k 20; drop64k 40);
- eps_v = 0.01 s0 / dt;
- a stiffness per unit area kappa_A = kappa_1k / s0^2, where kappa_1k is drop1k's table stiffness
  (cubic_stiffness(mean lumped mass, dt, d_hat)).

newton_mk applies kappa per vertex, so it gets kappa = kappa_A s^2 at spacing s. That is the area of an interior
surface vertex; edge and corner vertices are over-weighted by 2x and 4x, an O(s) discretisation error of vertex-lumped
contact.

- Trilinear: h = 0.5/res. Surface samples at delta = h/4 (energy), plus guard points (corners of possibly-boundary
  sub-boxes of side h/4) in the feasible step; a dense audit at delta = h/16 after every step. (Iteration 157 ran
  without guards; re-run with them in iteration 158.)
  JAX Newton-PCG with tol 1e-8 (ratio to the step's starting free gradient norm).
- newton_mk: unjittered Kuhn tets with res cells per side (the same nodes as the trilinear grid), coarse_cells 4 (the
  drop table's setting), stop_ratio 1e-8, double-precision PCG. It is audited by its vertices: a linear triangle above
  a plane has its vertices above it.

Records: the centre-of-mass height after every step, the minimum surface gap over the run, the displacements at
2000 interior material points at the end, Newton/CG counts and per-step wall-clock. The first step compiles and is
excluded from the timing.
"""

import argparse
import json
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from diff_vbd.model import MaterialParams, SimulationState  # noqa: E402
from diff_vbd.setup.problem_builder import assemble_problem  # noqa: E402
from diff_vbd.solver.contact.barrier import cubic_stiffness  # noqa: E402
from diff_vbd.solver.implicit import sdf  # noqa: E402
from diff_vbd.solver.implicit.contact import Colliders, SurfaceContact, audit  # noqa: E402
from diff_vbd.solver.implicit.grid import build_trilinear, evaluate_trilinear  # noqa: E402
from diff_vbd.solver.implicit.newton import NewtonOptions, Problem  # noqa: E402
from diff_vbd.solver.implicit.surface import guard_points, surface_samples  # noqa: E402
from diff_vbd.solver.implicit.tets import kuhn_box  # noqa: E402

E, NU, RHO, DT, G, MU_F = 1.0e6, 0.3, 1.0e3, 1.0 / 60.0, -9.81, 0.5
SIDE, LIFT, STEPS = 0.5, 0.05, 60


def set_table(n):
    """Contact constants of the speed table's drop with n nodes per side (drop1k: 10, drop8k: 20, drop64k: 40)."""
    global TABLE_N, S0, D_HAT, EPS_V, KAPPA_1K, KAPPA_A, SEPARATION
    TABLE_N = n
    S0 = SIDE / (n - 1)
    D_HAT = 0.15 * S0
    EPS_V = 0.01 * S0 / DT
    KAPPA_1K = cubic_stiffness(RHO * SIDE**3 / n**3, DT, D_HAT)  # the table's per-vertex stiffness (name kept)
    KAPPA_A = KAPPA_1K / S0**2
    SEPARATION = 1e-4 * D_HAT  # newton_mk's


set_table(10)
MATERIAL = MaterialParams(mu=jnp.asarray(E / (2 * (1 + NU))), lam=jnp.asarray(E * NU / ((1 + NU) * (1 - 2 * NU))),
                          density=jnp.asarray(RHO))
LO = np.array([0.0, 0.0, LIFT])
PHI = sdf.box(tuple(LO + 0.5 * SIDE), (0.5 * SIDE,) * 3)


def probes(count=2000, seed=0):
    rng = np.random.default_rng(seed)
    return LO + SIDE * rng.uniform(0.02, 0.98, (count, 3))


def run_trilinear(res, tol):
    h = SIDE / res
    model = build_trilinear(PHI, LO, LO + SIDE, h)
    samples = surface_samples(PHI, model, LO, h, h / 4)
    dense = surface_samples(PHI, model, LO, h, h / 16)
    guards = guard_points(PHI, model, LO, h, depth=2)
    contact = SurfaceContact(samples, Colliders.make([{"kind": "plane", "normal": (0, 0, 1)}]), d_hat=D_HAT,
                             kappa_area=KAPPA_A, guards=guards, friction=MU_F, eps_v=EPS_V, separation=SEPARATION)
    problem = Problem(model, MATERIAL, (0, 0, G), fixed=np.zeros(model.num_nodes, bool), dt=DT, contact=contact)
    mass = model.mass_weight * RHO
    com_rest = (mass @ model.points) / mass.sum()
    u, v = np.zeros(model.rest.shape), np.zeros(model.rest.shape)
    com, seconds, newton, cg, trunc, min_gap, penetrating, stalls, worst = [], [], 0, 0, 0, np.inf, 0, 0, 0.0
    options = NewtonOptions(tol=tol, max_newton=500, cg_max=5000)
    for step in range(STEPS):
        report = problem.solve(u, u + DT * v, options, warm_up=(step == 0), u_prev=u)
        if not report.converged:
            raise RuntimeError(f"trilinear res {res}: step {step} did not converge (ratio {report.ratio:.2e})")
        v, u = (report.u - u) / DT, report.u
        uq = np.einsum("qk,qki->qi", model.basis, u[model.point_nodes])
        com.append(float(com_rest[2] + (mass @ uq[:, 2]) / mass.sum()))
        if step > 0:
            seconds.append(report.seconds)
        newton += report.newton_iterations
        cg += report.cg_iterations
        trunc += report.truncations
        stalls += int(report.stalled)
        worst = max(worst, report.ratio)
        a = audit(contact, dense, u)
        min_gap, penetrating = min(min_gap, a["min_gap"]), penetrating + a["penetrating"]
        print(f"step {step} newton {report.newton_iterations} cg {report.cg_iterations} active {report.active} "
              f"ratio {report.ratio:.1e} s {report.seconds:.2f} gap {a['min_gap']:.2e}", file=sys.stderr, flush=True)
    values = evaluate_trilinear(LO, h, model.rest, u, probes())
    return dict(kind="trilinear", res=res, nodes=model.num_nodes, points=model.num_points, samples=samples.count,
                guards=guards.count,
                audit_samples=dense.count, area=samples.area(), newton=newton, cg=cg, truncations=trunc,
                stalled_steps=stalls, worst_ratio=worst,
                step_seconds=float(np.median(seconds)), total_seconds=float(np.sum(seconds)), com=com,
                min_gap=float(min_gap), penetrating=int(penetrating), probes=values.tolist())


def run_newton_mk(res, tol):
    from diff_vbd.solver.newton_mk.options import NewtonMkOptions
    from diff_vbd.solver.newton_mk.solver import NewtonMkSolver

    s = SIDE / res
    rest, tets = kuhn_box(res + 1, res + 1, res + 1, s)
    rest = rest + LO
    problem = assemble_problem(jnp.asarray(rest), jnp.asarray(tets), jnp.ones((rest.shape[0],)), dt=DT,
                               external_acceleration=(0.0, 0.0, G), mu=float(MATERIAL.mu), lam=float(MATERIAL.lam),
                               density=RHO, colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}],
                               contact_model="cubic", contact_d_hat=D_HAT, contact_kappa=KAPPA_A * s * s,
                               contact_friction_mu=MU_F, contact_eps_v=EPS_V)
    mass = np.asarray(problem.topology.mass)
    state = SimulationState(position=jnp.asarray(rest), velocity=jnp.zeros((rest.shape[0], 3)), time=jnp.asarray(0.0))
    solver = NewtonMkSolver(NewtonMkOptions(coarse_cells=4, stop_ratio=tol, round_off_ratio=1e-12,
                                            max_newton_passes=1000, max_cg=2000, single_precision_pcg=False))
    carry = solver.init_carry(problem, state)
    surface = np.zeros(rest.shape[0], bool)
    for d in range(3):
        surface |= (np.abs(rest[:, d] - LO[d]) < 1e-12) | (np.abs(rest[:, d] - LO[d] - SIDE) < 1e-12)
    com, seconds, newton, cg, min_gap = [], [], 0, 0, np.inf
    for step in range(STEPS):
        t0 = time.perf_counter()
        result = solver.step(problem, state, carry)
        jax.block_until_ready(result.state.position)
        if step > 0:
            seconds.append(time.perf_counter() - t0)
        state, carry, problem = result.state, result.carry, result.problem
        report = solver.last_report
        newton += report.passes
        cg += report.cg_iterations
        x = np.asarray(state.position)
        com.append(float(mass @ x[:, 2] / mass.sum()))
        min_gap = min(min_gap, float(x[surface, 2].min()))
    u = np.asarray(state.position) - rest
    # Barycentric interpolation in the Kuhn tet that contains each probe (6 tets per grid cell, in cell order).
    p = probes()
    cell = np.minimum(np.floor((p - LO) / s).astype(int), res - 1)
    first = (cell[:, 0] * res + cell[:, 1]) * res + cell[:, 2]
    values = np.zeros_like(p)
    best = np.full(len(p), -np.inf)
    for j in range(6):
        t = tets[6 * first + j]
        xt = rest[t]
        dm = np.stack([xt[:, 1] - xt[:, 0], xt[:, 2] - xt[:, 0], xt[:, 3] - xt[:, 0]], axis=-1)
        lam = np.linalg.solve(dm, (p - xt[:, 0])[..., None])[..., 0]
        bary = np.concatenate([1 - lam.sum(1, keepdims=True), lam], 1)
        better = bary.min(1) > best
        best[better] = bary.min(1)[better]
        values[better] = np.einsum("pk,pki->pi", bary[better], u[t[better]])
    assert best.min() > -1e-9
    return dict(kind="newton_mk", res=res, nodes=int(rest.shape[0]), tets=int(tets.shape[0]), kappa=KAPPA_A * s * s,
                newton=newton, cg=cg, step_seconds=float(np.median(seconds)), total_seconds=float(np.sum(seconds)),
                com=com, min_gap=float(min_gap), penetrating=int(min_gap < 0), probes=values.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["trilinear", "newton_mk"], required=True)
    parser.add_argument("--res", type=int, nargs="+", required=True)
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--table-n", type=int, default=10, help="contact constants of drop1k (10), drop8k (20), drop64k (40)")
    args = parser.parse_args()
    set_table(args.table_n)
    for res in args.res:
        row = run_trilinear(res, args.tol) if args.kind == "trilinear" else run_newton_mk(res, args.tol)
        row.update(device=str(jax.devices()[0]), tol=args.tol, table_n=TABLE_N, d_hat=D_HAT, kappa_area=KAPPA_A, eps_v=EPS_V)
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: (v[-1] if k == "com" else v) for k, v in row.items() if k != "probes"}), flush=True)


if __name__ == "__main__":
    main()
