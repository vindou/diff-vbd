"""P2 (iteration 158): the bowl and the gyroid drop, trilinear SDF + surface samples against newton_mk.

Same conventions as drop_study.py (iteration 157): E = 1e6, nu = 0.3, density 1e3, dt = 1/60, gravity -9.81, friction
0.5, 60 steps from rest. Contact constants are fixed in physical units per scene:
- d_hat = 0.15 s0, eps_v = 0.01 s0 / dt;
- kappa_A = 100 rho s0 / (6 dt^2 d_hat), i.e. the drop table's cubic stiffness for an interior vertex of mass
  rho s0^3, per unit area s0^2;
- newton_mk gets the per-vertex kappa = kappa_A times the mean surface area per surface vertex of its mesh.

Scenes:
- bowl: the table's bowl. A cube of side 0.3 centred over the origin, its bottom at z = 0.05, inside a sphere of
  radius 0.9 centred at (0, 0, 0.9); s0 = 0.3/7 (the table's n = 8). newton_mk: unjittered Kuhn tets, res cells per
  side, coarse_cells 1 (the table's contact-scene setting).
- gyroid: the P1 body (sheet gyroid c = 0.3, period 1, unit cube) lifted to z = 0.05 above the plane z = 0; s0 = 1/32.
  - Trilinear: h = 1/res, quadrature sub-cells 1/64, per-piece duplication on.
  - newton_mk: the P1 fTetWild meshes (delta = 1/res), lifted, automatic coarse grid.

The trilinear side uses samples at delta = h/4 for the energy, and samples plus guard points (the corners of every
possibly-material sub-box of side h/4) for the feasible step. That certifies convex allowed regions (plane, bowl). A
dense audit at delta = h/16 runs after every step. newton_mk is audited
by its surface vertices, which is exact for linear triangles against a plane. For the sphere it is exact for vertices
only; a triangle's interior can cross a concave sphere.
"""

import argparse
import json
import math
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from diff_vbd.model import MaterialParams, SimulationState  # noqa: E402
from diff_vbd.setup.problem_builder import assemble_problem  # noqa: E402
from diff_vbd.solver.implicit import sdf  # noqa: E402
from diff_vbd.solver.implicit.contact import Colliders, SurfaceContact, audit, signed_distances  # noqa: E402
from diff_vbd.solver.implicit.grid import build_trilinear  # noqa: E402
from diff_vbd.solver.implicit.newton import NewtonOptions, Problem  # noqa: E402
from diff_vbd.solver.implicit.surface import attach_points, guard_points, marching_tetrahedra, surface_samples  # noqa: E402
from diff_vbd.solver.implicit.tets import kuhn_box  # noqa: E402

E, NU, RHO, DT, G, MU_F, STEPS = 1.0e6, 0.3, 1.0e3, 1.0 / 60.0, -9.81, 0.5, 60
# the gyroid yardstick window (directive amendment 2026-12-18): DIFF_VBD_STUDY_STEPS=21 runs steps 0-20, probes at step 20
import os  # noqa: E402
STEPS = int(os.environ.get("DIFF_VBD_STUDY_STEPS", STEPS))
VIZ_MESH = "mt"  #: --viz-mesh: extraction of the rendered trilinear surface, "mt" or "dc"
DUMP = None  # --dump: path prefix for render bundles (deformed surface at every step); None = off


def save_bundle(path, frames, faces, sc):
    """A research/viz render bundle: positions (T, V, 3) including the rest frame, faces, colliders, gravity."""
    meta = {"colliders": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()} for c in sc["colliders"]],
            "gravity": [0.0, 0.0, G], "dt": DT}
    np.savez_compressed(path, positions=np.asarray(frames, np.float32), faces=np.asarray(faces, np.int64),
                        time=DT * np.arange(len(frames)), metadata_json=json.dumps(meta))
    print(f"bundle {path}: {len(frames)} frames, {np.asarray(frames).shape[1]} vertices, {len(faces)} faces",
          file=sys.stderr, flush=True)


def outward(phi, verts, faces):
    """Orient faces along grad phi (outward), by a central difference at each centroid."""
    p = verts[faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    c, eps = p.mean(1), 1e-4
    flip = np.asarray(phi(jnp.asarray(c + eps * n))) < np.asarray(phi(jnp.asarray(c - eps * n)))
    faces = faces.copy()
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return faces


def welded_mt(sc, delta):
    """Marching tetrahedra of the zero level set at spacing ``delta``, welded, degenerate triangles dropped."""
    tris = marching_tetrahedra(sc["phi"], sc["lo"], sc["lo"] + sc["size"], delta)
    key = np.round(tris.reshape(-1, 3) / 1e-9).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    verts, faces = tris.reshape(-1, 3)[first], inv.reshape(-1, 3)
    return verts, faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]


def dc_surface(sc, delta):
    """The zero level set by dual contouring of signed distance data (arXiv 2604.00157), via gpytoolbox in its own env.

    Samples on a lattice of spacing ``delta``, offset by half a cell and padded past the box, so every box face has a clean
    sign change.
    The method wants signed distances and phi is only a Lipschitz lower bound, so the samples are the sign of phi times
    the distance to a reference marching-tetrahedra mesh at ``delta / 4``. Quads are split along their shorter diagonal.
    """
    import os
    import subprocess
    import tempfile
    lo = sc["lo"] - 2.5 * delta  # half-cell offset: no lattice node on a box face (as in marching_tetrahedra)
    n = np.ceil(sc["size"] / delta).astype(np.int64) + 6
    axes = [lo[a] + delta * np.arange(n[a]) for a in range(3)]
    gv = np.stack(np.meshgrid(*axes, indexing="ij"), -1).transpose(2, 1, 0, 3).reshape(-1, 3)  # i fastest
    s = np.concatenate([np.asarray(sc["phi"](jnp.asarray(c)), np.float64) for c in np.array_split(gv, 8)])
    vr, fr = welded_mt(sc, delta / 4)
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(os.path.join(tmp, "in.npz"), sign=np.where(s < 0, -1.0, 1.0), GV=gv, nx=n[0], ny=n[1], nz=n[2],
                 VR=vr, FR=fr)
        here = os.path.dirname(os.path.abspath(__file__))
        python = os.environ.get("DC_SDF_PYTHON", os.path.join(here, "..", "dcsdf_env", "bin", "python"))
        subprocess.run([python, os.path.join(here, "dc_mesh.py"), os.path.join(tmp, "in.npz"),
                        os.path.join(tmp, "out.npz")], check=True)
        out = np.load(os.path.join(tmp, "out.npz"))
        verts, quads = out["V"], out["F"]
    d02 = np.linalg.norm(verts[quads[:, 0]] - verts[quads[:, 2]], axis=1)
    d13 = np.linalg.norm(verts[quads[:, 1]] - verts[quads[:, 3]], axis=1)
    a = d02 <= d13
    faces = np.concatenate([quads[a][:, [0, 1, 2]], quads[a][:, [0, 2, 3]],
                            quads[~a][:, [0, 1, 3]], quads[~a][:, [1, 2, 3]]])
    return verts, faces


def viz_surface(sc, model, h):
    """The zero level set of the SDF at spacing size/64, welded, oriented, attached to the trilinear basis.

    ``VIZ_MESH`` picks the extraction: "mt" marching tetrahedra, "dc" dual contouring of signed distance data.
    """
    delta = float(sc["size"][0]) / 64
    if VIZ_MESH == "dc":
        verts, faces = dc_surface(sc, delta)
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    else:
        verts, faces = welded_mt(sc, delta)
    faces = outward(sc["phi"], verts, faces)
    nodes, basis, fallbacks = attach_points(model, verts, sc["lo"], h)
    print(f"viz surface: {len(verts)} vertices, {len(faces)} faces, {fallbacks} attachment fallbacks",
          file=sys.stderr, flush=True)
    return verts, faces, nodes, basis


MATERIAL = MaterialParams(mu=jnp.asarray(E / (2 * (1 + NU))), lam=jnp.asarray(E * NU / ((1 + NU) * (1 - 2 * NU))),
                          density=jnp.asarray(RHO))


def scene(name):
    if name == "bowl":
        side, s0 = 0.3, 0.3 / 7
        lo = np.array([-0.15, -0.15, 0.05])
        return dict(lo=lo, size=np.full(3, side), s0=s0, phi=sdf.box(tuple(lo + side / 2), (side / 2,) * 3),
                    colliders=[{"kind": "sphere", "center": (0.0, 0.0, 0.9), "radius": 0.9, "outside": False}],
                    mesh="kuhn", coarse_cells=1, split=False, subcell=None)
    if name == "gyroid":
        lo = np.array([0.0, 0.0, 0.05])
        gyroid = sdf.sheet_gyroid(1.0, 0.3)

        body = sdf.intersection(lambda x: gyroid(x - lo), sdf.box(tuple(lo + 0.5), (0.5,) * 3))
        return dict(lo=lo, size=np.ones(3), s0=1 / 32, phi=body,
                    colliders=[{"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": 0.0}],
                    mesh="gyroid", coarse_cells=0, split=True, subcell=64)
    raise ValueError(name)


def constants(sc):
    d_hat = 0.15 * sc["s0"]
    return d_hat, 0.01 * sc["s0"] / DT, 100.0 * RHO * sc["s0"] / (6.0 * DT * DT * d_hat)


def probes(sc, count=2000, seed=0):
    rng = np.random.default_rng(seed)
    pts = sc["lo"] + sc["size"] * rng.uniform(0.02, 0.98, (count * 20, 3))
    inside = pts[np.asarray(sc["phi"](jnp.asarray(pts))) < -1e-3]
    return inside[:count]


def run_trilinear(name, res, tol):
    sc = scene(name)
    d_hat, eps_v, kappa_a = constants(sc)
    h = float(sc["size"][0]) / res
    depth = 2 if sc["subcell"] is None else max(0, int(round(math.log2(sc["subcell"] * h))))
    t0 = time.perf_counter()
    model = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], h, depth=depth, split_pieces=sc["split"])
    samples = surface_samples(sc["phi"], model, sc["lo"], h, h / 4)
    dense = surface_samples(sc["phi"], model, sc["lo"], h, h / 16)
    guards = guard_points(sc["phi"], model, sc["lo"], h, depth=2)
    build_seconds = time.perf_counter() - t0
    contact = SurfaceContact(samples, Colliders.make(sc["colliders"]), d_hat=d_hat, kappa_area=kappa_a,
                             guards=guards, friction=MU_F, eps_v=eps_v, separation=1e-4 * d_hat)
    problem = Problem(model, MATERIAL, (0, 0, G), fixed=np.zeros(model.num_nodes, bool), dt=DT, contact=contact)
    mass = model.mass_weight * RHO
    com_rest = (mass @ model.points) / mass.sum()
    u, v = np.zeros(model.rest.shape), np.zeros(model.rest.shape)
    rec = dict(com=[], seconds=[], newton=0, cg=0, truncations=0, stalled=0, worst=0.0, min_gap=np.inf, pen=0)
    options = NewtonOptions(tol=tol, max_newton=500, cg_max=10000)
    if DUMP:
        vverts, vfaces, vnodes, vbasis = viz_surface(sc, model, h)
        frames = [vverts.copy()]
    for step in range(STEPS):
        report = problem.solve(u, u + DT * v, options, warm_up=(step == 0), u_prev=u)
        if not report.converged:
            raise RuntimeError(f"{name} trilinear res {res}: step {step} did not converge (ratio {report.ratio:.2e})")
        v, u = (report.u - u) / DT, report.u
        uq = np.einsum("qk,qki->qi", model.basis, u[model.point_nodes])
        rec["com"].append(float(com_rest[2] + (mass @ uq[:, 2]) / mass.sum()))
        if step > 0:
            rec["seconds"].append(report.seconds)
        rec["newton"] += report.newton_iterations
        rec["cg"] += report.cg_iterations
        rec["truncations"] += report.truncations
        rec["stalled"] += int(report.stalled)
        rec["worst"] = max(rec["worst"], report.ratio)
        a = audit(contact, dense, u)
        rec["min_gap"], rec["pen"] = min(rec["min_gap"], a["min_gap"]), rec["pen"] + a["penetrating"]
        if DUMP:
            frames.append(vverts + np.einsum("pk,pki->pi", vbasis, u[vnodes]))
        print(f"step {step} newton {report.newton_iterations} cg {report.cg_iterations} active {report.active} "
              f"stalled {int(report.stalled)} ratio {report.ratio:.1e} s {report.seconds:.2f} gap {a['min_gap']:.2e}",
              file=sys.stderr, flush=True)
    if DUMP:
        save_bundle(f"{DUMP}_{name}_trilinear_{res}.npz", frames, vfaces, sc)
    p = probes(sc)
    nodes, basis, fallbacks = attach_points(model, p, sc["lo"], h)
    values = np.einsum("pk,pki->pi", basis, u[nodes])
    return dict(scene=name, kind="trilinear", res=res, nodes=model.num_nodes, points=model.num_points,
                samples=samples.count, guards=guards.count, audit_samples=dense.count, area=samples.area(), build_seconds=build_seconds,
                steps=STEPS, newton=rec["newton"], cg=rec["cg"], truncations=rec["truncations"], stalled_steps=rec["stalled"],
                worst_ratio=rec["worst"], step_seconds=float(np.median(rec["seconds"])),
                total_seconds=float(np.sum(rec["seconds"])), com=rec["com"], min_gap=float(rec["min_gap"]),
                penetrating=int(rec["pen"]), probe_fallbacks=fallbacks, probes=values.tolist())


def boundary_area_per_vertex(rest, tets):
    faces = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    key = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    boundary = faces[counts[inverse.reshape(-1)] == 1]
    x = rest[boundary]
    area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum()
    verts = np.unique(boundary)
    return area / len(verts), verts, area


def run_newton_mk(name, res, tol, mesh_dir):
    from diff_vbd.solver.newton_mk.options import NewtonMkOptions
    from diff_vbd.solver.newton_mk.solver import NewtonMkSolver

    sc = scene(name)
    d_hat, eps_v, kappa_a = constants(sc)
    if sc["mesh"] == "kuhn":
        rest, tets = kuhn_box(res + 1, res + 1, res + 1, float(sc["size"][0]) / res)
        rest = rest + sc["lo"]
        dropped = 0
    else:
        sys.path.insert(0, mesh_dir + "/..")
        from gyroid_newton_mk import load_mesh
        rest, tets, dropped = load_mesh(mesh_dir, res)
        rest = rest + sc["lo"]
        x = rest[tets]
        det = np.linalg.det(np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=-1))
        tets[det < 0] = tets[det < 0][:, [0, 2, 1, 3]]
    area_per_vertex, surface, area = boundary_area_per_vertex(rest, tets)
    kappa = kappa_a * area_per_vertex
    problem = assemble_problem(jnp.asarray(rest), jnp.asarray(tets), jnp.ones((rest.shape[0],)), dt=DT,
                               external_acceleration=(0.0, 0.0, G), mu=float(MATERIAL.mu), lam=float(MATERIAL.lam),
                               density=RHO, colliders=sc["colliders"], contact_model="cubic", contact_d_hat=d_hat,
                               contact_kappa=kappa, contact_friction_mu=MU_F, contact_eps_v=eps_v)
    mass = np.asarray(problem.topology.mass)
    state = SimulationState(position=jnp.asarray(rest), velocity=jnp.zeros((rest.shape[0], 3)), time=jnp.asarray(0.0))
    solver = NewtonMkSolver(NewtonMkOptions(coarse_cells=sc["coarse_cells"], stop_ratio=tol, round_off_ratio=1e-12,
                                            max_newton_passes=1000, max_cg=2000, single_precision_pcg=False))
    carry = solver.init_carry(problem, state)
    colliders = Colliders.make(sc["colliders"]).arrays()
    com, seconds, newton, cg, min_gap = [], [], 0, 0, np.inf
    if DUMP:
        faces = np.concatenate([tets[:, [0, 2, 1]], tets[:, [0, 1, 3]], tets[:, [0, 3, 2]], tets[:, [1, 2, 3]]])
        _, inv, cnt = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
        bfaces = faces[cnt[inv.reshape(-1)] == 1]  # positively oriented tets: these faces point outward
        bverts, bfaces = np.unique(bfaces, return_inverse=True)
        bfaces = bfaces.reshape(-1, 3)
        frames = [rest[bverts].copy()]
    for step in range(STEPS):
        t0 = time.perf_counter()
        result = solver.step(problem, state, carry)
        jax.block_until_ready(result.state.position)
        if step > 0:
            seconds.append(time.perf_counter() - t0)
        state, carry, problem = result.state, result.carry, result.problem
        newton += solver.last_report.passes
        cg += solver.last_report.cg_iterations
        x = np.asarray(state.position)
        com.append(float(mass @ x[:, 2] / mass.sum()))
        if DUMP:
            frames.append(x[bverts].copy())
        min_gap = min(min_gap, float(np.asarray(signed_distances(colliders, jnp.asarray(x[surface]))).min()))
    if DUMP:
        save_bundle(f"{DUMP}_{name}_newton_mk_{res}.npz", frames, bfaces, sc)
    u = np.asarray(state.position) - rest
    sys.path.insert(0, mesh_dir + "/..")
    import gyroid_study as gs  # evaluate_tets: barycentric in the best-containing tet
    values, worst = gs.evaluate_tets(rest, tets, u, probes(sc))
    return dict(scene=name, kind="newton_mk", res=res, nodes=int(rest.shape[0]), tets=int(tets.shape[0]),
                dropped_degenerate=dropped, kappa=kappa, surface_area=area, newton=newton, cg=cg,
                step_seconds=float(np.median(seconds)), total_seconds=float(np.sum(seconds)), com=com,
                steps=STEPS, min_gap=float(min_gap), penetrating=int(min_gap < 0), worst_barycentric=worst, probes=values.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=["bowl", "gyroid"], required=True)
    parser.add_argument("--kind", choices=["trilinear", "newton_mk"], required=True)
    parser.add_argument("--res", type=int, nargs="+", required=True)
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--mesh-dir", default="../p1/meshes")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dump", default=None, help="path prefix for per-step render bundles (research/viz format)")
    parser.add_argument("--viz-mesh", choices=["mt", "dc"], default="mt",
                        help="rendered trilinear surface: marching tetrahedra or dual contouring of SDF data")
    args = parser.parse_args()
    global DUMP, VIZ_MESH
    DUMP = args.dump
    VIZ_MESH = args.viz_mesh
    for res in args.res:
        row = (run_trilinear(args.scene, res, args.tol) if args.kind == "trilinear"
               else run_newton_mk(args.scene, res, args.tol, args.mesh_dir))
        d_hat, eps_v, kappa_a = constants(scene(args.scene))
        row.update(device=str(jax.devices()[0]), tol=args.tol, d_hat=d_hat, kappa_area=kappa_a, eps_v=eps_v)
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: (v[-1] if k == "com" else v) for k, v in row.items() if k != "probes"}), flush=True)


if __name__ == "__main__":
    main()
