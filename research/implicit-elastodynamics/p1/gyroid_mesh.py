"""Tetrahedral meshes of the sheet-gyroid cube for the P1 study: marching cubes (scikit-image) + fTetWild
(wildmeshing-toolkit 2.0, default) or TetGen (via `tetgen`; its meshes keep the marching-cubes slivers, see the log).

The sheet gyroid {|g| <= c} with period 1 intersected with the unit cube, c = 0.3 (wall thickness t ~ 0.063). The SDF is
sampled on a grid of spacing delta padded beyond the cube, marching cubes extracts the zero level set (a watertight
surface; the cube faces are exact planes because the box term is zero there), and TetGen fills it (quality bound
``minratio``, ``maxvolume`` ~ delta^3). The tet mesh therefore approximates the geometry at resolution delta: its
geometric error is part of the tet discretisation error, as it would be in practice.

Runs in its own environment (numpy, scikit-image, tetgen) without JAX; the SDF is re-implemented here in NumPy with the
same formula as diff_vbd.solver.implicit.sdf (checked against it in gyroid_study.py).

Usage: mesh-env/bin/python gyroid_mesh.py --delta 32 48 64 96 --out-dir meshes
"""

import argparse
import json
import os
import time

import numpy as np
import pyvista as pv
import tetgen
from skimage.measure import marching_cubes

PERIOD, C = 1.0, 0.3
MESHER = "tetwild"


def phi(p):
    k = 2 * np.pi / PERIOD
    x, y, z = k * p[..., 0], k * p[..., 1], k * p[..., 2]
    g = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    gyroid = (np.abs(g) - C) / (np.sqrt(3.0) * k)
    q = np.abs(p - 0.5) - 0.5
    m = np.maximum(q, 0.0)
    box = np.sqrt(np.sum(m * m, axis=-1)) + np.minimum(q.max(axis=-1), 0.0)
    return np.maximum(gyroid, box)


def mesh(n):
    delta = 1.0 / n
    t0 = time.perf_counter()
    # TetGen needs a half-cell offset (phi = 0 exactly on the cube faces gives degenerate triangles), but the offset
    # insets the faces inside thin walls; fTetWild accepts degenerate input, so it gets the aligned grid
    ticks = (np.arange(-2, n + 3) + (0.5 if MESHER == "tetgen" else 0.0)) * delta
    grid = np.stack(np.meshgrid(ticks, ticks, ticks, indexing="ij"), -1)
    values = phi(grid)
    verts, faces, _, _ = marching_cubes(values, level=0.0, spacing=(delta, delta, delta))
    verts = verts + ticks[0]
    t1 = time.perf_counter()
    extra = {}
    if MESHER == "tetwild":
        # fTetWild (wildmeshing-toolkit, memory route): robust to the marching-cubes surface's poor triangles
        import wildmeshing as wm

        diag = float(np.linalg.norm(verts.max(0) - verts.min(0)))
        meshes, report = wm.tetwild(
            dict(application="tetwild", input=["s"], write_vtu=False, filter="tracked", length_rel=delta / diag,
                 eps_rel=1e-3, num_threads=16),
            dict(s={"V": verts, "cells": {"triangle": {"connectivity": faces.astype(np.int64)}}}))
        nodes = np.asarray(meshes["mesh"]["V"], dtype=np.float64)
        elems = np.asarray(meshes["mesh"]["cells"]["tetrahedron"]["connectivity"], dtype=np.int64)
        used, elems = np.unique(elems, return_inverse=True)
        nodes, elems = nodes[used], elems.reshape(-1, 4)
        # fTetWild keeps the surface within its envelope (eps_rel * diagonal ~ 1.7e-3), not on it: snap vertices that
        # are that close to a cube face back onto the face, so the plates' Dirichlet data apply to the real faces
        band = 2.0 * 1e-3 * diag
        snapped = 0
        for axis in range(3):
            for plane in (0.0, 1.0):
                near = np.abs(nodes[:, axis] - plane) < band
                snapped += int(near.sum())
                nodes[near, axis] = plane
        extra_snap = snapped
        extra = dict(tetwild_max_energy=float(report["max_energy"]), snapped_to_faces=extra_snap)
    else:
        # clean the marching-cubes surface: merge near-duplicate vertices, drop degenerate triangles
        surface = pv.PolyData(verts, np.hstack([np.full((faces.shape[0], 1), 3), faces]).astype(np.int64))
        surface = surface.clean(tolerance=1e-3 * delta, absolute=True).triangulate()
        cell_areas = surface.compute_cell_sizes(length=False, volume=False)["Area"]
        surface = surface.extract_cells(np.flatnonzero(cell_areas > 1e-6 * delta**2)).extract_surface().clean()
        tg = tetgen.TetGen(surface)
        nodes, elems = tg.tetrahedralize(order=1, minratio=1.5, mindihedral=12.0, maxvolume=delta**3, quality=True,
                                         opt_iterations=10, optmaxdihedral=165.0, verbose=0)[:2]
    t2 = time.perf_counter()
    nodes = np.asarray(nodes, dtype=np.float64)
    elems = np.asarray(elems, dtype=np.int64)
    x = nodes[elems]
    dm = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=-1)
    det = np.linalg.det(dm)
    flip = det < 0  # orientation does not matter for |det|, but report it
    volume = float(np.sum(np.abs(det)) / 6.0)
    # quality: min dihedral angle and volume / (mean edge)^3 normalised to 1 for the regular tet
    edges = np.stack([x[:, a] - x[:, b] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))], 1)
    mean_edge = np.linalg.norm(edges, axis=-1).mean(axis=1)
    shape = (np.abs(det) / 6.0) / (mean_edge**3 / (6 * np.sqrt(2)))
    faces_n = []
    for opp in range(4):
        idx = [i for i in range(4) if i != opp]
        n_ = np.cross(x[:, idx[1]] - x[:, idx[0]], x[:, idx[2]] - x[:, idx[0]])
        side = np.sign(np.einsum("ti,ti->t", n_, x[:, opp] - x[:, idx[0]]))
        faces_n.append(-side[:, None] * n_ / np.linalg.norm(n_, axis=1, keepdims=True))  # outward
    dihedral = []
    for a in range(4):
        for b in range(a + 1, 4):
            dihedral.append(np.degrees(np.pi - np.arccos(np.clip(np.einsum("ti,ti->t", faces_n[a], faces_n[b]), -1, 1))))
    dihedral = np.stack(dihedral, 1)
    return dict(n=n, delta=delta, surface_vertices=int(verts.shape[0]), surface_triangles=int(faces.shape[0]),
                nodes=int(nodes.shape[0]), tets=int(elems.shape[0]), volume=volume, flipped=int(flip.sum()),
                min_abs_det=float(np.abs(det).min()), min_dihedral_deg=float(dihedral.min()),
                min_shape=float(shape.min()), p1_shape=float(np.percentile(shape, 1)), mesher=MESHER, **extra, marching_seconds=t1 - t0, mesher_seconds=t2 - t1), nodes, elems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delta", type=int, nargs="+", required=True, help="cells per unit length")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mesher", choices=["tetwild", "tetgen"], default="tetwild")
    args = parser.parse_args()
    global MESHER
    MESHER = args.mesher
    os.makedirs(args.out_dir, exist_ok=True)
    for n in args.delta:
        try:
            info, nodes, elems = mesh(n)
        except RuntimeError as error:  # e.g. TetGen rejecting a surface that marching cubes could not resolve
            print(json.dumps(dict(n=n, error=str(error))), flush=True)
            continue
        np.savez(os.path.join(args.out_dir, f"gyroid_{MESHER}_{n}.npz"), rest=nodes, tets=elems)
        with open(os.path.join(args.out_dir, "meshes.jsonl"), "a") as f:
            f.write(json.dumps(info) + "\n")
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
