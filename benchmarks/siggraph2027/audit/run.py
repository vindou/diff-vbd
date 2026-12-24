"""Audit the saved trajectory of a result package: ``python -m benchmarks.siggraph2027.audit.run PACKAGE --out FILE``.

Every saved frame is audited statically (``collision.audit_static``): surface intersections, minimum
separation between and within bodies, collider penetration, inverted tets. The scene is rebuilt from
its id and checked against the content hash in the package's manifest. The package is not modified;
the audit goes to ``--out`` as JSON: one record per frame and a summary.

This audits step-end configurations only. It says nothing about the path between them: the swept
audit of accepted Newton updates (``collision.audit_swept``) needs the solver's iterates.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from benchmarks.siggraph2027 import scene as scene_module
from benchmarks.siggraph2027.audit import collision


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("package")
    parser.add_argument("--out", required=True)
    parser.add_argument("--radius-dhat", type=float, default=3.0, help="separation search radius in units of the scene's d_hat")
    parser.add_argument("--every", type=int, default=1, help="audit every Nth frame")
    arguments = parser.parse_args(argv)
    package = Path(arguments.package)
    manifest = json.loads((package / "manifest.json").read_text())
    scene = scene_module.build(manifest["scene"]["scene_id"])
    if scene.content_hash() != manifest["scene"]["content_hash"]:
        raise SystemExit("the rebuilt scene's content hash differs from the package's")
    positions = np.load(package / "trajectory.npz")["positions"]
    mesh = collision.Surface(scene.tets)
    d_hat = float(scene.contact["d_hat"])
    start, frames = time.time(), []
    for index in range(0, len(positions), arguments.every):
        report = collision.audit_static(positions[index], scene.tets, rest_positions=scene.rest_positions, colliders=scene.colliders,
                                        radius=arguments.radius_dhat * d_hat, surface_data=mesh)
        report.pop("intersecting_pairs") if report["intersections"] == 0 else None
        frames.append(dict(frame=index, **report))

    def smallest(key):
        values = [frame[key] for frame in frames if frame[key] is not None]
        return min(values) if values else None

    collider_minimum = [min(frame["colliders"][k]["minimum_signed_distance"] for frame in frames) for k in range(len(scene.colliders))]
    summary = dict(
        run_id=manifest["run_id"], scene_id=scene.scene_id, solver_commit=manifest["repository"]["commit"], frames=len(frames),
        d_hat=d_hat, search_radius=arguments.radius_dhat * d_hat,
        frames_with_intersections=sum(frame["intersections"] > 0 for frame in frames),
        intersections_worst_frame=max(frame["intersections"] for frame in frames),
        minimum_separation_inter_body=smallest("minimum_separation_inter_body"),
        minimum_separation_self=smallest("minimum_separation_self"),
        collider_minimum_signed_distance=collider_minimum,
        frames_with_collider_penetration=sum(any(c["penetrating_vertices"] > 0 for c in frame["colliders"]) for frame in frames),
        minimum_jacobian=min(frame["minimum_jacobian"] for frame in frames),
        frames_with_inverted_tets=sum(frame["inverted_tets"] > 0 for frame in frames),
        exact_predicate_rows=sum(frame["exact_predicate_rows"] for frame in frames), audit_seconds=time.time() - start)
    Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
    Path(arguments.out).write_text(json.dumps(dict(summary=summary, frames=frames), indent=1) + "\n")
    print("AUDIT " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
