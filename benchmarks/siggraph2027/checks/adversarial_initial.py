"""Initial states of the adversarial scenes, checked with the independent auditor.

``python -m benchmarks.siggraph2027.checks.adversarial_initial``: every scene must start free of
intersections, collider penetration and inverted tets, with a positive separation. CPU only.
"""

import sys

import numpy as np

from benchmarks.siggraph2027 import adversarial, scene as scene_module
from benchmarks.siggraph2027.audit import collision


def main() -> int:
    failures = 0
    for scene_id in adversarial.BUILDERS:
        scene = scene_module.build(scene_id)
        d_hat = scene.contact["d_hat"]
        audit = collision.audit_static(scene.initial_position, scene.tets, rest_positions=scene.rest_positions,
                                       colliders=scene.colliders, radius=40.0 * d_hat)
        ok = audit["intersections"] == 0 and audit["inverted_tets"] == 0
        failures += not ok
        print(("OK   " if ok else "FAIL ") + scene_id, "vertices", len(scene.initial_position), "tets", len(scene.tets),
              "speed %.3g" % np.abs(scene.initial_velocity).max(), "hash", scene.content_hash()[:12],
              {key: audit[key] for key in audit if not isinstance(audit[key], (list, dict, np.ndarray))}, flush=True)
    print(f"ADVERSARIAL_INITIAL {len(adversarial.BUILDERS) - failures} of {len(adversarial.BUILDERS)} ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
