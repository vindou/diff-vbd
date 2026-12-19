"""Analyse drop_study.py output: accuracy against a common reference, cost, audit.

Reference: the finest run of each kind. The table is printed against both, and their difference is the reference's
uncertainty.
- com err: max over the 60 steps of |COM height - reference COM height|, in metres.
- probe err: RMS over 2000 interior probes of the final displacement error, divided by the RMS of the reference's
  final displacement with its mean removed (the deformation, not the fall).
"""

import json
import sys

import numpy as np


def main(path):
    rows = [json.loads(line) for line in open(path)]
    finest = {k: max((r for r in rows if r["kind"] == k), key=lambda r: r["res"]) for k in ("trilinear", "newton_mk")}
    out = []
    for ref_kind, ref in finest.items():
        com_ref = np.asarray(ref["com"])
        p_ref = np.asarray(ref["probes"])
        scale = np.sqrt(np.mean(np.sum((p_ref - p_ref.mean(0)) ** 2, axis=1)))
        print(f"\nreference: {ref_kind} res {ref['res']} (deformation RMS {scale:.3e} m, final COM {com_ref[-1]:.6f})")
        print("kind       res   nodes | com err   | probe err | min gap   | pen | Newton | CG     | ms/step")
        for r in sorted(rows, key=lambda r: (r["kind"], r["res"])):
            com_err = float(np.max(np.abs(np.asarray(r["com"]) - com_ref)))
            p_err = float(np.sqrt(np.mean(np.sum((np.asarray(r["probes"]) - p_ref) ** 2, axis=1))) / scale)
            tag = "ref" if r is ref else f"{com_err:.2e}"
            print(f"{r['kind']:10s} {r['res']:3d} {r['nodes']:7d} | {tag:9s} | {p_err:.2e}  | {r['min_gap']:.2e} | "
                  f"{r['penetrating']:3d} | {r['newton']:6d} | {r['cg']:6d} | {1e3 * r['step_seconds']:.2f}")
            out.append(dict(reference=f"{ref_kind}{ref['res']}", kind=r["kind"], res=r["res"], nodes=r["nodes"],
                            com_err=com_err, probe_err=p_err, min_gap=r["min_gap"], penetrating=r["penetrating"],
                            newton=r["newton"], cg=r["cg"], step_ms=1e3 * r["step_seconds"]))
    json.dump(out, open(path.replace(".jsonl", "_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
