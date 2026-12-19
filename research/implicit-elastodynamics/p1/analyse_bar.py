"""Analyse bar_study.py output: errors against a common reference, against nodes and wall-clock.

Reference: for scalar quantities (tip z, tip x, elastic energy), Richardson extrapolation from the three finest runs
of each discretisation (order p fitted from the three values: p = log2((a-b)/(b-c))). The two discretisations'
extrapolations must agree; their difference is printed as the reference's own uncertainty, and their mean is used.
Displacement L2 error: RMS over the 2000 sample points of (u - u_ref), relative to the RMS of u_ref, where u_ref is the
finest run of the discretisation judged more accurate by the tip extrapolation (stated in the output).
"""

import json
import sys

import numpy as np


def load(path):
    return [json.loads(line) for line in open(path)]


def richardson(values):
    a, b, c = values[-3:]
    ratio = (a - b) / (b - c)
    p = np.log2(ratio) if ratio > 0 else float("nan")
    return c + (c - b) / (2**p - 1), p


def main(static_path, dynamic_path):
    out = {}
    for mode, path in (("static", static_path), ("dynamic", dynamic_path)):
        rows = load(path)
        by_kind = {}
        for r in rows:
            by_kind.setdefault(r["kind"], []).append(r)
        for kind in by_kind:
            by_kind[kind].sort(key=lambda r: r["res"])

        def scalars(r):
            if mode == "static":
                return dict(tip_z=r["tip"][2], tip_x=r["tip"][0], elastic=r["elastic"])
            last = r["steps"][-1]
            return dict(tip_z=last["tip"][2], tip_x=last["tip"][0], elastic=last["elastic"])

        refs = {}
        for q in ("tip_z", "tip_x", "elastic"):
            ext = {k: richardson([scalars(r)[q] for r in v]) for k, v in by_kind.items() if len(v) >= 3}
            refs[q] = float(np.mean([e[0] for e in ext.values()]))
            print(f"[{mode}] {q}: " + ", ".join(f"{k} extrapolated {e[0]:.6f} (order {e[1]:.2f})" for k, e in ext.items())
                  + f" -> reference {refs[q]:.6f}")
        best_kind = min(by_kind, key=lambda k: abs(scalars(by_kind[k][-1])["tip_z"] - refs["tip_z"]))
        key = "samples" if mode == "static" else "final_samples"
        u_ref = np.asarray(by_kind[best_kind][-1][key])
        rms_ref = np.sqrt(np.mean(np.sum(u_ref**2, axis=1)))
        print(f"[{mode}] L2 reference field: {best_kind} res {by_kind[best_kind][-1]['res']}")
        table = []
        for kind, runs in by_kind.items():
            for r in runs:
                s = scalars(r)
                u = np.asarray(r[key])
                l2 = float(np.sqrt(np.mean(np.sum((u - u_ref) ** 2, axis=1))) / rms_ref)
                if mode == "static":
                    seconds, newton, cg = r["seconds"], r["newton"], r["cg"]
                else:
                    seconds = sum(x["seconds"] for x in r["steps"]) / len(r["steps"])
                    newton = sum(x["newton"] for x in r["steps"]) / len(r["steps"])
                    cg = sum(x["cg"] for x in r["steps"]) / len(r["steps"])
                row = dict(kind=kind, res=r["res"], nodes=r["nodes"], points=r["points"],
                           tip_z_err=abs(s["tip_z"] - refs["tip_z"]) / abs(refs["tip_z"]),
                           energy_err=abs(s["elastic"] - refs["elastic"]) / abs(refs["elastic"]),
                           l2_err=l2 if not (kind == best_kind and r is runs[-1]) else None,
                           seconds=seconds, newton=newton, cg=cg)
                table.append(row)
        print(f"\n[{mode}] kind res nodes | tip_z err | energy err | L2 err | seconds{'/step' if mode == 'dynamic' else ''}"
              " | Newton | CG")
        for row in table:
            l2 = "ref" if row["l2_err"] is None else f"{row['l2_err']:.2e}"
            print(f"  {row['kind']:9s} {row['res']:4d} {row['nodes']:7d} | {row['tip_z_err']:.2e} | "
                  f"{row['energy_err']:.2e} | {l2} | {row['seconds']:.3f} | {row['newton']:.1f} | {row['cg']:.0f}")
        out[mode] = dict(reference=refs, l2_reference=best_kind, rows=table)
        print()
    json.dump(out, open("bar_analysis.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
