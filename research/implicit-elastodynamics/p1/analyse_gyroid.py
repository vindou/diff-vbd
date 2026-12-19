"""Analyse gyroid_study.py output: reaction force, energy and L2 errors against a common reference.

Reference for scalars: per discretisation, fit f(h) = f* + C h^p through its three finest runs (h need not be in ratio
2; p is found by bisection), then average the two f*. Their difference is printed as the reference's uncertainty.
L2: RMS over the material samples of (u - u_ref) / RMS(u_ref), u_ref = the finest trilinear run (the SDF geometry is
exact; the tet geometry converges to it from below).
"""

import json
import sys

import numpy as np


def extrapolate(h, f):
    (h1, h2, h3), (f1, f2, f3) = h[-3:], f[-3:]  # coarse to fine

    def residual(p):
        return (f1 - f2) / (f2 - f3) - (h1**p - h2**p) / (h2**p - h3**p)

    lo, hi = 0.2, 6.0
    if residual(lo) * residual(hi) > 0:
        return float("nan"), float("nan")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(lo) * residual(mid) <= 0:
            hi = mid
        else:
            lo = mid
    p = 0.5 * (lo + hi)
    c = (f2 - f3) / (h2**p - h3**p)
    return f3 - c * h3**p, p


def main(path, t_wall=0.0626):
    rows = [json.loads(line) for line in open(path)]
    kinds = {}
    for r in rows:
        kinds.setdefault(r["kind"], []).append(r)
    for k in kinds:
        kinds[k].sort(key=lambda r: -1.0 / r["res"])  # coarse to fine
    refs = {}
    for q in ("reaction", "elastic"):
        ext = {}
        for k, rs in kinds.items():
            if len(rs) >= 3:
                ext[k] = extrapolate(np.array([1.0 / r["res"] for r in rs]), np.array([r[q] for r in rs]))
        refs[q] = float(np.nanmean([e[0] for e in ext.values()]))
        print(f"{q}: " + ", ".join(f"{k} -> {e[0]:.6g} (p = {e[1]:.2f})" for k, e in ext.items())
              + f"; reference {refs[q]:.6g}")
    ref_row = kinds["trilinear"][-1]
    u_ref = np.asarray(ref_row["samples"])
    rms = np.sqrt(np.mean(np.sum(u_ref**2, axis=1)))
    print(f"L2 reference: trilinear res {ref_row['res']}\n")
    print("kind res h/t nodes points | reaction err | energy err | L2 err | s | Newton | CG | extra")
    table = []
    for k, rs in kinds.items():
        for r in rs:
            u = np.asarray(r["samples"])
            l2 = None if r is ref_row else float(np.sqrt(np.mean(np.sum((u - u_ref) ** 2, axis=1))) / rms)
            row = dict(kind=k, res=r["res"], h_over_t=(1.0 / r["res"]) / t_wall, nodes=r["nodes"], points=r["points"],
                       reaction_err=abs(r["reaction"] - refs["reaction"]) / abs(refs["reaction"]),
                       energy_err=abs(r["elastic"] - refs["elastic"]) / abs(refs["elastic"]), l2_err=l2,
                       seconds=r["seconds"], newton=r["newton"], cg=r["cg"], converged=r["converged"])
            extra = (f"vol {r['volume']:.4f}, min occ {r.get('min_occupied', float('nan')):.1e}, "
                     f"<1% cells {r.get('cells_below_1pct', '-')}" if k == "trilinear"
                     else f"vol {r['volume']:.4f}, worst bary {r['worst_barycentric']:.2f}")
            table.append(row)
            print(f"  {k:9s} {r['res']:4d} {row['h_over_t']:5.2f} {r['nodes']:7d} {r['points']:8d} | "
                  f"{row['reaction_err']:.2e} | {row['energy_err']:.2e} | {'ref' if l2 is None else f'{l2:.2e}'} | "
                  f"{r['seconds']:.2f} | {r['newton']} | {r['cg']} | {extra}{'' if r['converged'] else ' NOT CONVERGED'}")
    json.dump(dict(reference=refs, rows=table), open(path.replace(".jsonl", "_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
