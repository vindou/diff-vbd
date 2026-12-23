"""Iteration 227: where the bowl's audit penetration under the multigrid path comes from.

Wraps contact_study's audit: per step, also the min gap over the solver's constraint points (samples and guards) and,
for the worst audit sample, its cell, its nearest constraint point and the gaps of the guards of that cell. Dumps u at
the first penetrating step. Run through drop_gpu.py (same flags as run_it226).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
import contact_study as cs
from diff_vbd.solver.implicit import contact as contact_lib
from scipy.spatial import cKDTree

_audit = cs.audit
state = dict(step=0, dumped=False)
OUT = os.environ.get("DIAG227_OUT", "diag227")


def audit(contact, dense, u):
    a = _audit(contact, dense, u)
    kp, kn, kb = contact.constraint_points()
    dev = dict(nodes=kn, basis=kb, points=kp)
    xk = np.asarray(contact_lib.sample_positions({k: np.asarray(v) for k, v in dev.items()}, u))
    dk = np.asarray(contact_lib.signed_distances(contact.colliders.arrays(), xk))
    ddev = dict(nodes=dense.nodes, basis=dense.basis, points=dense.points)
    xd = np.asarray(contact_lib.sample_positions(ddev, u))
    dd = np.asarray(contact_lib.signed_distances(contact.colliders.arrays(), xd))
    worst = int(np.argmin(dd))
    dist, near = cKDTree(xk).query(xd[worst], k=8)
    same_elem = [int(i) for i in near if set(kn[i]) == set(dense.nodes[worst])]
    row = dict(step=state["step"], audit_min=float(dd.min()), audit_pen=int((dd < 0).sum()),
               constraint_min=float(dk.min()), constraint_pen=int((dk < 0).sum()), n_constraint=int(dk.size),
               n_samples=int(contact.samples.count), worst_point=dense.points[worst].tolist(),
               worst_nodes=sorted(int(x) for x in dense.nodes[worst]),
               near_dist=dist.tolist(), near_gap=dk[near].tolist(), near_same_element=same_elem,
               sep=float(contact.separation))
    print("DIAG " + json.dumps(row), file=sys.stderr, flush=True)
    if row["audit_pen"] > 0 and not state["dumped"]:
        np.savez(f"{OUT}_step{state['step']}.npz", u=u, xd=xd, dd=dd, xk=xk, dk=dk)
        state["dumped"] = True
    state["step"] += 1
    return a


cs.audit = audit
sys.argv = [sys.argv[0]] + sys.argv[1:]
import drop_gpu  # noqa: E402
drop_gpu.cs.audit = audit
drop_gpu.main()
