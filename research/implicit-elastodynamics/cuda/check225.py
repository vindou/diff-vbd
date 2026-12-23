"""Iteration 225: the package's multigrid.coarse_space on the timed gyroid models, against mg223/mg224's script version."""
import json, math, sys, time
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import contact_study as cs
from compress import compress
import numpy as np
from diff_vbd.solver.implicit.grid import build_trilinear
from diff_vbd.solver.implicit.multigrid import coarse_space, match_coarse_model, nested_transfer

sc = cs.scene("gyroid")
for res in (16, 32):
    h = float(sc["size"][0]) / res
    depth = lambda hh: 2 if sc["subcell"] is None else max(0, int(round(math.log2(sc["subcell"] * hh))))
    m = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], h, depth=depth(h), split_pieces=sc["split"])
    cm, _ = compress(m, 3)
    t0 = time.perf_counter(); s2 = coarse_space(cm, sc["lo"], h, 2); s4 = coarse_space(cm, sc["lo"], h, 4)
    t = nested_transfer(s2.prolongation, s4.prolongation); dt = time.perf_counter() - t0
    m2 = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], 2 * h, depth=depth(2 * h), split_pieces=sc["split"])
    c2, _ = compress(m2, 3)
    mp, mixed = match_coarse_model(cm, s2, c2, sc["lo"], 2 * h)
    print(json.dumps(dict(res=res, fine_nodes=cm.num_nodes, coarse2=s2.num_nodes, coarse4=s4.num_nodes,
                          model2_nodes=c2.num_nodes, mixed=mixed, build_s=round(dt, 2),
                          rest_err=float(np.abs(s2.rest[mp] - np.asarray(c2.rest)).max()))), flush=True)
