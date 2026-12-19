# gyroid P1/P2 body (sheet gyroid, period 1, c = 0.3, unit cube) at rest, 0.05 above the plane z = 0
import json, sys, numpy as np
res = int(sys.argv[1])
d = np.load(f"/home/chang940/nedo-runs/suite/implicit/p1/meshes/gyroid_tetwild_{res}.npz")
rest, tets = d["rest"], d["tets"]
faces = np.concatenate([tets[:, [0, 2, 1]], tets[:, [0, 1, 3]], tets[:, [0, 3, 2]], tets[:, [1, 2, 3]]])
key = np.sort(faces, axis=1)
_, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
bnd = faces[cnt[inv.ravel()] == 1]
# orient outward: flip faces whose normal points toward the owning tet centroid
owner = np.tile(np.arange(len(tets)), 4)[cnt[inv.ravel()] == 1]
c = rest[tets[owner]].mean(1); p = rest[bnd]
n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
flip = np.einsum("ij,ij->i", n, p.mean(1) - c) < 0
bnd[flip] = bnd[flip][:, [0, 2, 1]]
# drop tiny disconnected slivers (TetWild leaves a few isolated tets)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
nv = len(rest)
e = np.concatenate([bnd[:, [0, 1]], bnd[:, [1, 2]], bnd[:, [2, 0]]])
ncomp, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv)), directed=False)
size = np.bincount(lab[np.unique(bnd)], minlength=ncomp)
big = size >= 50
print("components", int((size > 0).sum()), "kept", int(big.sum()), "dropped vertices", int(size[~big].sum()))
bnd = bnd[big[lab[bnd[:, 0]]]]
used, f = np.unique(bnd, return_inverse=True)
v = rest[used].copy()
v[:, 2] += 0.05 - v[:, 2].min()
meta = {"colliders": [{"kind": "plane", "normal": [0, 0, 1], "offset": 0.0}], "gravity": [0, 0, -9.81]}
np.savez_compressed(f"/home/chang940/nedo-runs/viz/bundles/gyroid_rest_{res}.npz", positions=v[None], faces=f.reshape(-1, 3),
                    time=np.zeros(1), metadata_json=json.dumps(meta))
print(len(v), "vertices", len(f.reshape(-1, 3)), "faces", "bbox", v.min(0), v.max(0))
