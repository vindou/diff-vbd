"""Time tri_assemble's phases by debug flags (4: no PSD projection, 8: no phase B) on the gyroid model."""
import math, sys, time
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/p2")
import contact_study as cs  # noqa
import jax, jax.numpy as jnp, numpy as np  # noqa
from diff_vbd.solver.implicit.grid import build_trilinear  # noqa
from diff_vbd.solver.implicit.gpu import GpuOperator  # noqa

res = int(sys.argv[1]) if len(sys.argv) > 1 else 16
sc = cs.scene("gyroid"); h = 1.0 / res
model = build_trilinear(sc["phi"], sc["lo"], sc["lo"] + sc["size"], h, depth=max(0, int(round(math.log2(64 * h)))), split_pieces=True)
op = GpuOperator(model, cs.MATERIAL, (0, 0, cs.G), fixed=np.zeros(model.num_nodes, bool), dt=cs.DT)
rng = np.random.default_rng(1)
u = jnp.asarray(1e-3 * rng.standard_normal(model.rest.shape)); ut = u * 0.5
n, ne, nnz = op.n, op.ne, op.nnz
for flags in (0, 1, 3, 7, 11, 15):
    nq = int(op.w.shape[0])
    shapes = (jax.ShapeDtypeStruct((ne,), jnp.float64), jax.ShapeDtypeStruct((n, 3), jnp.float64), jax.ShapeDtypeStruct((nnz, 9), jnp.float64), jax.ShapeDtypeStruct((45 * nq if flags & 2 else 1,), jnp.float64))
    f = jax.jit(lambda u, ut: jax.ffi.ffi_call("tri_assemble", shapes)(op.prm, u, ut, op.enodes, op.pofs, op.B, op.dB, op.w, op.wm, op.slots, op.pelem, flags=np.int32(flags))[:3])
    jax.block_until_ready(f(u, ut))
    t = time.perf_counter()
    for _ in range(10): jax.block_until_ready(f(u, ut))
    print(f"flags {flags:2d}: {1e3 * (time.perf_counter() - t) / 10:.2f} ms", flush=True)
# a trivial ffi-free op for the per-call floor
g = jax.jit(lambda x: x + 1.0); jax.block_until_ready(g(u)); t = time.perf_counter()
for _ in range(10): jax.block_until_ready(g(u))
print(f"jnp add: {1e3 * (time.perf_counter() - t) / 10:.2f} ms")
