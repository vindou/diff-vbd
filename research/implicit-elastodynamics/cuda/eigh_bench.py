import time, numpy as np, jax, jax.numpy as jnp
from jax import lax
import jax._src.lax.linalg as L
jax.config.update("jax_enable_x64", True)
def T(fn,k=20):
    fn(); t=time.perf_counter()
    for _ in range(k): fn()
    return (time.perf_counter()-t)/k
for n in [64,128,256]:
    a=np.random.rand(n,n); a=a@a.T; x=jnp.asarray(a)
    out=[]
    for impl in [None, L.EighImplementation.QR, L.EighImplementation.JACOBI]:
        name = getattr(impl, "name", "default")
        try:
            f=jax.jit(lambda m, impl=impl: lax.linalg.eigh(m, implementation=impl)[1])
            g=jax.jit(lambda m, impl=impl: jax.lax.fori_loop(0,10,lambda i,c: c+lax.linalg.eigh(m+i*1e-9*jnp.eye(m.shape[0]), implementation=impl)[1][0],0.0))
            out.append("%s single %.4f x10 %.4f" % (name, T(lambda: f(x).block_until_ready()), T(lambda: g(x).block_until_ready(),5)))
        except Exception as e:
            out.append(("%s ERR %r" % (name, e))[:300])
    print(n, " | ".join(out), flush=True)
