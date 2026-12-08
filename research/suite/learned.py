"""Learned coefficients on a lagged, optionally two-level, preconditioned iteration.

The classical methods this sits between:

* ``pncg-lag`` pays a Hessian-vector product every iteration for its exact step length;
* ``bb-lag`` pays nothing beyond the gradient and takes a secant (Barzilai-Borwein)
  length, with no momentum.

Here the update is

    dx = -a * z_local - b * z_coarse + c * (previous applied update),

with ``z_local`` the lagged block-Jacobi step, ``z_coarse`` the coarse-grid Newton step
(absent with ``cells == 0``), and ``a``, ``b``, ``c`` one scalar each per body. A small
MLP produces them from dimensionless inner products of those vectors, the iteration
index and the budget. Nothing else is learned, and no network runs per vertex.

Properties that hold by construction:

* the update is a combination of vectors that rotate with the scene, weighted by
  functions of their inner products, so it is rotation-equivariant;
* the basis is not normalised, so the update shrinks with the gradient;
* with the output layer at zero the rule is ``bb-lag`` with a little momentum, so
  training starts from a classical method.

One iteration costs a gradient, a 3x3 product per vertex, a dozen inner products and, with
a coarse grid, one small dense product. The cost columns charge the gradient, the block
pass at the first iteration and the coarse set-up; the rest is not charged.
"""

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.nedo.graph import build_mesh_graph
from research.suite import coarse
from research.suite.classical import _apply, jacobi_inverse
from research.suite.methods import _counts

FEATURES = 11
_TINY = 1.0e-300
MAX_MOMENTUM = 1.2


def init_params(key, hidden: int = 32):
    """A two-hidden-layer MLP whose output layer is zero."""
    first, second = jax.random.split(key)
    return {
        "w0": jax.random.normal(first, (FEATURES, hidden)) / np.sqrt(FEATURES),
        "b0": jnp.zeros((hidden,)),
        "w1": jax.random.normal(second, (hidden, hidden)) / np.sqrt(hidden),
        "b1": jnp.zeros((hidden,)),
        "w2": jnp.zeros((hidden, 3)),
        "b2": jnp.zeros((3,)),
    }


def save_params(path, params):
    np.savez(path, **{name: np.asarray(value) for name, value in params.items()})


def load_params(path):
    with np.load(path) as stored:
        return {name: jnp.asarray(stored[name]) for name in stored.files}


def _mlp(params, features):
    dtype = features.dtype
    hidden = jnp.tanh(features @ params["w0"].astype(dtype) + params["b0"].astype(dtype))
    hidden = jnp.tanh(hidden @ params["w1"].astype(dtype) + params["b1"].astype(dtype))
    return hidden @ params["w2"].astype(dtype) + params["b2"].astype(dtype)


class LearnedCoefficients:
    """See the module docstring. ``params`` is the MLP of ``init_params``."""

    def __init__(self, cells: int = 0):
        self.cells = cells
        self.name = "lc" + (f"-c{cells}" if cells else "")
        # Training calls ``prepare`` before its unrolled loop and sets this, so that the loop
        # holds no branch that builds the preconditioner. Reverse-mode differentiation keeps
        # the intermediates of both branches of a ``cond`` for every iteration, and the
        # build's are large: 21 GiB on a 1,152-vertex scene over 20 iterations.
        self.prebuilt = False

    # ---- state ---------------------------------------------------------------------------

    _KEPT = ("component", "W", "budget")  # belong to the mesh or the run, not to a timestep

    def init(self, problem, state):
        dtype = state.position.dtype
        vertices = state.position.shape[0]
        graph = build_mesh_graph(problem.mesh.tets, vertices)
        bodies = int(graph.num_components)
        zero_field = jnp.zeros_like(state.position)
        zero_body = jnp.zeros((bodies,), dtype=dtype)
        mstate = {
            "k": jnp.zeros((), jnp.int32),
            "ready": jnp.zeros((), bool),
            "budget": jnp.asarray(10.0, dtype=dtype),
            "component": jnp.asarray(graph.component, dtype=jnp.int32),
            "g": zero_field,
            "z": zero_field,
            "s": zero_field,
            "gz0": zero_body,
            "gz_previous": zero_body,
            "kept": zero_body,  # share of the last proposed update that survived truncation
            "P": jnp.zeros((vertices, 3, 3), dtype=dtype),
            "d0": jnp.zeros((), dtype=dtype),
            "d1": jnp.zeros((), dtype=dtype),
        }
        if self.cells:
            weights = coarse.body_grid_weights(problem, self.cells)
            print(f"{self.name}: {3 * weights.shape[0]} coarse unknowns on {vertices} vertices", flush=True)
            mstate["W"] = jnp.asarray(weights, dtype=dtype)
            mstate["C"] = jnp.zeros((3 * weights.shape[0], 3 * weights.shape[0]), dtype=dtype)
        return mstate

    def begin_step(self, mstate):
        cleared = jax.tree_util.tree_map(jnp.zeros_like, mstate)
        for name in self._KEPT:
            if name in mstate:
                cleared[name] = mstate[name]
        return cleared

    def set_budget(self, mstate, budget):
        return {**mstate, "budget": jnp.asarray(budget, dtype=mstate["budget"].dtype)}

    def prepare(self, mstate, env, x):
        """Build the lagged preconditioner now (training does this outside the unrolled loop)."""
        constants = {"P": jacobi_inverse(env, x), "ready": jnp.ones((), bool)}
        if self.cells:
            constants["C"] = coarse.setup(env, x, mstate["W"])
        return {**mstate, **constants}

    def commit(self, mstate, g, proposed, applied, env):
        dot = self._dot(mstate)
        kept = jnp.sqrt(dot(applied, applied) / (dot(proposed, proposed) + _TINY))
        return {**mstate, "s": applied, "kept": jnp.clip(kept, 0.0, 1.0)}

    def diagnostics(self, mstate):
        return jnp.stack([mstate["d0"], mstate["d1"]]).astype(jnp.float64)

    @staticmethod
    def _dot(mstate):
        component, bodies = mstate["component"], mstate["gz0"].shape[0]

        def dot(a, b):
            return jax.ops.segment_sum(jnp.sum(a * b, axis=1), component, num_segments=bodies)

        return dot

    # ---- the iteration ---------------------------------------------------------------------

    def propose(self, params, problem, x, g, mstate, env):
        dtype = x.dtype
        ready = mstate["ready"]
        once = 1.0 - ready.astype(dtype)
        if self.prebuilt:
            inverse = mstate["P"]
        else:
            inverse = jax.lax.cond(ready, lambda: mstate["P"], lambda: jacobi_inverse(env, x))
        local = _apply(inverse, g)
        constants, products = {"P": inverse, "ready": jnp.ones((), bool)}, 0.0
        global_part = jnp.zeros_like(g)
        if self.cells:
            weights = mstate["W"]
            if self.prebuilt:
                reduced = mstate["C"]
            else:
                reduced = jax.lax.cond(ready, lambda: mstate["C"], lambda: coarse.setup(env, x, weights))
            global_part = coarse.apply(weights, reduced, g, env.locked)
            constants["C"] = reduced
            products = float(3 * weights.shape[0])
        z = local + global_part

        dot = self._dot(mstate)
        k = mstate["k"]
        later = (k > 0).astype(dtype)
        s, g_previous, z_previous = mstate["s"], mstate["g"], mstate["z"]
        gz_local, gz_global, gz = dot(g, local), dot(g, global_part), dot(g, z)
        gz0 = jnp.where(k == 0, gz, mstate["gz0"])
        y, dz = g - g_previous, z - z_previous
        sy, yz = dot(s, y), dot(y, dz)
        usable = (k > 0) & (sy > 0.0) & (yz > 0.0)
        secant = jnp.where(usable, jnp.clip(sy / jnp.where(usable, yz, 1.0), 0.1, 10.0), 1.0)

        def log_ratio(top, bottom, scale, low, high):
            return jnp.clip(scale * jnp.log((jnp.abs(top) + _TINY) / (jnp.abs(bottom) + _TINY)), low, high)

        budget = mstate["budget"]
        ones = jnp.ones_like(gz)
        features = jnp.stack(
            [
                log_ratio(gz, gz0, 0.25, -5.0, 1.0),  # progress since the first iteration
                gz_global / (jnp.abs(gz_local) + jnp.abs(gz_global) + _TINY),  # share of the coarse part
                jnp.log(secant),
                usable.astype(dtype),
                later * dot(g, s) / jnp.sqrt(dot(g, g) * dot(s, s) + _TINY),  # is the last step still downhill
                later * log_ratio(gz, mstate["gz_previous"], 0.5, -3.0, 3.0),  # Fletcher-Reeves ratio
                later * jnp.clip(dot(g, dz) / (mstate["gz_previous"] + _TINY), -3.0, 3.0),  # Polak-Ribiere
                later * jnp.log(jnp.clip(mstate["kept"], 0.05, 1.0)),  # how much truncation removed
                ones * (k.astype(dtype) / budget),
                ones / (k.astype(dtype) + 1.0),
                ones * jnp.log(budget / 10.0),
            ],
            axis=1,
        )
        features = jax.lax.stop_gradient(features)
        out = _mlp(params, features)
        a = secant * jnp.exp(2.0 * jnp.tanh(out[:, 0]))
        b = secant * jnp.exp(2.0 * jnp.tanh(out[:, 1]))
        c = later * MAX_MOMENTUM * jax.nn.sigmoid(out[:, 2] - 3.0)
        component = mstate["component"]
        update = -a[component, None] * local - b[component, None] * global_part + c[component, None] * s

        mstate = {
            **mstate,
            **constants,
            "g": g,
            "z": z,
            "k": k + 1,
            "gz0": gz0,
            "gz_previous": gz,
            "d0": jnp.mean(a),
            "d1": jnp.mean(c),
        }
        return update, mstate, _counts(block=once, hvp=products * once)
