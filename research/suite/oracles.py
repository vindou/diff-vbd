"""Wrappers around the learned update: oracles (O1, O2, O3, O6) and safeguards (E4).

An oracle changes NeDO's proposal using information a real solver would not pay for
(Hessian-vector products in a subspace), to bound what a proposal for improving the
network could gain before anything is trained. A safeguard is something a real solver
could ship. Both wrap a ``NedoMethod`` and leave the driver untouched.

The wrapped network keeps running as it would alone: its carry sees the gradient and the
*applied* update, and its scale is corrected against its *own* proposal, so a wrapper
that shortens the step shrinks the scale exactly as truncation does.

    oracle-ls        O1  exact minimisation over one step length per body, along NeDO's update
    oracle-qn        O2  minimisation over the span of what a quasi-Newton method has:
                         gradient, block-Jacobi step, gradient and update history, per body
    oracle-qn+           the same span plus NeDO's update
    oracle-affine    O3  NeDO's update, then minimisation over each body's 12 affine modes
    oracle-coarseN   O3  NeDO's update, then minimisation over trilinear modes on a coarse
                         grid with N cells along each body's longest side
    swap-jlen        O6  NeDO's per-vertex direction with the block-Jacobi step's length
    swap-nlen        O6  the block-Jacobi direction with NeDO's per-vertex length
    safe-halveN      E4  every N iterations, halve the update while it raises the energy
    safe-jacobiN     E4  every N iterations, replace an energy-raising update by a Jacobi step
"""

import jax
import jax.numpy as jnp

from research.suite.classical import _apply, jacobi_inverse
from research.suite.coarse import coarse_weights
from research.suite.methods import _counts


def minimise_in_span(env, x, base, basis, iterations: int = 3, chunk: int | None = None):
    """Minimise ``G(x + base + sum_k c_k basis_k)`` over ``c`` by damped Newton.

    ``basis`` is ``(m, V, 3)``. Each Newton iteration costs ``m`` Hessian-vector products
    and one gradient; directions of non-positive or negligible curvature in the reduced
    Hessian are dropped, and a step that raises the energy is halved. Returns the update,
    the coefficients, and the evaluation counts. ``chunk`` bounds how many Hessian-vector
    products run at once, for a large basis on a large mesh.
    """
    m = basis.shape[0]
    # Unit-length basis vectors: gradients and updates differ by many orders of magnitude,
    # and the curvature cut-off below would otherwise discard the small ones wholesale.
    lengths = jnp.sqrt(jnp.sum(basis * basis, axis=(1, 2)))
    lengths = jnp.where(lengths > 0.0, lengths, 1.0)
    basis = basis / lengths[:, None, None]
    flat = basis.reshape(m, -1)

    def displacement(c):
        return base + jnp.einsum("m,mvi->vi", c, basis)

    def body(carry, _):
        c, value = carry
        position = x + displacement(c)
        gradient = env.gradient(position)
        reduced_gradient = flat @ gradient.reshape(-1)
        if chunk is None:
            products = jax.vmap(lambda b: env.hvp(position, b))(basis)
        else:
            products = jax.lax.map(lambda b: env.hvp(position, b), basis, batch_size=chunk)
        products = products.reshape(m, -1)
        reduced = flat @ products.T
        reduced = 0.5 * (reduced + reduced.T)
        values, vectors = jnp.linalg.eigh(reduced)
        usable = values > 1.0e-10 * jnp.maximum(jnp.max(values), 0.0)
        inverse = jnp.where(usable, 1.0 / jnp.where(usable, values, 1.0), 0.0)
        step = -vectors @ (inverse * (vectors.T @ reduced_gradient))

        def worse(alpha):
            return jnp.logical_not(env.energy(x + displacement(c + alpha * step)) <= value)

        alpha, halvings = jax.lax.while_loop(
            lambda s: (s[1] < 6) & worse(s[0]), lambda s: (0.5 * s[0], s[1] + 1), (jnp.ones((), x.dtype), jnp.zeros((), jnp.int32))
        )
        candidate = c + alpha * step
        candidate_value = env.energy(x + displacement(candidate))
        accept = candidate_value <= value
        return (jnp.where(accept, candidate, c), jnp.where(accept, candidate_value, value)), halvings

    start = (jnp.zeros((m,), x.dtype), env.energy(x + base))
    (c, _value), halvings = jax.lax.scan(body, start, None, length=iterations)
    counts = _counts(
        gradient=float(iterations), energy=1.0 + 2.0 * iterations + jnp.sum(halvings), hvp=float(iterations * m)
    )
    return displacement(c), c / lengths, counts


def per_body(graph, field):
    """Split a vertex field into one basis vector per connected body: ``(B, V, 3)``."""
    member = jax.nn.one_hot(graph.component, graph.num_components, dtype=field.dtype)  # (V, B)
    return member.T[:, :, None] * field[None]


class _Wrapper:
    #: An additive wrapper applies NeDO's update *plus* a correction. The network is then
    #: told only its own part was applied: fed the corrected step as its update history,
    #: the shipped network answers with updates that raise the energy by orders of
    #: magnitude (seen with the coarse-grid correction on every mesh above 825 vertices).
    additive = False

    def __init__(self, inner, name: str):
        self.inner, self.name = inner, name

    def init(self, problem, state):
        zero = jnp.zeros((), dtype=state.position.dtype)
        return {
            "inner": self.inner.init(problem, state),
            "proposal": jnp.zeros_like(state.position),
            "correction": jnp.zeros_like(state.position),
            "k": jnp.zeros((), jnp.int32),
            "d0": zero,
            "d1": zero,
        }

    def _inner(self, params, problem, x, g, mstate, env):
        update, inner, counts = self.inner.propose(params, problem, x, g, mstate["inner"], env)
        update = jnp.where(env.locked, 0.0, update)
        return update, {**mstate, "inner": inner, "proposal": update, "k": mstate["k"] + 1}, counts

    def commit(self, mstate, g, proposed, applied, env):
        if self.additive:
            applied = applied - mstate["correction"]
        return {**mstate, "inner": self.inner.commit(mstate["inner"], g, mstate["proposal"], applied, env)}

    def diagnostics(self, mstate):
        return jnp.stack([mstate["d0"], mstate["d1"]]).astype(jnp.float64)


class LineSearchOracle(_Wrapper):
    """O1: the best single step length per body along NeDO's update."""

    def propose(self, params, problem, x, g, mstate, env):
        update, mstate, counts = self._inner(params, problem, x, g, mstate, env)
        basis = per_body(mstate["inner"].graph, update)
        # Coefficients are relative to NeDO's own length: start the search from c = 0 on
        # top of the unmodified update, so "no change" is the starting point.
        best, c, extra = minimise_in_span(env, x, update, basis)
        return best, {**mstate, "d0": 1.0 + jnp.min(c), "d1": 1.0 + jnp.max(c)}, counts + extra


class SpanOracle(_Wrapper):
    """O2: the best update in the span a quasi-Newton method draws on, per body."""

    def __init__(self, inner, name: str, with_network: bool):
        super().__init__(inner, name)
        self.with_network = with_network

    def propose(self, params, problem, x, g, mstate, env):
        carry = mstate["inner"]  # histories as they stand before this iteration
        update, mstate, counts = self._inner(params, problem, x, g, mstate, env)
        graph = carry.graph
        fields = [g, _apply(jacobi_inverse(env, x), g), graph.neighbour_mean(g)]
        fields += [jnp.where(env.locked, 0.0, h) for h in carry.gradient_history]
        fields += [jnp.where(env.locked, 0.0, h) for h in carry.update_history]
        if self.with_network:
            fields.append(update)
        basis = jnp.concatenate([per_body(graph, field) for field in fields])
        best, c, extra = minimise_in_span(env, x, jnp.zeros_like(x), basis)
        return best, {**mstate, "d0": jnp.max(jnp.abs(c))}, counts + extra + _counts(block=1.0)


class AffineOracle(_Wrapper):
    """O3: NeDO's update followed by an exact correction in each body's affine modes."""

    additive = True

    def propose(self, params, problem, x, g, mstate, env):
        update, mstate, counts = self._inner(params, problem, x, g, mstate, env)
        graph = mstate["inner"].graph
        member = jax.nn.one_hot(graph.component, graph.num_components, dtype=x.dtype)  # (V, B)
        centre = (member.T @ x) / jnp.maximum(jnp.sum(member, axis=0), 1.0)[:, None]
        relative = x - centre[graph.component]
        relative = relative / jnp.maximum(jnp.sqrt(jnp.mean(relative * relative)), 1e-300)
        eye = jnp.eye(3, dtype=x.dtype)
        # 12 fields per body: e_k and (x_j - centre_j) e_k.
        modes = [jnp.broadcast_to(eye[k], x.shape) for k in range(3)]
        modes += [relative[:, j : j + 1] * eye[k] for j in range(3) for k in range(3)]
        basis = jnp.concatenate([per_body(graph, jnp.where(env.locked, 0.0, mode)) for mode in modes])
        best, c, extra = minimise_in_span(env, x, update, basis)
        return best, {**mstate, "correction": best - update, "d0": jnp.max(jnp.abs(c))}, counts + extra


class CoarseOracle(_Wrapper):
    """O3 at scale: NeDO's update followed by an exact correction on a coarse grid.

    The correction is one Newton step in the span of the grid's trilinear modes, three
    per grid node: what a two-level method with an exact coarse solve would add.
    """

    additive = True

    def __init__(self, inner, name: str, cells: int, chunk: int = 32):
        super().__init__(inner, name)
        self.cells, self.chunk = cells, chunk

    def init(self, problem, state):
        mstate = super().init(problem, state)
        graph = mstate["inner"].graph
        weights = coarse_weights(problem.mesh.rest_positions, graph.component, int(graph.num_components), self.cells)
        print(f"{self.name}: {3 * weights.shape[0]} coarse modes on {weights.shape[1]} vertices", flush=True)
        return {**mstate, "coarse": jnp.asarray(weights, dtype=state.position.dtype)}

    def propose(self, params, problem, x, g, mstate, env):
        update, mstate, counts = self._inner(params, problem, x, g, mstate, env)
        weights = mstate["coarse"]  # (M, V)
        eye = jnp.eye(3, dtype=x.dtype)
        basis = (weights[:, None, :, None] * eye[None, :, None, :]).reshape(-1, x.shape[0], 3)
        basis = jnp.where(env.locked[None], 0.0, basis)
        best, c, extra = minimise_in_span(env, x, update, basis, iterations=1, chunk=self.chunk)
        return best, {**mstate, "correction": best - update, "d0": jnp.max(jnp.abs(c))}, counts + extra


class LengthSwap(_Wrapper):
    """O6: mix NeDO's per-vertex direction and length with the block-Jacobi step's."""

    def __init__(self, inner, name: str, jacobi_length: bool):
        super().__init__(inner, name)
        self.jacobi_length = jacobi_length

    def propose(self, params, problem, x, g, mstate, env):
        update, mstate, counts = self._inner(params, problem, x, g, mstate, env)
        jacobi = -_apply(jacobi_inverse(env, x), g)

        def length(field):
            return jnp.sqrt(jnp.sum(field * field, axis=1, keepdims=True))

        direction, magnitude = (update, jacobi) if self.jacobi_length else (jacobi, update)
        norm = length(direction)
        mixed = direction / jnp.where(norm > 0.0, norm, 1.0) * length(magnitude)
        return mixed, mstate, counts + _counts(block=1.0)


class Safeguard(_Wrapper):
    """E4: an energy check on NeDO's update, every ``every`` iterations.

    ``fallback="halve"`` halves an energy-raising update up to ``max_halvings`` times;
    ``fallback="jacobi"`` replaces it with a block-Jacobi step. The check is on the
    update before truncation, which is what a solver could afford.
    """

    def __init__(self, inner, name: str, fallback: str, every: int, max_halvings: int = 4):
        super().__init__(inner, name)
        self.fallback, self.every, self.max_halvings = fallback, every, max_halvings

    def propose(self, params, problem, x, g, mstate, env):
        check = (mstate["k"] % self.every) == 0
        update, mstate, counts = self._inner(params, problem, x, g, mstate, env)

        def checked(_):
            f0 = env.energy(x)
            raised = jnp.logical_not(env.energy(x + update) <= f0)
            if self.fallback == "jacobi":
                step = jnp.where(raised, -_apply(jacobi_inverse(env, x), g), update)
                return step, raised.astype(x.dtype), _counts(energy=2.0, block=raised.astype(x.dtype))
            factor, halvings = jax.lax.while_loop(
                lambda s: (s[1] < self.max_halvings) & jnp.logical_not(env.energy(x + s[0] * update) <= f0),
                lambda s: (0.5 * s[0], s[1] + 1),
                (jnp.ones((), x.dtype), jnp.zeros((), jnp.int32)),
            )
            return factor * update, raised.astype(x.dtype), _counts(energy=2.0 + halvings)

        def unchecked(_):
            return update, jnp.zeros((), x.dtype), _counts()

        step, raised, extra = jax.lax.cond(check, checked, unchecked, None)
        return step, {**mstate, "d0": raised}, counts + extra


def build(name: str, inner):
    """The wrapper called ``name`` around ``inner``, or ``None``."""
    if name == "oracle-ls":
        return LineSearchOracle(inner, name)
    if name in ("oracle-qn", "oracle-qn+"):
        return SpanOracle(inner, name, with_network=name.endswith("+"))
    if name == "oracle-affine":
        return AffineOracle(inner, name)
    if name.startswith("oracle-coarse") and name[len("oracle-coarse") :].isdigit():
        return CoarseOracle(inner, name, int(name[len("oracle-coarse") :]))
    if name in ("swap-jlen", "swap-nlen"):
        return LengthSwap(inner, name, jacobi_length=name == "swap-jlen")
    for prefix, fallback in (("safe-halve", "halve"), ("safe-jacobi", "jacobi")):
        if name.startswith(prefix) and name[len(prefix) :].isdigit():
            return Safeguard(inner, name, fallback, int(name[len(prefix) :]))
    return None
