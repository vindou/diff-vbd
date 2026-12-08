"""Classical solvers behind the same interface as the learned one (experiment E1).

Every method here is a proposal rule for ``trace``: the driver supplies the gradient,
applies the same DAT truncation, and measures. None of them trains anything. Each resets
its memory at the start of a timestep (``begin_step``), where NeDO keeps its carry.

What a proposal costs is returned in ``counts`` and charged in gradient-evaluation
equivalents by ``collect``: gradients, energies, Hessian-vector products, and *blocks* --
one pass of assembling every vertex's 3x3 Hessian block and solving with it, which is
what one Jacobi sweep or one VBD colour sweep costs.

    jacobi          damped block Jacobi
    bb              block-Jacobi direction with a Barzilai-Borwein length: one gradient
                    and one block pass per iteration, the closest classical analogue of
                    NeDO's "direction times one learned scale"
    ncg / pncg      nonlinear CG (Polak-Ribiere+, restarted), plain and block-Jacobi
                    preconditioned, with the Newton step length -g.p / p.Hp (one HVP)
    lbfgs / plbfgs  L-BFGS with a scaled-identity or block-Jacobi initial matrix and
                    Armijo backtracking from a unit step
    anderson        Anderson acceleration of the block-Jacobi fixed-point map, with an
                    energy check that falls back to the plain Jacobi step
    cheb            Chebyshev semi-iterative acceleration of block Jacobi (Wang 2015)
"""

import jax
import jax.numpy as jnp

from diff_vbd.solver.contact import dat
from diff_vbd.solver.nedo.solver import QUERY_RADIUS_FACTOR
from diff_vbd.solver.vbd import vertex_local_hessian
from research.suite import coarse
from research.suite.methods import _counts


def jacobi_inverse(env, x):
    """Inverse of every vertex's 3x3 Hessian block, PSD-clamped: ``(V, 3, 3)``.

    The block is the Hessian of VBD's local objective, so a Jacobi step here is exactly a
    VBD local solve taken at all vertices at once from the same position. Prescribed
    components get an identity row and column; their gradient is already zero.
    """
    problem = env.problem
    index = jnp.arange(x.shape[0])
    blocks = jax.vmap(lambda i, xi: vertex_local_hessian(problem, x, env.target, env.step_start, i, xi))(index, x)
    free = jnp.logical_not(env.locked).astype(x.dtype)
    blocks = free[:, :, None] * blocks * free[:, None, :] + jax.vmap(jnp.diag)(1.0 - free)
    values, vectors = jnp.linalg.eigh(blocks)
    values = jnp.maximum(values, problem.solver.eps)
    return jnp.einsum("vik,vk,vjk->vij", vectors, 1.0 / values, vectors)


def _apply(inverse, vector):
    return jnp.einsum("vij,vj->vi", inverse, vector)


def _zeros(state, *leading):
    return jnp.zeros((*leading, *state.position.shape), dtype=state.position.dtype)


class _Classical:
    """Shared plumbing: a dict of arrays as state, cleared at each timestep."""

    name = "classical"

    def _fresh(self, state):
        raise NotImplementedError

    def init(self, problem, state):
        return self._fresh(state)

    def begin_step(self, mstate):
        return jax.tree_util.tree_map(jnp.zeros_like, mstate)

    def commit(self, mstate, g, proposed, applied, env):
        return mstate

    def diagnostics(self, mstate):
        return jnp.stack([mstate["d0"], mstate["d1"]]).astype(jnp.float64)


def _scalars(state):
    zero = jnp.zeros((), dtype=state.position.dtype)
    return {"d0": zero, "d1": zero, "k": jnp.zeros((), jnp.int32)}


class Jacobi(_Classical):
    name = "jacobi"

    def __init__(self, damping: float = 1.0):
        self.damping = damping

    def _fresh(self, state):
        return _scalars(state)

    def propose(self, params, problem, x, g, mstate, env):
        step = -self.damping * _apply(jacobi_inverse(env, x), g)
        return step, {**mstate, "k": mstate["k"] + 1}, _counts(block=1.0)


class BarzilaiBorwein(_Classical):
    """Block-Jacobi direction, Barzilai-Borwein length.

    With ``z = P^-1 g`` the preconditioned BB2 length is ``s.y / y.(P^-1 y)``, and
    ``P^-1 y`` is the change in ``z`` (the preconditioner is treated as fixed across the
    pair of iterations). The length is clipped, and falls back to 1 -- a plain Jacobi
    step -- when the curvature along the last step was not positive.
    """

    name = "bb"

    def __init__(self, low: float = 0.1, high: float = 10.0):
        self.low, self.high = low, high

    def _fresh(self, state):
        return {**_scalars(state), "g": _zeros(state), "z": _zeros(state), "s": _zeros(state)}

    def propose(self, params, problem, x, g, mstate, env):
        z = _apply(jacobi_inverse(env, x), g)
        y, dz = g - mstate["g"], z - mstate["z"]
        sy, yz = jnp.vdot(mstate["s"], y), jnp.vdot(y, dz)
        usable = (mstate["k"] > 0) & (sy > 0.0) & (yz > 0.0)
        length = jnp.where(usable, jnp.clip(sy / jnp.where(usable, yz, 1.0), self.low, self.high), 1.0)
        mstate = {**mstate, "g": g, "z": z, "k": mstate["k"] + 1, "d0": length}
        return -length * z, mstate, _counts(block=1.0)

    def commit(self, mstate, g, proposed, applied, env):
        return {**mstate, "s": applied}


class NonlinearCG(_Classical):
    name = "ncg"

    def __init__(self, preconditioned: bool):
        self.preconditioned = preconditioned
        self.name = "pncg" if preconditioned else "ncg"

    def _fresh(self, state):
        return {**_scalars(state), "g": _zeros(state), "z": _zeros(state), "p": _zeros(state)}

    def propose(self, params, problem, x, g, mstate, env):
        z = _apply(jacobi_inverse(env, x), g) if self.preconditioned else g
        previous = jnp.vdot(mstate["g"], mstate["z"])
        beta = jnp.where(
            (mstate["k"] > 0) & (previous > 0.0),
            jnp.maximum(jnp.vdot(g, z - mstate["z"]) / jnp.where(previous > 0.0, previous, 1.0), 0.0),
            0.0,
        )
        p = -z + beta * mstate["p"]
        p = jnp.where(jnp.vdot(g, p) < 0.0, p, -z)  # restart when it is not a descent direction
        slope = jnp.vdot(g, p)
        curvature = jnp.vdot(p, env.hvp(x, p))
        # The exact minimiser of the quadratic model along p. Without positive curvature
        # there is none; a preconditioned direction is already a sensible length, an
        # unpreconditioned one is not, so that one takes a short step instead.
        fallback = 1.0 if self.preconditioned else 1.0e-3 * jnp.sqrt(jnp.vdot(x, x) / jnp.maximum(jnp.vdot(p, p), 1e-300))
        length = jnp.where(curvature > 0.0, -slope / jnp.where(curvature > 0.0, curvature, 1.0), fallback)
        mstate = {**mstate, "g": g, "z": z, "p": p, "k": mstate["k"] + 1, "d0": length, "d1": beta}
        return length * p, mstate, _counts(hvp=1.0, block=1.0 if self.preconditioned else 0.0)


class _Lagged(_Classical):
    """Shared by the methods that build their preconditioner once per timestep.

    The preconditioner is the block-Jacobi inverse and, with ``cells > 0``, a coarse-grid
    Newton step added to it (an additive two-level preconditioner; see ``coarse``). Both
    are built at the first iteration of a timestep, charged there, and reused.
    """

    cells = 0

    def _constants(self, problem, state):
        dtype = state.position.dtype
        constants = {"P": jnp.zeros((state.position.shape[0], 3, 3), dtype=dtype)}
        if self.cells:
            weights = coarse.body_grid_weights(problem, self.cells)
            print(f"{self.name}: {3 * weights.shape[0]} coarse unknowns on {weights.shape[1]} vertices", flush=True)
            constants["W"] = jnp.asarray(weights, dtype=dtype)
            constants["C"] = jnp.zeros((3 * weights.shape[0], 3 * weights.shape[0]), dtype=dtype)
        return constants

    def begin_step(self, mstate):
        cleared = jax.tree_util.tree_map(jnp.zeros_like, mstate)
        if "W" in mstate:
            cleared["W"] = mstate["W"]  # the grid belongs to the mesh, not to the timestep
        return cleared

    def _precondition(self, env, x, g, mstate):
        """``(z, parts, constants, counts)``: the preconditioned gradient and its two parts."""
        first = mstate["k"] == 0
        once = first.astype(x.dtype)
        inverse = jax.lax.cond(first, lambda: jacobi_inverse(env, x), lambda: mstate["P"])
        local = _apply(inverse, g)
        constants, global_part, products = {"P": inverse}, jnp.zeros_like(g), 0.0
        if self.cells:
            weights = mstate["W"]
            reduced = jax.lax.cond(first, lambda: coarse.setup(env, x, weights), lambda: mstate["C"])
            global_part = coarse.apply(weights, reduced, g, env.locked)
            constants["C"] = reduced
            products = float(3 * weights.shape[0])
        return local + global_part, (local, global_part), constants, _counts(block=once, hvp=products * once)


def _suffix(cells: int) -> str:
    return f"-c{cells}" if cells else ""


class LaggedCG(_Lagged):
    """Preconditioned nonlinear CG with the preconditioner built once per timestep.

    ``pncg`` rebuilds the block-Jacobi inverse every iteration and is charged a block
    pass each time. This is the cheap classical form: one block pass at the first
    iteration, then a gradient and a Hessian-vector product per iteration.
    """

    def __init__(self, cells: int = 0):
        self.cells = cells
        self.name = "pncg-lag" + _suffix(cells)

    def init(self, problem, state):
        return {**_scalars(state), "g": _zeros(state), "z": _zeros(state), "p": _zeros(state), **self._constants(problem, state)}

    def propose(self, params, problem, x, g, mstate, env):
        z, _parts, constants, counts = self._precondition(env, x, g, mstate)
        previous = jnp.vdot(mstate["g"], mstate["z"])
        beta = jnp.where(
            (mstate["k"] > 0) & (previous > 0.0),
            jnp.maximum(jnp.vdot(g, z - mstate["z"]) / jnp.where(previous > 0.0, previous, 1.0), 0.0),
            0.0,
        )
        p = -z + beta * mstate["p"]
        p = jnp.where(jnp.vdot(g, p) < 0.0, p, -z)
        slope = jnp.vdot(g, p)
        curvature = jnp.vdot(p, env.hvp(x, p))
        length = jnp.where(curvature > 0.0, -slope / jnp.where(curvature > 0.0, curvature, 1.0), 1.0)
        mstate = {**mstate, **constants, "g": g, "z": z, "p": p, "k": mstate["k"] + 1, "d0": length, "d1": beta}
        return length * p, mstate, counts + _counts(hvp=1.0)


class GuardedCG(LaggedCG):
    """Lagged CG that knows its step will be truncated (loop queue items a and b).

    On the impact step of the drops, the first truncated CG step raised the energy 8 to
    17 times, and CG kept its search direction although truncation had removed most of
    it; with the coarse grid the energy rose for 300 iterations. Even untruncated, the
    coarse CG step overshoots into the barrier (energy gap 48 to 944 on the 64K drop).

    ``+r`` restarts CG (drops the old direction) whenever truncation removed more than a
    tenth of the step's length. Free.

    ``+g`` also guards every iteration: it truncates its own step from the current
    position, as the driver will, and halves it until the energy does not rise (at most
    ``max_halvings`` times). If that fails it tries the local block-Jacobi part alone,
    with its own Newton length (one more Hessian-vector product), and if that fails too
    it takes no step. Any fallback restarts CG. The energy at the current position and
    at each trial is charged. The truncation is the driver's exactly under
    ``--reanchor always``; under the travel rule the driver may cut further.
    """

    def __init__(self, cells: int = 0, guard: bool = False, max_halvings: int = 6):
        super().__init__(cells)
        self.guard, self.max_halvings = guard, max_halvings
        self.name = self.name + ("+g" if guard else "+r")

    def init(self, problem, state):
        return {**super().init(problem, state), "cut": jnp.zeros((), bool)}

    def propose(self, params, problem, x, g, mstate, env):
        if not self.guard:
            step, mstate, counts = super().propose(params, problem, x, g, mstate, env)
            return step, {**mstate, "cut": jnp.zeros((), bool)}, counts

        z, (local, _global), constants, counts = self._precondition(env, x, g, mstate)
        previous = jnp.vdot(mstate["g"], mstate["z"])
        beta = jnp.where(
            (mstate["k"] > 0) & (previous > 0.0),
            jnp.maximum(jnp.vdot(g, z - mstate["z"]) / jnp.where(previous > 0.0, previous, 1.0), 0.0),
            0.0,
        )
        p = -z + beta * mstate["p"]
        p = jnp.where(jnp.vdot(g, p) < 0.0, p, -z)

        def newton(direction):
            curvature = jnp.vdot(direction, env.hvp(x, direction))
            slope = jnp.vdot(g, direction)
            return jnp.where(curvature > 0.0, -slope / jnp.where(curvature > 0.0, curvature, 1.0), 1.0) * direction

        step = newton(p)
        radius = QUERY_RADIUS_FACTOR * problem.contact.params.d_hat

        def truncate(displacement):
            displacement = jnp.where(env.locked, 0.0, displacement)
            truncated, _ = dat.truncate_displacement(
                problem.contact.params, problem.contact.colliders, problem.contact.state,
                x, displacement, radius, env.relaxation, env.separation,
            )
            return truncated

        f0 = env.energy(x)

        def search(trial):
            factor, halvings = jax.lax.while_loop(
                lambda s: (s[1] < self.max_halvings) & jnp.logical_not(env.energy(x + truncate(s[0] * trial)) <= f0),
                lambda s: (0.5 * s[0], s[1] + 1),
                (jnp.ones((), x.dtype), jnp.zeros((), jnp.int32)),
            )
            candidate = truncate(factor * trial)
            # The loop's last test was on the candidate unless it stopped on the count.
            ok = (halvings < self.max_halvings) | (env.energy(x + candidate) <= f0)
            return candidate, ok, halvings.astype(x.dtype) + 1.0 + (halvings >= self.max_halvings)

        first, ok, evaluations = search(step)
        removed = truncate(step) - step
        cut = jnp.vdot(removed, removed) > 1.0e-2 * jnp.vdot(step, step)

        def fallback(_):
            candidate, ok_local, more = search(newton(-local))
            return jnp.where(ok_local, candidate, 0.0), more, jnp.ones((), x.dtype)

        def keep(_):
            return first, jnp.zeros((), x.dtype), jnp.zeros((), x.dtype)

        guarded, more, used = jax.lax.cond(ok, keep, fallback, None)
        counts = counts + _counts(hvp=1.0 + used, energy=1.0 + evaluations + more)
        mstate = {
            **mstate, **constants, "g": g, "z": z, "p": p, "k": mstate["k"] + 1,
            "cut": cut | jnp.logical_not(ok), "d0": used, "d1": evaluations + more,
        }
        return guarded, mstate, counts

    def commit(self, mstate, g, proposed, applied, env):
        kept = jnp.vdot(applied, applied) / jnp.maximum(jnp.vdot(proposed, proposed), 1.0e-300)
        restart = mstate["cut"] | (kept < 0.81)  # more than a tenth of the step's length removed
        return {**mstate, "p": jnp.where(restart, 0.0, mstate["p"])}


class LaggedBB(_Lagged):
    """Barzilai-Borwein on the lagged preconditioner: one gradient per iteration, nothing else."""

    def __init__(self, cells: int = 0, low: float = 0.1, high: float = 10.0):
        self.cells, self.low, self.high = cells, low, high
        self.name = "bb-lag" + _suffix(cells)

    def init(self, problem, state):
        return {**_scalars(state), "g": _zeros(state), "z": _zeros(state), "s": _zeros(state), **self._constants(problem, state)}

    def propose(self, params, problem, x, g, mstate, env):
        z, _parts, constants, counts = self._precondition(env, x, g, mstate)
        y, dz = g - mstate["g"], z - mstate["z"]
        sy, yz = jnp.vdot(mstate["s"], y), jnp.vdot(y, dz)
        usable = (mstate["k"] > 0) & (sy > 0.0) & (yz > 0.0)
        length = jnp.where(usable, jnp.clip(sy / jnp.where(usable, yz, 1.0), self.low, self.high), 1.0)
        mstate = {**mstate, **constants, "g": g, "z": z, "k": mstate["k"] + 1, "d0": length}
        return -length * z, mstate, counts

    def commit(self, mstate, g, proposed, applied, env):
        return {**mstate, "s": applied}


class LBFGS(_Classical):
    def __init__(self, memory: int, preconditioned: bool, max_backtracks: int = 8):
        self.memory, self.preconditioned, self.max_backtracks = memory, preconditioned, max_backtracks
        self.name = f"{'p' if preconditioned else ''}lbfgs{memory}"

    def _fresh(self, state):
        return {
            **_scalars(state),
            "g": _zeros(state),
            "s": _zeros(state),
            "S": _zeros(state, self.memory),
            "Y": _zeros(state, self.memory),
            "rho": jnp.zeros((self.memory,), dtype=state.position.dtype),  # 0 marks an empty slot
        }

    def propose(self, params, problem, x, g, mstate, env):
        # Absorb the pair completed by this gradient: s was the last applied update.
        s, y = mstate["s"], g - mstate["g"]
        sy = jnp.vdot(s, y)
        accept = (mstate["k"] > 0) & (sy > 1.0e-10 * jnp.sqrt(jnp.vdot(s, s) * jnp.vdot(y, y)))
        S = jnp.where(accept, jnp.concatenate([s[None], mstate["S"][:-1]]), mstate["S"])
        Y = jnp.where(accept, jnp.concatenate([y[None], mstate["Y"][:-1]]), mstate["Y"])
        rho = jnp.where(
            accept, jnp.concatenate([(1.0 / jnp.where(accept, sy, 1.0))[None], mstate["rho"][:-1]]), mstate["rho"]
        )

        q = g
        alphas = []
        for i in range(self.memory):  # newest first
            alpha = rho[i] * jnp.vdot(S[i], q)
            q = q - alpha * Y[i]
            alphas.append(alpha)
        if self.preconditioned:
            r = _apply(jacobi_inverse(env, x), q)
        else:
            yy = jnp.vdot(Y[0], Y[0])
            have = rho[0] > 0.0
            gamma = jnp.where(have, 1.0 / jnp.where(have, rho[0] * yy, 1.0), 0.0)
            # With no pair yet there is no length scale at all: move a small fraction of
            # the mesh size along the gradient and let the line search sort it out.
            first = 1.0e-3 * jnp.sqrt(jnp.vdot(x, x) / jnp.maximum(jnp.vdot(g, g), 1e-300))
            r = jnp.where(have, gamma, first) * q
        for i in reversed(range(self.memory)):
            beta = rho[i] * jnp.vdot(Y[i], r)
            r = r + (alphas[i] - beta) * S[i]
        d = -r
        slope = jnp.vdot(g, d)
        d = jnp.where(slope < 0.0, d, -g)
        slope = jnp.where(slope < 0.0, slope, -jnp.vdot(g, g))

        f0 = env.energy(x)

        def rejected(alpha):
            return jnp.logical_not(env.energy(x + alpha * d) <= f0 + 1.0e-4 * alpha * slope)

        alpha, backtracks = jax.lax.while_loop(
            lambda carry: (carry[1] < self.max_backtracks) & rejected(carry[0]),
            lambda carry: (0.5 * carry[0], carry[1] + 1),
            (jnp.ones((), x.dtype), jnp.zeros((), jnp.int32)),
        )
        mstate = {**mstate, "g": g, "S": S, "Y": Y, "rho": rho, "k": mstate["k"] + 1, "d0": alpha}
        counts = _counts(energy=backtracks + 2.0, block=1.0 if self.preconditioned else 0.0)
        return alpha * d, mstate, counts

    def commit(self, mstate, g, proposed, applied, env):
        return {**mstate, "s": applied}


class Anderson(_Classical):
    """Anderson acceleration (type II) of ``x -> x + jacobi_step(x)``."""

    def __init__(self, memory: int = 3, regularisation: float = 1.0e-10):
        self.memory, self.regularisation = memory, regularisation
        self.name = f"anderson{memory}"

    def _fresh(self, state):
        return {
            **_scalars(state),
            "x": _zeros(state),
            "f": _zeros(state),
            "DX": _zeros(state, self.memory),
            "DF": _zeros(state, self.memory),
            "filled": jnp.zeros((self.memory,), dtype=state.position.dtype),
        }

    def propose(self, params, problem, x, g, mstate, env):
        f = -_apply(jacobi_inverse(env, x), g)  # the fixed-point residual
        have = mstate["k"] > 0
        DX = jnp.where(have, jnp.concatenate([(x - mstate["x"])[None], mstate["DX"][:-1]]), mstate["DX"])
        DF = jnp.where(have, jnp.concatenate([(f - mstate["f"])[None], mstate["DF"][:-1]]), mstate["DF"])
        filled = jnp.where(have, jnp.concatenate([jnp.ones((1,), x.dtype), mstate["filled"][:-1]]), mstate["filled"])

        flat = DF.reshape(self.memory, -1) * filled[:, None]
        gram = flat @ flat.T
        scale = jnp.maximum(jnp.max(jnp.diag(gram)), 1e-300)
        gram = gram + scale * (self.regularisation * jnp.eye(self.memory, dtype=x.dtype) + jnp.diag(1.0 - filled))
        gamma = jnp.linalg.solve(gram, flat @ f.reshape(-1)) * filled
        accelerated = f - jnp.einsum("m,mvi->vi", gamma, DX + DF)

        # Anderson is not a descent method. One energy comparison keeps it honest.
        f0 = env.energy(x)
        better = env.energy(x + accelerated) <= f0
        step = jnp.where(better, accelerated, f)
        mstate = {
            **mstate, "x": x, "f": f, "DX": DX, "DF": DF, "filled": filled, "k": mstate["k"] + 1,
            "d0": better.astype(x.dtype),
        }
        return step, mstate, _counts(energy=2.0, block=1.0)


class Chebyshev(_Classical):
    """Chebyshev semi-iterative acceleration of block Jacobi (Wang 2015).

    ``rho`` is the assumed spectral radius of the Jacobi iteration; it is a per-problem
    constant the method cannot find for itself, so the experiment sweeps it. The first
    ``delay`` iterations are plain Jacobi, as in the original.
    """

    def __init__(self, rho: float, damping: float = 1.0, delay: int = 2):
        self.rho, self.damping, self.delay = rho, damping, delay
        self.name = f"cheb{rho:g}"

    def _fresh(self, state):
        return {**_scalars(state), "previous": _zeros(state), "omega": jnp.ones((), state.position.dtype)}

    def propose(self, params, problem, x, g, mstate, env):
        k = mstate["k"]
        jacobi = -self.damping * _apply(jacobi_inverse(env, x), g)
        omega = jnp.where(
            k < self.delay,
            1.0,
            jnp.where(k == self.delay, 2.0 / (2.0 - self.rho**2), 4.0 / (4.0 - self.rho**2 * mstate["omega"])),
        )
        # x_new = omega * (x + jacobi - x_previous) + x_previous
        step = jnp.where(k < self.delay, jacobi, omega * (x + jacobi - mstate["previous"]) + mstate["previous"] - x)
        mstate = {**mstate, "previous": x, "omega": omega, "k": k + 1, "d0": omega}
        return step, mstate, _counts(block=1.0)


def build(name: str):
    """The classical method called ``name`` on the command line, or ``None``."""
    if name == "jacobi":
        return Jacobi()
    if name.startswith("jacobi:"):
        method = Jacobi(float(name.split(":", 1)[1]))
        method.name = name
        return method
    if name == "bb":
        return BarzilaiBorwein()
    for suffix, guard in (("+r", False), ("+g", True)):
        if name.startswith("pncg-lag") and name.endswith(suffix):
            core = name[len("pncg-lag") : -len(suffix)]
            if core == "":
                return GuardedCG(0, guard)
            if core.startswith("-c") and core[2:].isdigit():
                return GuardedCG(int(core[2:]), guard)
    for prefix, factory in (("pncg-lag", LaggedCG), ("bb-lag", LaggedBB)):
        if name == prefix:
            return factory()
        if name.startswith(prefix + "-c") and name[len(prefix) + 2 :].isdigit():
            return factory(int(name[len(prefix) + 2 :]))
    if name in ("ncg", "pncg"):
        return NonlinearCG(name == "pncg")
    for prefix, preconditioned in (("plbfgs", True), ("lbfgs", False)):
        if name.startswith(prefix) and name[len(prefix) :].isdigit():
            return LBFGS(int(name[len(prefix) :]), preconditioned)
    if name.startswith("anderson") and name[len("anderson") :].isdigit():
        return Anderson(int(name[len("anderson") :]))
    if name.startswith("cheb:"):
        method = Chebyshev(float(name.split(":", 1)[1]))
        method.name = name
        return method
    return None
