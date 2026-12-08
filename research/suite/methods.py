"""Update rules the trace driver can run: NeDO, and a Newton-CG reference.

A method supplies the *proposal* of one iteration and nothing else. Everything around
it -- the gradient, Dirichlet targets, DAT truncation, re-detection, measurement -- is
the driver's (``trace``), and is therefore identical for every method.

    init(problem, state)                      -> mstate        (host side, once per rollout)
    propose(params, problem, x, g, mstate, env) -> update, mstate, counts   (traced)
    commit(mstate, g, proposed, applied, env)   -> mstate                   (traced)
    diagnostics(mstate)                         -> (2,) array               (traced)

``params`` is whatever the method learns (the network); it is a jit *argument*, so two
checkpoints of one architecture share a compiled iteration. ``env`` carries the
objective as closures: ``energy(x)``, ``gradient(x)``, ``hvp(x, v)``, and the mask of
prescribed components ``locked``.

``counts`` is what the proposal cost beyond the one gradient the driver always takes:
``[gradient, energy, hessian-vector, network, block]`` evaluations, where a block is one
pass of per-vertex 3x3 Hessian assembly with its solves.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from diff_vbd.solver.nedo import solver as nedo_solver
from diff_vbd.solver.nedo.solver import NedoCarry, initial_carry, propose_update


def _counts(gradient=0.0, energy=0.0, hvp=0.0, network=0.0, block=0.0):
    return jnp.stack([jnp.asarray(v, dtype=jnp.float64) for v in (gradient, energy, hvp, network, block)])


class NedoMethod:
    """The learned update, exactly as ``NedoSolver`` applies it.

    ``commit`` restates the scale correction and history update of ``nedo_iteration``.
    That duplication is checked, not trusted: ``cli parity`` runs this method and the
    production solver side by side and compares positions.
    """

    name = "nedo"

    def __init__(self, history_length: int):
        self.history_length = history_length

    def init(self, problem, state):
        return initial_carry(problem, state, self.history_length)

    def propose(self, params, problem, x, g, mstate, env):
        update, scale = propose_update(params, mstate.graph, g, mstate)
        return update, eqx.tree_at(lambda c: c.scale, mstate, scale), _counts(network=1.0)

    def commit(self, mstate, g, proposed, applied, env):
        graph = mstate.graph
        proposed_norm = nedo_solver._free_norm(graph, proposed)
        moving = proposed_norm > nedo_solver._TINY
        correction = jnp.where(
            moving,
            nedo_solver._free_norm(graph, applied) / jnp.where(moving, proposed_norm, 1.0),
            1.0,
        )
        scale = jnp.maximum(
            mstate.scale * jnp.clip(correction, nedo_solver._MIN_SCALE_CORRECTION, 1.0),
            mstate.scale_bounds[0],
        )
        return NedoCarry(
            scale=scale,
            gradient_history=jnp.concatenate([g[None], mstate.gradient_history[:-1]], axis=0),
            update_history=jnp.concatenate([applied[None], mstate.update_history[:-1]], axis=0),
            previous_velocity=mstate.previous_velocity,
            gradient_floor=mstate.gradient_floor,
            scale_bounds=mstate.scale_bounds,
            graph=graph,
        )

    def diagnostics(self, mstate):
        return jnp.stack([jnp.min(mstate.scale), jnp.max(mstate.scale)]).astype(jnp.float64)


class NewtonCG:
    """Inexact Newton: CG on Hessian-vector products, then Armijo backtracking.

    The reference solver. CG stops at a relative residual ``forcing``, at ``max_cg``
    iterations, or at the first direction of non-positive curvature (the stable
    Neo-Hookean energy is not convex), in which case it keeps what it has -- or steepest
    descent if that was the first direction. It is not meant to be fast.
    """

    name = "newton"

    def __init__(self, forcing: float = 1.0e-3, max_cg: int = 300, max_backtracks: int = 60, projected: bool = True):
        # ``projected`` holds contact-blocked vertices still for the iteration, which makes
        # this an active-set Newton method: the step it takes is the Newton step of the
        # problem the truncation actually lets it solve.
        self.projected = projected
        self.forcing = forcing
        self.max_cg = max_cg
        self.max_backtracks = max_backtracks

    def init(self, problem, state):
        return jnp.zeros((2,), dtype=jnp.float64)

    def propose(self, params, problem, x, g, mstate, env):
        if self.projected:
            # Against an analytic collider the constraint is a half-space with a known
            # normal, so the method is projected Newton proper: a vertex on the floor
            # whose descent direction points into the collider loses only its normal
            # component, and every step is clipped to the room DAT would grant, so DAT
            # itself never has to scale a vertex's whole displacement. Against mesh pairs
            # there is no single normal, and a blocked vertex is simply held still.
            frame = env.contact
            normal, room, distance = frame.normal, frame.room, frame.distance
            project = frame.project

            def admissible(step):
                closing = -jnp.sum(step * normal, axis=1)
                excess = jnp.maximum(closing - 0.999 * env.relaxation * room, 0.0)
                excess = jnp.where(jnp.isfinite(distance), excess, 0.0)
                return step + excess[:, None] * normal

            g = project(g)
            hvp = lambda position, vector: project(env.hvp(position, project(vector)))
        else:
            hvp = env.hvp
            admissible = lambda step: step
        gg = jnp.vdot(g, g)
        tolerance = self.forcing**2 * gg

        def cg_continue(carry):
            _d, _r, _p, rs, k, stop = carry
            return jnp.logical_not(stop) & (k < self.max_cg) & (rs > tolerance)

        def cg_body(carry):
            d, r, p, rs, k, _stop = carry
            hp = hvp(x, p)
            curvature = jnp.vdot(p, hp)
            bad = jnp.logical_not(curvature > 1.0e-14 * jnp.vdot(p, p))
            alpha = rs / jnp.where(bad, 1.0, curvature)
            first = k == 0
            d_new = jnp.where(bad, jnp.where(first, p, d), d + alpha * p)
            r_new = jnp.where(bad, r, r - alpha * hp)
            rs_new = jnp.where(bad, rs, jnp.vdot(r_new, r_new))
            p_new = jnp.where(bad, p, r_new + (rs_new / rs) * p)
            return d_new, r_new, p_new, rs_new, k + 1, bad

        zero = jnp.zeros_like(g)
        d, _r, _p, _rs, cg_iterations, _stop = jax.lax.while_loop(
            cg_continue, cg_body, (zero, -g, -g, gg, jnp.zeros((), jnp.int32), jnp.asarray(False))
        )
        slope = jnp.vdot(g, d)
        d = jnp.where(slope < 0.0, d, -g)
        slope = jnp.where(slope < 0.0, slope, -gg)

        f0 = env.energy(x)

        # Near the solution the decrease in G falls below the rounding of G itself, and an
        # Armijo test on energies then rejects every step, however good. A change that
        # small is accepted as it stands, which lets Newton run on down to the rounding
        # floor of the *gradient* instead of stalling at the square root of it.
        rounding = 64.0 * jnp.finfo(x.dtype).eps * jnp.abs(f0)

        def insufficient(alpha):
            # Written so that a non-finite energy counts as "not yet acceptable".
            value = env.energy(x + admissible(alpha * d))
            decreased = value <= f0 + 1.0e-4 * alpha * slope
            return jnp.logical_not(decreased | (jnp.abs(value - f0) <= rounding))

        def ls_continue(carry):
            alpha, j = carry
            return (j < self.max_backtracks) & insufficient(alpha)

        alpha, backtracks = jax.lax.while_loop(
            ls_continue, lambda carry: (0.5 * carry[0], carry[1] + 1), (jnp.ones((), x.dtype), jnp.zeros((), jnp.int32))
        )
        counts = _counts(energy=backtracks + 2.0, hvp=cg_iterations)
        diagnostics = jnp.stack([cg_iterations.astype(jnp.float64), alpha.astype(jnp.float64)])
        return admissible(alpha * d), diagnostics, counts

    def commit(self, mstate, g, proposed, applied, env):
        return mstate

    def diagnostics(self, mstate):
        return mstate
