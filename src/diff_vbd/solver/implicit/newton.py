"""Projected Newton with block-Jacobi PCG on a ``QuadratureModel``: the JAX reference solver of the research programme.

The potential is the incremental potential of one implicit-Euler step,

    G(u) = sum_q w_q W(F_q(u)) - sum_q m_q rho g . u(X_q) + 1 / (2 dt^2) sum_q m_q rho |u(X_q) - u_tilde(X_q)|^2,

and with ``dt = None`` the inertia term is dropped (a static solve). The Hessian is the Gauss-Newton-free projected one:
each point's constitutive Hessian ``d^2 W / dF^2`` (9x9) is clamped to PSD, as in ``newton_mk``'s projected elastic
blocks, so CG never meets negative curvature. Products are matrix-free; the preconditioner is the exact 3x3 block
diagonal of the projected Hessian. The step is accepted by a backtracking Armijo line search on ``G``.

Stop test: free gradient norm <= ``tol`` times max(free gradient norm at the solve's start, norm of the free weight
vector J^T m g). Without gravity this is the "free residual ratio" the speed programme used. The weight floor keeps a
body that starts a step at rest, whose starting gradient is at rounding level, from chasing an unreachable ratio.

Optional contact (``contact=SurfaceContact``, P2): surface samples against analytic colliders, ``implicit.contact``.
Its energy joins G (friction lagged at ``u_prev``, the step's start), its projected 3x3 per-sample Hessians join the
products and the block diagonal, and every line search starts from the per-sample feasible step.

The cubic penalty's force is bounded (3 kappa_A w d_hat^2 per sample). An impact it cannot absorb drives samples onto
the feasible-step rule's separation, and the minimiser then lies on that boundary. Such samples are handled as active
constraints:
- the candidate set is the samples within twice the separation;
- multipliers lambda >= 0 come from a bound-constrained least-squares fit of the free gradient by the constraint
  gradients a_s = J_s^T n_s;
- samples with lambda > 0 are active;
- the Newton direction comes from PCG projected onto the null space of the active a_s (tangential motion only);
- a candidate the new direction would push into its collider joins the active set, and the direction is recomputed
  (the primal active-set rule; at most ``ACTIVE_ROUNDS`` rounds);
- the stop test uses the KKT residual |g - A lambda|.
``newton_mk`` reaches the same boundary in these scenes and accepts the step by its stall rule.
"""

import dataclasses
import os
import sys
import time
from typing import NamedTuple

import scipy.sparse
import scipy.sparse.linalg
import scipy.linalg
import scipy.optimize
from scipy.optimize import lsq_linear

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.model import MaterialParams
from diff_vbd.solver.implicit import contact as contact_lib
from diff_vbd.solver.implicit.model import (
    QuadratureModel,
    deformation_gradients,
    point_displacements,
    project_psd,
    scatter_points,
)
from diff_vbd.solver.materials import energy_density

#: Rounds of adding blocking candidates to the active set before a step is taken.
ACTIVE_ROUNDS = 8
PRUNE_ROUNDS = 48  #: most pruned least-squares rounds for the active set's multipliers (see ``_active_set``)
BOUNDED_MAX = 2000  #: the bounded solver backs up an unsettled pruning only up to this many candidates
ADD_BAND = float(os.environ.get("DIFF_VBD_IMPLICIT_ADD_BAND", "2.0"))  #: crossing-fraction band of the working set's adds (see ``_direction``)
ADD_ROUNDS = int(os.environ.get("DIFF_VBD_IMPLICIT_ADD_ROUNDS", "16"))  #: most add rounds per direction; the feasible step truncates what is left
TARGET_FRAC = float(os.environ.get("DIFF_VBD_IMPLICIT_TARGET_FRAC", "0.5"))  #: fraction of its gap to the separation a far added point is moved by the direction (iteration 185)
NEAR_MULT = float(os.environ.get("DIFF_VBD_IMPLICIT_NEAR_MULT", "10.0"))  #: near band gap < NEAR_MULT * separation; 2 before iteration 187 (10: faster on the gyroid and the bowl at equal accuracy)
#: inexact-Newton forcing: CG relative tolerance min(forcing_max, ratio ** FORCING_POW); 0.5 gives the usual
#: superlinear rule, 1 the quadratic one (iteration 194: post-landing steps converge linearly in their last ~8 iterations)
FORCING_POW = float(os.environ.get("DIFF_VBD_IMPLICIT_FORCING_POW", "0.5"))
#: Degenerate-safe direction (iteration 180): after ``ROBUST_AFTER`` Newton iterations that do not halve the ratio
#: (above ``stall_ratio``), the rest of the solve uses ``_direction_qp`` and ``_active_set_robust``. Trajectories that
#: converge with the working-set heuristic are unchanged. ``DIFF_VBD_IMPLICIT_ROBUST=0`` turns the switch off.
ROBUST = os.environ.get("DIFF_VBD_IMPLICIT_ROBUST", "1") != "0"
ROBUST_AFTER = int(os.environ.get("DIFF_VBD_IMPLICIT_ROBUST_AFTER", "5"))
#: ... and only once the direction's slope is negligible, |g.d| < ``ROBUST_SLOPE`` x max(|e|, 1): the degenerate stall
#: (full steps, the energy flat, the slope falling to 1e-20) and not a truncation-limited landing (ratio ~1, large slope)
ROBUST_SLOPE = float(os.environ.get("DIFF_VBD_IMPLICIT_ROBUST_SLOPE", "1e-9"))
QP_MAX_ITER = 400  #: most iterations of the primal active-set QP in ``_direction_qp``
#: a point joins W only if its column keeps this fraction of its norm after projection off span(A_W) (a cut of 1e-8
#: let nearly dependent points in: multipliers of 1e5 |g| and blockers that could not join); blocking needs
#: a^T p < -QP_BLOCK |a| |p|, above the projection's residual for points the cut calls dependent
QP_INDEP = 1e-4
QP_BLOCK = 1e-6
#: the robust direction solves the QP's dual (``_direction_dual``) when the near points' constraint rank is at most
#: this (r + 1 PCG solves); above it, the primal active-set loop ``_direction_qp``
QP_DUAL_MAX = int(os.environ.get("DIFF_VBD_IMPLICIT_QP_DUAL_MAX", "1024"))


@dataclasses.dataclass(frozen=True)
class NewtonOptions:
    tol: float = 1e-8
    max_newton: int = 100
    cg_max: int = 2000
    #: inexact Newton: CG relative tolerance min(forcing_max, ratio ** FORCING_POW); env DIFF_VBD_IMPLICIT_FORCING_MAX
    #: overrides the default (iteration 209)
    forcing_max: float = float(os.environ.get("DIFF_VBD_IMPLICIT_FORCING_MAX", "0.5"))
    armijo: float = 1e-4
    max_backtracks: int = 40
    rounding: float = 1e-12  #: relative energy change below which a trial is judged by its gradient norm
    #: Rounding floor: once the ratio is below ``stall_ratio`` and has not improved for ``stall_passes`` iterations,
    #: stop and report the solve as converged with ``stalled`` set (as ``newton_mk``'s stall rule).
    stall_passes: int = 6
    stall_ratio: float = 1e-6


class SolveReport(NamedTuple):
    u: np.ndarray
    converged: bool
    newton_iterations: int
    cg_iterations: int
    ratio: float  #: final free gradient norm / max(initial, weight norm)
    energy: float
    elastic_energy: float
    seconds: float  #: wall-clock of the Newton loop, excluding compilation (warm-up call made first)
    truncations: int = 0  #: Newton iterations whose first trial was cut by the feasible-step rule
    stalled: bool = False  #: stopped at the rounding floor (ratio below stall_ratio, no progress) above tol
    active: int = 0  #: active contact constraints at the end (samples held at the separation)


class Problem:
    """Jitted energy, gradient, projected Hessian data and products of one model, material and load."""

    def __init__(self, model: QuadratureModel, material: MaterialParams, gravity, *, fixed: np.ndarray,
                 dt: float | None = None, contact: "contact_lib.SurfaceContact | None" = None):
        self.model = model
        self.contact = contact
        self.material = material
        self.gravity = jnp.asarray(gravity, dtype=jnp.float64)
        self.free = jnp.asarray(~np.asarray(fixed, dtype=bool), dtype=jnp.float64)[:, None]  # (N, 1)
        self.dt = dt
        m = model
        self._w = jnp.asarray(m.weight)
        self._wm = jnp.asarray(m.mass_weight) * material.density
        self._B = jnp.asarray(m.basis)
        self._dB = jnp.asarray(m.grad_basis)
        self._pn = jnp.asarray(m.point_nodes)
        self._model = dataclasses.replace(m, basis=self._B, grad_basis=self._dB, point_nodes=self._pn)
        density = jax.vmap(lambda f: energy_density(material, f))
        point_hessian = jax.vmap(jax.hessian(lambda f: energy_density(material, f)))

        def elastic(u):
            return jnp.sum(self._w * density(deformation_gradients(self._model, u)))

        num_nodes = m.num_nodes
        if contact is not None:
            self._cdev = contact.device()
            kp, kn, kb = contact.constraint_points()
            self._knodes, self._kbasis = kn, kb
            self._kdev = dict(points=jnp.asarray(kp), nodes=jnp.asarray(kn), basis=jnp.asarray(kb),
                              colliders=self._cdev["colliders"])
            c_energy, c_hessians, c_max_step = contact_lib.make_functions(contact, dt)

        def energy(u, u_tilde, u_prev):
            uq = point_displacements(self._model, u)
            total = elastic(u) - jnp.sum(self._wm * (uq @ self.gravity))
            if self.dt is not None:
                d = uq - point_displacements(self._model, u_tilde)
                total = total + 0.5 / self.dt**2 * jnp.sum(self._wm * jnp.sum(d * d, axis=-1))
            if contact is not None:
                total = total + c_energy(self._cdev, contact_lib.sample_positions(self._cdev, u),
                                         contact_lib.sample_positions(self._cdev, u_prev))
            return total

        def hessian_data(u, u_prev):
            f = deformation_gradients(self._model, u)
            c = point_hessian(f).reshape(-1, 9, 9)  # row index i*3+j for dF_ij
            c = project_psd(c) * self._w[:, None, None]
            # block diagonal: D_a = sum_{q,k: n(q,k)=a} sum_{j,l} dB_qkj C_q[(i,j),(m,l)] dB_qkl
            c4 = c.reshape(-1, 3, 3, 3, 3)
            blocks = jnp.einsum("qkj,qijml,qkl->qkim", self._dB, c4, self._dB)
            diag = scatter_points(self._model, blocks.reshape(blocks.shape[0], blocks.shape[1], 9)).reshape(-1, 3, 3)
            if self.dt is not None:
                mass_diag = scatter_points(self._model, (self._wm[:, None] * self._B**2)[..., None])[:, 0]
                diag = diag + (mass_diag / self.dt**2)[:, None, None] * jnp.eye(3)
            hc = None
            if contact is not None:
                hc = c_hessians(self._cdev, contact_lib.sample_positions(self._cdev, u),
                                contact_lib.sample_positions(self._cdev, u_prev))
                per = (self._cdev["basis"] ** 2)[..., None, None] * hc[:, None]  # (S, K, 3, 3)
                diag = diag + jax.ops.segment_sum(per.reshape(-1, 9), self._cdev["nodes"].reshape(-1),
                                                  num_segments=num_nodes).reshape(-1, 3, 3)
            fixed = 1.0 - self.free[:, 0]
            diag = diag * self.free[:, 0, None, None] + fixed[:, None, None] * jnp.eye(3)
            return (c, hc), jnp.linalg.inv(diag)

        def hvp(ch, v):
            c, hc = ch
            v = v * self.free
            df = jnp.einsum("qki,qkj->qij", v[self._pn], self._dB).reshape(-1, 9)
            dp = jnp.einsum("qab,qb->qa", c, df).reshape(-1, 3, 3)
            out = scatter_points(self._model, jnp.einsum("qij,qkj->qki", dp, self._dB))
            if self.dt is not None:
                vq = point_displacements(self._model, v)
                out = out + scatter_points(self._model, (self._wm[:, None, None] / self.dt**2) * self._B[..., None]
                                           * vq[:, None, :])
            if contact is not None:
                vs = contact_lib.sample_values(self._cdev, v)
                out = out + contact_lib.scatter_samples(self._cdev, jnp.einsum("sij,sj->si", hc, vs), num_nodes)
            return out * self.free

        def pcg(c, dinv, b, rtol, maxiter):
            def precond(r):
                return jnp.einsum("nij,nj->ni", dinv, r) * self.free

            x0 = jnp.zeros_like(b)
            r0 = b
            z0 = precond(r0)
            bnorm = jnp.sqrt(jnp.sum(b * b))

            def cond(s):
                _, r, _, _, _, k = s
                # rz > 0: stop at a breakdown (rounding-level residual), which would otherwise give 0/0
                return (jnp.sqrt(jnp.sum(r * r)) > rtol * bnorm) & (k < maxiter) & (s[4] > 0)

            def body(s):
                x, r, z, p, rz, k = s
                ap = hvp(c, p)
                pap = jnp.sum(p * ap)
                alpha = jnp.where(pap > 0, rz / jnp.where(pap > 0, pap, 1.0), 0.0)
                x = x + alpha * p
                r = r - alpha * ap
                z = precond(r)
                rz_new = jnp.where(pap > 0, jnp.sum(r * z), 0.0)  # a breakdown ends the loop (cond: rz > 0)
                p = z + (rz_new / jnp.where(rz > 0, rz, 1.0)) * p
                return x, r, z, p, rz_new, k + 1

            state = (x0, r0, z0, z0, jnp.sum(r0 * z0), jnp.asarray(0))
            x, _, _, _, _, k = jax.lax.while_loop(cond, body, state)
            return x, k

        def pcg_projected(c, dinv, b, rtol, maxiter, idx, q):
            """PCG for H d = b on {d : A^T d = 0}. ``q`` (T, R): an orthonormal basis of range(A) on the touched degrees
            of freedom ``idx`` (T,) of the flattened field; padded rows and columns are zero."""

            def project(v):
                flat = v.reshape(-1)
                return flat.at[idx].add(-(q @ (q.T @ flat[idx]))).reshape(v.shape)

            def precond(r):
                return project(jnp.einsum("nij,nj->ni", dinv, project(r)) * self.free)

            x0 = jnp.zeros_like(b)
            r0 = project(b)
            z0 = precond(r0)
            bnorm = jnp.sqrt(jnp.sum(r0 * r0))

            def cond(s):
                _, r, _, _, _, k = s
                # rz > 0: stop at a breakdown (rounding-level residual), which would otherwise give 0/0
                return (jnp.sqrt(jnp.sum(r * r)) > rtol * bnorm) & (k < maxiter) & (s[4] > 0)

            def body(s):
                x, r, z, p, rz, k = s
                ap = project(hvp(c, p))
                pap = jnp.sum(p * ap)
                alpha = jnp.where(pap > 0, rz / jnp.where(pap > 0, pap, 1.0), 0.0)
                x = x + alpha * p
                r = r - alpha * ap
                z = precond(r)
                rz_new = jnp.where(pap > 0, jnp.sum(r * z), 0.0)  # a breakdown ends the loop (cond: rz > 0)
                p = z + (rz_new / jnp.where(rz > 0, rz, 1.0)) * p
                return x, r, z, p, rz_new, k + 1

            state = (x0, r0, z0, z0, jnp.sum(r0 * z0), jnp.asarray(0))
            x, _, _, _, _, k = jax.lax.while_loop(cond, body, state)
            return x, k

        self.elastic = jax.jit(elastic)
        weight = scatter_points(self._model, (self._wm[:, None] * self._B)[..., None] * self.gravity) * self.free
        self.weight_norm = float(jnp.linalg.norm(weight))
        self._energy = jax.jit(energy)
        self._gradient = jax.jit(lambda u, ut, up: jax.grad(energy)(u, ut, up) * self.free)
        self._hessian_data = jax.jit(hessian_data)
        if contact is not None:
            self._max_step = jax.jit(lambda u, d, ex: c_max_step(
                self._kdev, contact_lib.sample_positions(self._kdev, u), contact_lib.sample_values(self._kdev, d * self.free),
                ex))
            self._constraints = jax.jit(lambda u: contact_lib.constraint_data(
                self._kdev, contact_lib.sample_positions(self._kdev, u)))
            self._exclude_none = jnp.zeros((len(kn), len(contact.colliders.kind)), dtype=bool)
            self.pcg_projected = jax.jit(pcg_projected, static_argnums=(4,))
        self.hvp = jax.jit(hvp)
        self.pcg = jax.jit(pcg, static_argnums=(4,))

    # Two-argument forms (no contact, or friction lagged at u itself) kept for callers without a step start.
    def energy(self, u, u_tilde, u_prev=None):
        return self._energy(u, u_tilde, u if u_prev is None else u_prev)

    def gradient(self, u, u_tilde, u_prev=None):
        return self._gradient(u, u_tilde, u if u_prev is None else u_prev)

    def hessian_data(self, u, u_prev=None):
        return self._hessian_data(u, u if u_prev is None else u_prev)

    def max_step(self, u, d, exclude=None):
        return self._max_step(u, d, self._exclude_none if exclude is None else exclude)

    def _active_set(self, u, g):
        """Candidates within twice the separation; multipliers by bounded least squares; the KKT residual.

        Returns ``(pairs (a, 2) of (sample, collider) with lambda > 0, their normals (a, 3), residual norm,
        candidates (m, 2), candidate normals (m, 3))``.
        """
        gaps, normals = (np.asarray(t) for t in self._constraints(u))
        self._gaps_all, self._normals_all = gaps, normals  # for the direction's crossing test
        near = np.argwhere(gaps < NEAR_MULT * self.contact.separation)
        g_flat = np.asarray(g).reshape(-1)
        if len(near) == 0:
            return near, np.zeros((0, 3)), float(np.linalg.norm(g_flat)), near, np.zeros((0, 3))
        s_idx, c_idx = near[:, 0], near[:, 1]
        n = normals[s_idx, c_idx]  # (a, 3)
        nodes = self._knodes[s_idx]  # (a, 8)
        basis = self._kbasis[s_idx]
        free = np.asarray(self.free[:, 0]) > 0
        rows = (nodes[:, :, None] * 3 + np.arange(3)[None, None, :])  # (a, 8, 3)
        vals = basis[:, :, None] * n[:, None, :] * free[nodes][:, :, None]
        cols = np.broadcast_to(np.arange(len(near))[:, None, None], rows.shape)
        a = scipy.sparse.csc_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(g_flat.size, len(near)))
        # KKT of min G s.t. gap >= sep: g = A lambda with lambda >= 0 (the reaction pushes into free space)
        # Multipliers by pruned least squares: minimum-norm multipliers by sparse LSQR, then drop the points whose
        # multiplier is negative and solve again, for at most PRUNE_ROUNDS rounds. When none left is negative,
        # g's projection onto range(A_kept) is a nonnegative combination of the kept columns, so the projected
        # residual below is a valid KKT residual (an upper bound on the distance from g to the cone).
        # If the pruning has not settled: up to BOUNDED_MAX candidates the bounded solver; beyond, the clipped
        # multipliers lam >= 0 and the residual |g - A lam|, which is also an upper bound on the distance to the cone.
        # The bounded solver cost 7-350 s per pass at the drop8k res 32 landing (iteration 164) and 630-870 s at
        # drop64k res 32 (iteration 166), against ~0.1-2 s per LSQR solve.
        column = np.sqrt(np.asarray(a.multiply(a).sum(axis=0))).ravel()
        gscale = max(float(np.linalg.norm(g_flat)), 1e-300)
        t0 = time.perf_counter()
        lam = np.zeros(len(near))
        alive = np.ones(len(near), bool)
        lsqr_its, rounds, settled = 0, 0, False
        for rounds in range(1, PRUNE_ROUNDS + 1):
            cols_alive = np.flatnonzero(alive)
            sol, _, its = scipy.sparse.linalg.lsqr(a[:, cols_alive], g_flat, atol=1e-12, btol=1e-12,
                                                   iter_lim=20 * len(cols_alive))[:3]
            lsqr_its += its
            lam[:] = 0.0
            lam[cols_alive] = sol
            neg = lam * column < -1e-8 * gscale
            if not neg.any():
                settled = True
                break
            alive &= ~neg
            if not alive.any():
                settled = True
                break
        t1 = time.perf_counter()
        fallback = "none" if settled else ("bounded" if len(near) <= BOUNDED_MAX else "clipped")
        if fallback == "bounded":
            lam = lsq_linear(a, g_flat, bounds=(0.0, np.inf), lsmr_tol="auto").x
        elif fallback == "clipped":
            lam = np.maximum(lam, 0.0)
        t2 = time.perf_counter()
        # active: a reaction that carries a meaningful share of the gradient (a zero multiplier comes back from the
        # bounded solver as a small positive number, so the test is absolute, not relative to the largest one)
        keep = lam * column > 1e-8 * gscale
        trace = os.environ.get("DIFF_VBD_IMPLICIT_TRACE")
        if not keep.any():
            return near[keep], n[keep], float(np.linalg.norm(g_flat)), near, n
        if fallback == "clipped":
            resid_norm = float(np.linalg.norm(g_flat - a @ lam))
            if trace:
                print(f"    active set: near {len(near)} kept {int(keep.sum())} lsqr {t1 - t0:.2f}s ({rounds} rounds, "
                      f"{lsqr_its} its) fallback clipped", file=sys.stderr, flush=True)
            return near[keep], n[keep], resid_norm, near, n
        # KKT residual: the gradient minus its orthogonal projection onto range(A_active), computed exactly from an
        # orthonormal basis. The bounded solver's own residual has an accuracy floor of ~1e-6 relative at m ~ 1e4
        # (lsmr), which held the ratio above the stop test on drop64k; tightening lsmr cost ~100 s per Newton pass.
        idx, q, _ = self._projector(near[keep], n[keep])
        idx, q = np.asarray(idx), np.asarray(q)
        if trace:
            print(f"    active set: near {len(near)} kept {int(keep.sum())} lsqr {t1 - t0:.2f}s ({rounds} rounds, {lsqr_its} its) "
                  f"fallback {fallback} {t2 - t1:.2f}s projector {time.perf_counter() - t2:.2f}s q {q.shape}",
                  file=sys.stderr, flush=True)
        sub = g_flat[idx]
        resid = g_flat.copy()
        np.add.at(resid, idx, -(q @ (q.T @ sub)))
        return near[keep], n[keep], float(np.linalg.norm(resid)), near, n

    def _direction(self, c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals, targets=True):
        """Newton direction on a working set of linearised contact constraints.

        Working-set QP for min 1/2 d^T H d + g^T d s.t. a_s^T d >= r_s, with r_s = 0 for points held at the
        separation (within 2 x separation) and r_s = 0.5 (separation - gap_s) for points the step would otherwise
        carry past it: such a point goes halfway to the separation. A target at the separation itself would put
        points from outside the penalty zone deep inside it, and the direction would then raise the energy (seen on
        drop8k: Armijo failed 40 times). Halving reaches a solution held at the separation in a few iterations, with
        the whole contact patch moving together.
        - Adds come first: constraint points whose linearised gap after the full step, gap + a^T d, falls below the
          separation join the set, those within 2 x separation always, the others by a ratio-test band (crossing
          fraction within ``ADD_BAND`` x the earliest), for at most ``ADD_ROUNDS`` rounds; the feasible step
          truncates whatever is left.
        - Releases (QP multiplier mu = (A^T A)^+ A^T (H d + g) negative) are tried only when nothing is to be added,
          for ``ACTIVE_ROUNDS`` rounds, and never back to a working set already tried.
        Equalities with r != 0 are met by a particular solution d_p = A (A^T A)^+ r plus a null-space correction.
        With targets the direction need not descend (0 is not in the affine set): the caller then asks again with
        ``targets=False``, which adds only points within 2 x separation (r = 0) and leaves the rest to the feasible
        step's truncation, a descent direction.
        Returns ``(d, cg, held)``; ``held`` are the pairs with r = 0, which the feasible step then ignores.
        """
        sep = self.contact.separation
        cg = 0
        g_flat = np.asarray(g).reshape(-1)
        gnorm = max(float(np.linalg.norm(g_flat)), 1e-300)
        gaps_all, normals_all = self._gaps_all, self._normals_all
        seen = set()
        pairs = pairs.reshape(-1, 2)
        normals = normals.reshape(-1, 3)
        rhs = np.zeros(len(pairs))

        def solve(pairs, normals, rhs):
            if not len(pairs):
                d, k = self.pcg(c, dinv, -g, rtol, cg_max)
                return d, int(k), None, None
            idx, q, a = self._projector(pairs, normals)
            b = -g
            d_p = None
            if np.any(rhs != 0.0):
                # minimum-norm solution of A^T d = r (it lies in range(A))
                # minimum-norm solution of A^T d = r, A (A^T A)^+ r, from the projector's factors. LSQR at atol 1e-14
                # ran to its 20 m iteration cap: ~300 s per round at the gyroid h = 1/32 landing (m ~ 7k).
                touched, dofs_for, _ = self._pinv
                sol = np.zeros(g_flat.size)
                sol[touched] = dofs_for(rhs)
                d_p = jnp.asarray(sol.reshape(g.shape)) * self.free
                b = -(g + self.hvp(c, d_p) * self.free)
            d, k = self.pcg_projected(c, dinv, b, rtol, cg_max, idx, q)
            if os.environ.get("DIFF_VBD_IMPLICIT_TRACE") and not bool(jnp.all(jnp.isfinite(d))):
                print(f"    NaN in projected solve: m {len(pairs)} q finite {bool(jnp.all(jnp.isfinite(q)))} q shape {q.shape}"
                      f" b finite {bool(jnp.all(jnp.isfinite(b)))} d_p finite "
                      f"{None if d_p is None else bool(jnp.all(jnp.isfinite(d_p)))} cg {int(k)} rhs nonzero "
                      f"{int(np.count_nonzero(rhs))}", file=sys.stderr, flush=True)
            if d_p is not None:
                d = d + d_p
            return d, int(k), None, a

        def crossing(d, pairs):
            ds = np.asarray(contact_lib.sample_values(self._kdev, d * self.free))  # (S, 3)
            after = gaps_all + np.einsum("si,sci->sc", ds, normals_all)
            cand = np.argwhere((after < sep) & (targets | (gaps_all < NEAR_MULT * sep)))
            if not len(cand):
                return cand
            # ratio-test band: of the points outside 2 x separation, only those that reach the separation first along
            # d join now (crossing fraction within ADD_BAND x the earliest). Adding every crossing point at once made a
            # set the releases then had to halve round after round (bowl res 32 landing: 6.3k added, 8 release rounds
            # of ~25 s each, and the step that came out was 2e-3); on a flat landing all points cross together and
            # the band takes them all.
            gc = gaps_all[cand[:, 0], cand[:, 1]]
            far = gc >= NEAR_MULT * sep
            if far.any():
                t = (gc - sep) / np.maximum(gc - after[cand[:, 0], cand[:, 1]], 1e-300)
                cand = cand[~far | (t <= ADD_BAND * t[far].min())]
            in_set = set(map(tuple, pairs.tolist()))
            return np.array([p for p in cand.tolist() if tuple(p) not in in_set], dtype=np.int64).reshape(-1, 2)

        rounds = 0
        while True:
            seen.add(frozenset(map(tuple, pairs.tolist())))
            t_round = time.perf_counter()
            self._t_projector = 0.0
            d, k, ginv, a = solve(pairs, normals, rhs)
            t_solve = time.perf_counter() - t_round
            cg += k
            rounds += 1
            add = crossing(d, pairs)
            if os.environ.get("DIFF_VBD_IMPLICIT_TRACE"):
                print(f"    round {rounds} set {len(pairs)} targets {int(np.count_nonzero(rhs))} add {len(add)} cg {k} "
                      f"solve {t_solve:.2f}s (projector {self._t_projector:.2f}s)", file=sys.stderr, flush=True)
            if len(add) and rounds < ADD_ROUNDS:
                gap_add = gaps_all[add[:, 0], add[:, 1]]
                pairs = np.concatenate([pairs, add])
                normals = np.concatenate([normals, normals_all[add[:, 0], add[:, 1]]])
                rhs = np.concatenate([rhs, np.where(gap_add < NEAR_MULT * sep, 0.0, TARGET_FRAC * (sep - gap_add))])
                continue
            if rounds >= ACTIVE_ROUNDS or not len(pairs):
                break
            r = (np.asarray(self.hvp(c, d) * self.free) + np.asarray(g)).reshape(-1)
            t_mu = time.perf_counter()
            touched, _, mult_for = self._pinv  # mu = A^+ (H d + g), the min-norm least-squares multipliers
            mu = mult_for(r[touched])
            if os.environ.get("DIFF_VBD_IMPLICIT_TRACE"):
                print(f"    release multipliers: {len(pairs)} points, {time.perf_counter() - t_mu:.2f}s",
                      file=sys.stderr, flush=True)
            column = np.sqrt(np.asarray(a.multiply(a).sum(axis=0))).ravel()
            keep = ~(mu * column < -1e-8 * gnorm)
            if keep.all() or frozenset(map(tuple, pairs[keep].tolist())) in seen:
                break
            pairs, normals, rhs = pairs[keep], normals[keep], rhs[keep]
        return d, cg, pairs[rhs == 0.0]

    def _dense_columns(self, pairs, normals):
        """Constraint columns a_s = J_s^T n_s on the free dofs they touch: ``(touched (t,), a (t, m) dense)``."""
        nodes = self._knodes[pairs[:, 0]]
        basis = self._kbasis[pairs[:, 0]]
        free = np.asarray(self.free[:, 0])
        rows = (nodes[:, :, None] * 3 + np.arange(3)).reshape(len(pairs), 24)
        vals = (basis[:, :, None] * normals[:, None, :] * free[nodes][:, :, None]).reshape(len(pairs), 24)
        nz = vals != 0.0
        touched = np.unique(rows[nz])
        a = np.zeros((len(touched), len(pairs)))
        cols = np.broadcast_to(np.arange(len(pairs))[:, None], rows.shape)
        np.add.at(a, (np.searchsorted(touched, rows[nz]), cols[nz]), vals[nz])
        return touched, a

    def _direction_qp(self, c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals):
        """Degenerate-safe direction (iteration 180): primal active-set QP for

            min 1/2 d^T H d + g^T d   s.t.   a_s^T d >= 0 for the near points (gap < 2 x separation),

        the problem ``_direction(targets=False)`` addresses, solved as in Nocedal & Wright (Algorithm 16.3) from the
        feasible start d = 0. The working set W is kept linearly independent, so its multipliers are unique; the
        heuristic's bulk adds put dependent points into W (at h = 1/64, 932 near points of rank 172), whose min-norm
        multipliers then released points the next round re-added, and the Newton iteration stalled (iteration 179).
        - Each iteration solves the equality QP on W for a step p (projected PCG, tolerance at most 1e-4) and takes
          the largest feasible fraction of it (ratio test over the points outside W). The blocking points join W,
          those independent of W (Gram-Schmidt test, relative ``QP_INDEP``), the earliest first; dependent
          blockers are skipped.
        - After a full step the multipliers lam = A_W^+ (H d + g) are checked; the most negative one leaves W, or,
          once a working set repeats, the negative one of smallest index (Bland's rule).
        Far points are left to the feasible step's truncation. Returns ``(d, cg, held)``, ``held`` = W.
        """
        m = len(near)
        if m == 0:
            d, k = self.pcg(c, dinv, -g, rtol, cg_max)
            return d, int(k), near
        rtol = min(rtol, 1e-4)
        g_flat = np.asarray(g).reshape(-1)
        gnorm = max(float(np.linalg.norm(g_flat)), 1e-300)
        touched, a_t = self._dense_columns(near, near_normals)
        col = np.maximum(np.sqrt((a_t ** 2).sum(axis=0)), 1e-300)
        where = {tuple(p): j for j, p in enumerate(near.tolist())}
        work, basis = [], np.zeros((len(touched), 0))

        def independent(j, basis):
            v = a_t[:, j]
            r = v - basis @ (basis.T @ v)
            r = r - basis @ (basis.T @ r)
            nr = float(np.linalg.norm(r))
            return (r / nr) if nr > QP_INDEP * col[j] else None

        def rebuild(work):
            b = np.zeros((len(touched), 0))
            for j in work:
                v = independent(j, b)
                if v is not None:
                    b = np.concatenate([b, v[:, None]], axis=1)
            return b

        for p in pairs.reshape(-1, 2).tolist():  # warm start: the kept active set, an independent subset
            j = where.get(tuple(p))
            if j is not None and j not in work:
                v = independent(j, basis)
                if v is not None:
                    work.append(j)
                    basis = np.concatenate([basis, v[:, None]], axis=1)
        d = jnp.zeros_like(g)
        s = np.zeros(m)  # a^T d
        cg, seen, bland = 0, set(), False
        trace = os.environ.get("DIFF_VBD_IMPLICIT_TRACE")
        it = 0
        for it in range(QP_MAX_ITER):
            b = -(g + self.hvp(c, d) * self.free)
            if work:
                idx, q, _ = self._projector(near[work], near_normals[work])
                # b (almost) in range(A_W): the projected residual is rounding, a relative tolerance is out of reach
                bt = b.reshape(-1)[jnp.asarray(idx)]
                bb = float(jnp.sum(b * b))
                pb2 = bb - float(jnp.sum((jnp.asarray(q).T @ bt) ** 2))
                if pb2 <= 1e-20 * bb:
                    p, k = jnp.zeros_like(b), 0
                else:
                    p, k = self.pcg_projected(c, dinv, b, rtol, cg_max, idx, q)
            else:
                p, k = self.pcg(c, dinv, b, rtol, cg_max)
            cg += int(k)
            p = p * self.free
            p_t = np.asarray(p).reshape(-1)[touched]
            tp = a_t.T @ p_t
            in_w = np.zeros(m, bool)
            in_w[work] = True
            block = ~in_w & (tp < -QP_BLOCK * col * max(float(np.linalg.norm(p_t)), 1e-300))
            added, skipped = [], 0
            while True:  # ratio test; blockers the cut calls dependent of W are skipped and the test repeated
                alpha, ai = 1.0, None
                if block.any():
                    ai = np.full(m, np.inf)
                    ai[block] = np.maximum(s[block], 0.0) / -tp[block]
                    alpha = min(1.0, float(ai.min()))
                if alpha >= 1.0:
                    break
                ties = np.flatnonzero(ai <= alpha * (1.0 + 1e-9) + 1e-300)
                for j in ties[np.lexsort((ties, ai[ties]))]:
                    v = independent(j, basis)
                    if v is not None:
                        work.append(int(j))
                        added.append(int(j))
                        basis = np.concatenate([basis, v[:, None]], axis=1)
                if added:
                    break
                block[ties] = False
                skipped += len(ties)
            d = d + alpha * p
            s = a_t.T @ np.asarray(d).reshape(-1)[touched]
            if added:
                if trace:
                    print(f"    qp {it} add {len(added)} alpha {alpha:.2e} W {len(work)} skipped {skipped} cg {int(k)}",
                          file=sys.stderr, flush=True)
                continue
            if not work:
                break
            r_t = np.asarray(g + self.hvp(c, d) * self.free).reshape(-1)[touched]
            lam = np.linalg.lstsq(a_t[:, work], r_t, rcond=None)[0]
            neg = np.flatnonzero(lam * col[work] < -1e-6 * gnorm)
            if trace:
                print(f"    qp {it} full step W {len(work)} negative {len(neg)} cg {int(k)} |b| "
                      f"{float(jnp.linalg.norm(b)):.3e} |p| {float(jnp.linalg.norm(p)):.3e} g.d {float(jnp.sum(g * d)):.3e}"
                      f" |r_t| {float(np.linalg.norm(r_t)):.3e} |A lam - r_t| "
                      f"{float(np.linalg.norm(a_t[:, work] @ lam - r_t)):.3e} min lam*col/|g| "
                      f"{float((lam * col[work]).min()) / gnorm:.2e}", file=sys.stderr, flush=True)
            if not len(neg):
                break
            key = frozenset(work)
            bland = bland or key in seen
            seen.add(key)
            if bland:
                drop = min(work[i] for i in neg)
            else:
                drop = work[int(neg[np.argmin(lam[neg] * col[[work[i] for i in neg]])])]
            work.remove(drop)
            basis = rebuild(work)
        if trace:
            print(f"    qp done: {it + 1} iterations, W {len(work)} of {m} near, cg {cg}, bland {bland}",
                  file=sys.stderr, flush=True)
        return d, cg, near[work] if work else near[:0]

    def _direction_dual(self, c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals):
        """Degenerate-safe direction by the dual (iteration 180): the QP of ``_direction_qp``,

            min 1/2 d^T H d + g^T d   s.t.   A^T d >= 0 (near points),   d = H^-1 (A lam - g),  lam >= 0,

        whose dual is min_{lam >= 0} 1/2 (A lam - g)^T H^-1 (A lam - g). With Q (t x r) an orthonormal basis of
        range(A) on the touched dofs and A = Q G: Z = H^-1 Q (r PCG solves), C = Q^T Z = L L^T, w = Q^T H^-1 g. The
        dual is then the nonnegative least squares min |L^T G lam - L^-1 w|^2, which Lawson-Hanson solves exactly
        however degenerate A is (the primal active-set loop took ~400 add/drop iterations per direction at h = 1/64,
        each drop replaced by another point at the boundary). d = Z G lam - H^-1 g. Returns ``(d, cg, held)`` with
        ``held`` the points with lam > 0 (where A^T d = 0 by complementarity) and those whose a^T d >= -1e-6 |a| |H^-1 g|,
        which the feasible step then ignores."""
        m = len(near)
        if m == 0:
            d, k = self.pcg(c, dinv, -g, rtol, cg_max)
            return d, int(k), near
        # the solves' accuracy sets the KKT floor: at 1e-6 the ratio stalled at 1.45e-6 (forced h = 1/16 run)
        rtol = min(rtol, 1e-10)
        touched, a_t = self._dense_columns(near, near_normals)
        u_s, s_v, v_t = np.linalg.svd(a_t, full_matrices=False)
        keep = s_v > 1e-10 * max(float(s_v[0]), 1e-300)
        r = int(keep.sum())
        if r > QP_DUAL_MAX:
            return self._direction_qp(c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals)
        q = u_s[:, :r]
        gq = s_v[:r, None] * v_t[:r]  # G = Q^T A (r x m)
        cg = 0
        n_flat = int(np.prod(g.shape))
        z = np.zeros((len(touched), r))
        zfull = []
        for j in range(r):
            rhs = np.zeros(n_flat)
            rhs[touched] = q[:, j]
            x, k = self.pcg(c, dinv, jnp.asarray(rhs.reshape(g.shape)) * self.free, rtol, cg_max)
            cg += int(k)
            zfull.append(x)
            z[:, j] = np.asarray(x).reshape(-1)[touched]
        hg, k = self.pcg(c, dinv, g, rtol, cg_max)
        cg += int(k)
        cmat = q.T @ z
        cmat = 0.5 * (cmat + cmat.T)
        chol = np.linalg.cholesky(cmat)
        w = q.T @ np.asarray(hg).reshape(-1)[touched]
        bmat = chol.T @ gq
        y = scipy.linalg.solve_triangular(chol, w, lower=True)
        col = np.maximum(np.sqrt((bmat ** 2).sum(axis=0)), 1e-300)
        lam_s, _ = scipy.optimize.nnls(bmat / col, y, maxiter=50 * m)
        lam = lam_s / col
        coef = gq @ lam  # Z G lam = sum_j Z_j (G lam)_j
        d = -hg
        for j in range(r):
            if coef[j] != 0.0:
                d = d + coef[j] * zfull[j]
        d = d * self.free
        # held: the support, and every near point whose linearised gap holds to the solves' accuracy. A point outside
        # the support at the separation with a^T d ~ -1e-9 |a| (PCG rounding) otherwise truncated the feasible step to
        # ~1e-9 (forced h = 1/16 run, step 6); the separation's margin covers such overshoots. A tolerance relative to |d|
        # failed: |d| is itself ~1e-9 near convergence.
        s = a_t.T @ np.asarray(d).reshape(-1)[touched]
        a_norm = np.maximum(np.sqrt((a_t ** 2).sum(axis=0)), 1e-300)
        scale = float(np.linalg.norm(np.asarray(hg).reshape(-1)))  # the solves' size: their rounding is ~rtol of it
        held = (lam > 1e-12 * max(float(lam.max()), 1e-300)) | (s >= -1e-6 * a_norm * scale)
        if os.environ.get("DIFF_VBD_IMPLICIT_TRACE"):
            print(f"    dual: near {m} rank {r} support {int(held.sum())} cg {cg} min a^T d / |a| "
                  f"{float((s / np.maximum(np.sqrt((a_t ** 2).sum(axis=0)), 1e-300)).min()):.2e} g.d "
                  f"{float(jnp.sum(g * d)):.3e}", file=sys.stderr, flush=True)
        return d, cg, near[held]

    def _active_set_robust(self, u, g):
        """``_active_set`` with the KKT residual and the kept points from exact nonnegative least squares on the near
        points (iteration 180): pruned min-norm multipliers can drop a point a degenerate set needs."""
        pairs, normals, residual, near, near_normals = self._active_set(u, g)
        if not len(near):
            return pairs, normals, residual, near, near_normals
        g_flat = np.asarray(g).reshape(-1)
        touched, a_t = self._dense_columns(near, near_normals)
        col = np.maximum(np.sqrt((a_t ** 2).sum(axis=0)), 1e-300)
        lam, rn = scipy.optimize.nnls(a_t / col, g_flat[touched], maxiter=50 * len(near))
        rest = float(np.sum(g_flat ** 2) - np.sum(g_flat[touched] ** 2))
        keep = lam > 1e-8 * max(float(np.linalg.norm(g_flat)), 1e-300)
        return near[keep], near_normals[keep], float(np.sqrt(rn ** 2 + max(rest, 0.0))), near, near_normals

    def _projector(self, pairs, normals):
        """Orthonormal basis of range(A) for ``pcg_projected``, on the degrees of freedom the constraints touch.

        A (dofs x m, free rows) has columns a_s = J_s^T n_s. Many constraint points share a cell's nodes, so A is
        strongly rank deficient (a flat contact patch: up to ~30 points per cell face, 4 face nodes). The basis is
        taken from the smaller Gram matrix, A^T A (m x m) or A A^T on the t touched dofs (t x t), by a symmetric
        eigendecomposition with relative cut 1e-12; a dense pseudo-inverse of A^T A would be O(m^3) and was hours at
        m ~ 1e4 (drop8k landing). Returns padded device arrays ``(idx (T,), q (T, R))`` and A (host, sparse).
        """
        t_start = time.perf_counter()
        count = len(pairs)
        nodes = self._knodes[pairs[:, 0]]
        basis = self._kbasis[pairs[:, 0]]
        free = np.asarray(self.free[:, 0])
        rows = (nodes[:, :, None] * 3 + np.arange(3)).ravel()
        vals = (basis[:, :, None] * normals[:, None, :] * free[nodes][:, :, None]).ravel()
        vals = np.where(np.abs(vals) > 1e-14 * max(np.abs(vals).max(), 1e-300), vals, 0.0)
        cols = np.repeat(np.arange(count), 24)
        a = scipy.sparse.csc_matrix((vals, (rows, cols)), shape=(free.size * 3, count))
        a.eliminate_zeros()
        touched = np.unique(a.indices)
        a_t = a[touched]
        if count <= len(touched):
            w, u = np.linalg.eigh((a_t.T @ a_t).toarray())
            keep = w > 1e-12 * max(w.max(), 1e-300)
            u, w = u[:, keep], w[keep]
            q = np.asarray(a_t @ (u / np.sqrt(w)))
            # A^T A = U W U^T: min-norm solutions from the same factors (they equal LSQR's limits)
            dofs_for = lambda r: np.asarray(a_t @ (u @ ((u.T @ r) / w)))  # A (A^T A)^+ r, on touched rows
            mult_for = lambda g: u @ ((u.T @ np.asarray(a_t.T @ g)) / w)  # (A^T A)^+ A^T g
        else:
            w, v = np.linalg.eigh((a_t @ a_t.T).toarray())
            keep = w > 1e-12 * max(w.max(), 1e-300)
            v, w = v[:, keep], w[keep]
            q = v
            # A A^T = V W V^T on the touched rows
            dofs_for = lambda r: v @ ((v.T @ np.asarray(a_t @ r)) / w)  # (A A^T)^+ A r
            mult_for = lambda g: np.asarray(a_t.T @ (v @ ((v.T @ g) / w)))  # A^T (A A^T)^+ g
        self._pinv = (touched, dofs_for, mult_for)
        t_pad = max(8, 1 << (len(touched) - 1).bit_length())
        r_pad = max(8, 1 << (q.shape[1] - 1).bit_length())
        idx = np.zeros(t_pad, np.int32)
        idx[:len(touched)] = touched
        q_pad = np.zeros((t_pad, r_pad))
        q_pad[:len(touched), :q.shape[1]] = q
        self._t_projector = time.perf_counter() - t_start
        return jnp.asarray(idx), jnp.asarray(q_pad), a

    def solve(self, u0, u_tilde=None, options: NewtonOptions = NewtonOptions(), *, warm_up: bool = True,
              u_prev=None) -> SolveReport:
        """Minimise G from ``u0``. ``u_prev``: the step's start, where friction is lagged (default ``u0``).

        With contact, ``u0`` must be feasible (every sample beyond ``separation``); every iterate stays so.
        """
        u0 = jnp.asarray(u0, dtype=jnp.float64)
        u_tilde = jnp.zeros_like(u0) if u_tilde is None else jnp.asarray(u_tilde, dtype=jnp.float64)
        u_prev = u0 if u_prev is None else jnp.asarray(u_prev, dtype=jnp.float64)
        if warm_up:  # compile everything outside the timed loop
            c, dinv = self._hessian_data(u0, u_prev)
            g = self._gradient(u0, u_tilde, u_prev)
            self.pcg(c, dinv, -g, 0.5, options.cg_max)[0].block_until_ready()
            self._energy(u0, u_tilde, u_prev).block_until_ready()
            if self.contact is not None:
                self.max_step(u0, g).block_until_ready()
        start = time.perf_counter()
        u = u0
        g = self._gradient(u, u_tilde, u_prev)
        g0 = max(float(jnp.linalg.norm(g)), self.weight_norm)
        e = float(self._energy(u, u_tilde, u_prev))
        pairs, normals, residual = (np.zeros((0, 2), int), np.zeros((0, 3)), float(jnp.linalg.norm(g)))
        near, near_normals = pairs, normals
        if self.contact is not None:
            pairs, normals, residual, near, near_normals = self._active_set(u, g)
        ratio = residual / g0 if g0 > 0 else 0.0
        newton = cg_total = truncations = 0
        converged = ratio <= options.tol
        stalled = False
        best, since_best = ratio, 0
        lowest = ratio
        robust = False
        trace = bool(os.environ.get("DIFF_VBD_IMPLICIT_TRACE"))
        while not converged and newton < options.max_newton:
            t_iter = time.perf_counter()
            c, dinv = self._hessian_data(u, u_prev)
            rtol = min(options.forcing_max, ratio ** FORCING_POW)
            exclude = None
            held = None
            if self.contact is not None and robust:
                d, k, held = self._direction_dual(c, dinv, g, rtol, options.cg_max, pairs, normals, near, near_normals)
                if len(held):
                    exclude = np.zeros(self._exclude_none.shape, bool)
                    exclude[held[:, 0], held[:, 1]] = True
                    exclude = jnp.asarray(exclude)
            elif self.contact is not None:
                d, k, held = self._direction(c, dinv, g, rtol, options.cg_max, pairs, normals, near, near_normals)
                if float(jnp.sum(g * d)) >= 0.0:  # targets made it non-descent: fall back to truncation
                    d, k2, held = self._direction(c, dinv, g, rtol, options.cg_max, pairs, normals, near, near_normals,
                                                  targets=False)
                    k = int(k) + int(k2)
                if len(held):
                    exclude = np.zeros(self._exclude_none.shape, bool)
                    exclude[held[:, 0], held[:, 1]] = True
                    exclude = jnp.asarray(exclude)
            else:
                d, k = self.pcg(c, dinv, -g, rtol, options.cg_max)
            cg_total += int(k)
            t_dir = time.perf_counter()
            slope = float(jnp.sum(g * d))
            step = 1.0
            if self.contact is not None:
                step = float(self.max_step(u, d, exclude))
                truncations += int(step < 1.0)
            g_trial = None
            for _ in range(options.max_backtracks):
                trial = u + step * d
                e_trial = float(self._energy(trial, u_tilde, u_prev))
                if e_trial <= e + options.armijo * step * slope:
                    break
                if abs(e_trial - e) <= options.rounding * max(abs(e), 1.0):
                    # the energy cannot rank the trial at this precision: accept it if the gradient norm falls
                    g_trial = self._gradient(trial, u_tilde, u_prev)
                    if float(jnp.linalg.norm(g_trial)) < float(jnp.linalg.norm(g)):
                        break
                    g_trial = None
                step *= 0.5
            u, e = trial, e_trial
            g = self._gradient(u, u_tilde, u_prev) if g_trial is None else g_trial
            residual = float(jnp.linalg.norm(g))
            if self.contact is not None:
                active_set = self._active_set_robust if robust else self._active_set
                pairs, normals, residual, near, near_normals = active_set(u, g)
            ratio = residual / g0
            if trace and self.contact is not None and step < 1e-6:
                ds = np.asarray(contact_lib.sample_values(self._kdev, d * self.free))
                gaps_now, normals_now = (np.asarray(t) for t in self._constraints(u - step * d))
                rate = np.einsum("si,sci->sc", ds, normals_now)
                room = np.maximum(gaps_now - self.contact.separation, 0.0)
                alpha = np.where(rate < 0, room / np.where(rate < 0, -rate, 1.0), np.inf)
                if exclude is not None:
                    alpha = np.where(np.asarray(exclude), np.inf, alpha)
                s_min, c_min = np.unravel_index(np.argmin(alpha), alpha.shape)
                in_held = held is not None and any((held[:, 0] == s_min) & (held[:, 1] == c_min)) if len(held) else False
                print(f"    limiter point {s_min} collider {c_min}: gap {gaps_now[s_min, c_min]:.3e} rate {rate[s_min, c_min]:.3e}"
                      f" alpha {alpha[s_min, c_min]:.3e} held {in_held} |d|max {np.abs(np.asarray(d)).max():.3e}"
                      f" n_alpha<1e-6 {(alpha < 1e-6).sum()}", file=sys.stderr, flush=True)
            if trace:
                t_end = time.perf_counter()
                print(f"  it {newton} ratio {ratio:.2e} step {step:.2e} slope {slope:.3e} e {e:.6e} held {0 if held is None else len(held)} cg {int(k)} active {len(pairs)} near {len(near)}"
                      f" dir {t_dir - t_iter:.2f}s rest {t_end - t_dir:.2f}s", file=sys.stderr, flush=True)
            newton += 1
            converged = ratio <= options.tol
            if ratio < 0.5 * best:
                best, since_best = ratio, 0
            else:
                since_best += 1
            lowest = min(lowest, ratio)
            # rounding floor: below stall_ratio and not halving for stall_passes iterations (the test uses the lowest
            # ratio reached, so an improvement just short of halving does not hide it)
            if not converged and lowest <= options.stall_ratio and since_best >= options.stall_passes:
                converged = stalled = True
            if (ROBUST and not robust and not converged and self.contact is not None and since_best >= ROBUST_AFTER
                    and ratio > options.stall_ratio and abs(slope) < ROBUST_SLOPE * max(abs(e), 1.0)):
                robust = True  # the working-set heuristic is not making progress: degenerate-safe QP from here on
                best, since_best = ratio, 0
                if trace:
                    print(f"  switching to the degenerate-safe direction at it {newton} (ratio {ratio:.2e})",
                          file=sys.stderr, flush=True)
        u.block_until_ready()
        seconds = time.perf_counter() - start
        return SolveReport(np.asarray(u), bool(converged), newton, cg_total, ratio, e, float(self.elastic(u)), seconds,
                           truncations, stalled, len(pairs))
