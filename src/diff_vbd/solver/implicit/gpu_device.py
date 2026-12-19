"""Stage 5 of the CUDA path (research programme, 2026-12-17 amendment): the working set on the device.

Stage 5a: ``Problem._direction``'s rounds (adds with the ratio band, releases, the ``seen`` test) as one jitted
``lax.while_loop`` with fixed capacities, built from the stage-1/2 kernels; the set bookkeeping that ``GpuProblem``
keeps on the host (iteration 175) runs on the device, so a direction is one call and one small read.

The working set is a list of pair ids ``s * C + c`` with a target ``rhs`` each, in the host's order (appends at the
end, releases compacted in order), so the sets are the reference's own. ``seen`` holds an order-independent hash and
the size of every set a round started from. On overflow of a capacity the call reports it and the host rounds of
``GpuProblem`` take over for that direction.
"""

import functools
import os
import sys
import time

import numpy as np

from diff_vbd.solver.implicit import contact as contact_lib
from diff_vbd.solver.implicit import newton
from diff_vbd.solver.implicit.gpu import make_gpu_problem

HASH_SLOTS = max(32, newton.ADD_ROUNDS + newton.ACTIVE_ROUNDS + 8)  #: >= the rounds of one direction
#: largest dense factor size on the device: tri_pchol keeps 12 T bytes in shared memory (99 KB a block on sm_89) and
#: needs 3 T^2 doubles of work; a step or direction that needs more is solved on the host (a rare exit)
#: warm-start each working-set round's projected PCG from the previous round's direction (iteration 182)
WARM_ROUNDS = os.environ.get("DIFF_VBD_IMPLICIT_WARM", "0") != "0"
RESUME = os.environ.get("DIFF_VBD_IMPLICIT_RESUME", "1") != "0"  #: resume an overflowed step from its last iterate (iteration 188)
TCAP_MAX = int(os.environ.get("DIFF_VBD_IMPLICIT_TCAP_MAX", 8192))
#: tri_pchol_l + cuSOLVER for the r x r part, instead of tri_pchol's single-block kernels (iteration 183)
PCHOL_LIB = os.environ.get("DIFF_VBD_IMPLICIT_PCHOL_LIB", "0") != "0"  # off: slower in the solver (iteration 183)
RCAP_DIV = int(os.environ.get("DIFF_VBD_IMPLICIT_RCAP_DIV", 4))  #: rank capacity tcap / RCAP_DIV for the library part
#: warm-started pruning (iteration 190): an active-set evaluation inside a step starts from the near points the
#: previous evaluation did not drop, instead of from all of them; any settled set gives a valid (upper-bound) KKT
#: residual. When the warm evaluation shows no progress the cold one is used instead.
PRUNE_WARM = os.environ.get("DIFF_VBD_IMPLICIT_PRUNE_WARM", "0") != "0"
#: next step's capacities from the step's last Newton iteration instead of its maximum (iteration 199): the h = 1/32
#: landing step ran all 1,490 factorisations at T = 2048, set by the previous step's opening peak, with rank <= 211.
#: A step that needs more overflows and resumes with larger capacities, as before. 1: all three capacities; 2: the
#: factor capacity tcap only, the set and near capacities from the step maximum (iteration 200: gyroid 1/32 -23 %,
#: 1/16 -11 %, bowl 32 +7 %; mode 1 overflows the landing's set capacity, iteration 199). 0: the maximum.
#: 3 (default since iteration 201): tcap from the last iteration only when that is at least 4x below the step
#: maximum's, else from the maximum. Each new capacity shape costs ~0.2 s to load, and mode 2's small shrinks cost the
#: bowl 0.7-1 s; mode 3 keeps the landing's 2048 -> 256 drop (gyroid 1/32 -29 %, 1/16 -9 %, bowl -1 % against 0).
CAPS_LAST = int(os.environ.get("DIFF_VBD_IMPLICIT_CAPS_LAST", "3"))
#: shrink the set and near capacities only when the need falls 4x below the current ones (iteration 203): each new
#: capacity shape retraces newton_step (~0.1-0.16 s tracing + ~0.09 s lowering per shape, which the persistent cache
#: does not skip), and after the landing the set capacity halves every few steps. Default since iteration 203 (gyroid
#: 1/16 -13 %, bowl 32 -4 %, gyroid 1/32 within the spread); DIFF_VBD_IMPLICIT_CAPS_HYST=0 restores the plain rule.
CAPS_HYST = os.environ.get("DIFF_VBD_IMPLICIT_CAPS_HYST", "1") != "0"
#: per-Newton-iteration device trace (iteration 204): ratio, feasible and accepted step, slope, set size, rounds, CG
TRACE_ITER = os.environ.get("DIFF_VBD_IMPLICIT_TRACE_ITER", "0") != "0"
#: near band of the direction rounds only (iteration 206): points with gap < DIR_NEAR_MULT * sep that would cross are
#: added held at their gap instead of as targets, so they no longer truncate the redone direction (the landing's mode
#: A, iteration 204), while the active set and its pruned multipliers keep the NEAR_MULT band (a wide band there costs
#: the bowl 3-5x more pruning factorisations, iteration 205). Defaults to NEAR_MULT. FAILS at 30 and 100: the device
#: stalls (flag 4) on every landing step and the host re-solves them (iteration 206); kept only as a record.
DIR_NEAR_MULT = float(os.environ.get("DIFF_VBD_IMPLICIT_DIR_NEAR_MULT", "0")) or None
#: points the previous active-set evaluation dropped and whose gap is >= PRUNE_SLACK * sep start the pruning dead
#: (iteration 207): with a wide near band the pruning re-examines hundreds of slack points each Newton iteration (bowl
#: 3-5x the factorisations at band 100, iteration 205). Points nearer than that are always re-examined. 0: off.
#: FAILS at band 100 with 10: 16 of 21 gyroid 1/32 steps stall (flag 4) and go to the host (iteration 207); a record only.
PRUNE_SLACK = float(os.environ.get("DIFF_VBD_IMPLICIT_PRUNE_SLACK", "0"))
#: middle rung of the redo (iteration 216): when the targeted direction (far crossing points moved TARGET_FRAC of their
#: gap) does not descend, retry with them moved REDO_FRAC of their gap before dropping them (the landing's mode A: the
#: target-free direction is cut at the first far point, iteration 215). 0: off (straight to the target-free redo).
REDO_FRAC = float(os.environ.get("DIFF_VBD_IMPLICIT_REDO_FRAC", "0"))
USE_PCHOL = os.environ.get("DIFF_VBD_IMPLICIT_PCHOL", "1") != "0"  #: tri_pchol instead of jnp.linalg.eigh
PCHOL_TOL = float(os.environ.get("DIFF_VBD_IMPLICIT_PCHOL_TOL", "1e-12"))


def _pow2(x, lo=64):
    return max(lo, 1 << (max(int(x), 1) - 1).bit_length())


def make_device_problem():
    import jax
    import jax.numpy as jnp
    import jax.scipy.linalg  # noqa: F401  (factors: solve_triangular)

    GpuProblem = make_gpu_problem()

    def mix(p):
        """A 64-bit mix of a pair id (splitmix64 finaliser)."""
        z = (p.astype(jnp.uint64) + jnp.uint64(0x9E3779B97F4A7C15))
        z = (z ^ (z >> 30)) * jnp.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * jnp.uint64(0x94D049BB133111EB)
        return z ^ (z >> 31)

    class DeviceProblem(GpuProblem):
        def __init__(self, model, material, gravity, *, fixed, dt=None, contact=None):
            super().__init__(model, material, gravity, fixed=fixed, dt=dt, contact=contact)
            self.device_fallbacks = 0
            if contact is None:
                return
            op = self.gpu
            n = op.n
            n3 = 3 * n
            sep = float(contact.separation)
            kn = jnp.asarray(self._knodes, jnp.int32)
            kb = jnp.asarray(self._kbasis)
            free_n = jnp.asarray(self._free_host)
            free3 = self.free
            kdev = self._kdev
            pcgp = self._pcgp
            pcg = op.pcg

            def set_arrays(pair, m, normals_all, ncol, threshold):
                """Rows (M, 24), values (M, 24) of a_s = J_s^T n_s for the first m entries (zero beyond)."""
                mcap = pair.shape[0]
                active = jnp.arange(mcap) < m
                p = jnp.where(active, pair, 0)
                s, c = p // ncol, p % ncol
                nodes = kn[s]
                vals = kb[s][:, :, None] * normals_all[s, c][:, None, :] * free_n[nodes][:, :, None]
                vals = jnp.where(active[:, None, None], vals, 0.0).reshape(mcap, 24)
                if threshold:
                    vmax = jnp.maximum(jnp.max(jnp.abs(vals)), 1e-300)
                    vals = jnp.where(jnp.abs(vals) > 1e-14 * vmax, vals, 0.0)
                rows = (nodes[:, :, None] * 3 + jnp.arange(3)).reshape(mcap, 24)
                return rows, vals

            def factors(rows, vals, tcap):
                """Touched dofs (sorted, as np.unique), local rows, and the eigen-factors of A A^T on them."""
                nz = vals != 0.0
                mark = jnp.zeros(n3, jnp.int32).at[rows].max(nz.astype(jnp.int32))
                nt = jnp.sum(mark).astype(jnp.int32)
                loc = (jnp.cumsum(mark) - 1).astype(jnp.int32)
                rows_l = jnp.where(nz, loc[rows], tcap)
                idx = jnp.nonzero(mark, size=tcap, fill_value=0)[0].astype(jnp.int32)
                outer = vals[:, :, None] * vals[:, None, :]
                gram = jnp.zeros((tcap, tcap)).at[rows_l[:, :, None], rows_l[:, None, :]].add(outer, mode="drop")
                if USE_PCHOL and PCHOL_LIB:
                    # pivoted factor on the device; L^T L = R R^T, Q = L R^-T, W = Q R^-1 by cuSOLVER / cuBLAS
                    lt, rank, _ = jax.ffi.ffi_call("tri_pchol_l", (
                        jax.ShapeDtypeStruct((tcap, tcap), jnp.float64), jax.ShapeDtypeStruct((1,), jnp.int32),
                        jax.ShapeDtypeStruct((tcap * tcap + 2 * tcap + 8,), jnp.float64)))(
                        gram, tol=np.float64(PCHOL_TOL))
                    # the rank is small next to tcap (median 134 at T = 1024-4096, iteration 183), so the library
                    # work runs on the first rcap rows only; a larger rank reports an overflow (nt > tcap), and the
                    # caller grows tcap, hence rcap, as for any capacity
                    r = rank[0]
                    rcap = max(64, tcap // RCAP_DIV)
                    ltr = lt[:rcap]
                    pad = (jnp.arange(rcap) >= r).astype(jnp.float64)
                    rr = jnp.linalg.cholesky(ltr @ ltr.T + jnp.diag(pad))
                    qt = jax.scipy.linalg.solve_triangular(rr, ltr, lower=True)          # Q^T = R^-1 L^T
                    wt = jax.scipy.linalg.solve_triangular(rr, qt, lower=True, trans="T")  # W^T = R^-T Q^T
                    qm = jnp.zeros((tcap, tcap)).at[:, :rcap].set(qt.T)
                    wm = jnp.zeros((tcap, tcap)).at[:, :rcap].set(wt.T)
                    nt_flag = jnp.where(r > rcap, tcap + 1, nt).astype(nt.dtype)
                    return nt_flag, rows_l, idx, qm, wm, jnp.minimum(r, rcap)
                if USE_PCHOL:
                    qm, wm, rank, _ = jax.ffi.ffi_call("tri_pchol", (
                        jax.ShapeDtypeStruct((tcap, tcap), jnp.float64), jax.ShapeDtypeStruct((tcap, tcap), jnp.float64),
                        jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((3 * tcap * tcap,), jnp.float64)))(
                        gram, tol=np.float64(PCHOL_TOL))
                    return nt, rows_l, idx, qm, wm, rank[0]
                w, v = jnp.linalg.eigh(gram)
                w, v = w[::-1], v[:, ::-1]
                keep = w > 1e-12 * jnp.maximum(w[0], 1e-300)
                winv = jnp.where(keep, 1.0 / jnp.where(keep, w, 1.0), 0.0)
                return nt, rows_l, idx, v * keep[None, :], v * jnp.sqrt(winv)[None, :], jnp.sum(keep).astype(jnp.int32)

            def a_t(rows_l, vals, y):
                return jnp.sum(vals * jnp.append(y, 0.0)[rows_l], axis=1)

            def a_r(rows_l, vals, r, tcap):
                return jnp.zeros(tcap).at[rows_l].add(vals * r[:, None], mode="drop")

            @functools.partial(jax.jit, static_argnums=(8, 9, 10))
            def direction(c, dinv, g, rtol, gaps, normals_all, pair0, m0, mcap, tcap, maxiter, targets):
                dir_near = DIR_NEAR_MULT or newton.NEAR_MULT
                ncol = gaps.shape[1]
                npairs = gaps.size
                gnorm = jnp.maximum(jnp.linalg.norm(g), 1e-300)
                rhs0 = jnp.zeros(mcap)
                pair_init = jnp.full(mcap, -1, jnp.int32).at[:pair0.shape[0]].set(pair0)

                def solve(pair, rhs, m, d_prev, warm):
                    rows, vals = set_arrays(pair, m, normals_all, ncol, True)
                    nt, rows_l, idx, q, wf, rank = factors(rows, vals, tcap)
                    tmask = jnp.arange(tcap) < nt
                    y = wf @ (wf.T @ a_r(rows_l, vals, rhs, tcap))
                    d_p = jnp.zeros(n3).at[idx].add(jnp.where(tmask, y, 0.0)).reshape(n, 3) * free3
                    b = -(g + op.matvec(c, d_p) * free3)
                    # tri_pcgp reads counts[0] rows of idx / q: clamp to the capacity (a set touching more dofs than
                    # tcap is reported through nt and redone with larger caps; unclamped it read past q, bowl 1/16,
                    # iteration 186)
                    counts = jnp.stack([jnp.minimum(nt, tcap).astype(jnp.int32), jnp.minimum(rank, tcap)])

                    def project(x):  # onto the null space of this round's constraints (q: orthonormal range basis)
                        xt = jnp.where(tmask, x.reshape(-1)[idx], 0.0)
                        return x - jnp.zeros(n3).at[idx].add(jnp.where(tmask, q @ (q.T @ xt), 0.0)).reshape(n, 3)

                    def projected(_):
                        if not WARM_ROUNDS:
                            dd, k = pcgp(c, dinv, b, rtol, idx, q, counts, maxiter)
                            return dd + d_p, k
                        # warm start from the previous round's direction: consecutive rounds differ by a few points,
                        # and each cold solve cost ~85 CG (h = 1/32 landing, iteration 181). Solve for the correction
                        # with the tolerance rescaled so the stop test stays relative to the cold right-hand side.
                        x0 = jnp.where(warm, project((d_prev - d_p) * free3) * free3, 0.0)
                        b2 = b - op.matvec(c, x0) * free3
                        nb, nb2 = jnp.linalg.norm(project(b)), jnp.linalg.norm(project(b2))
                        rtol2 = jnp.minimum(1.0, rtol * nb / jnp.maximum(nb2, 1e-300))
                        dd, k = pcgp(c, dinv, b2, rtol2, idx, q, counts, maxiter)
                        return dd + x0 + d_p, k

                    def plain(_):
                        dd, k = pcg(c, dinv, -g, rtol, maxiter)
                        return dd, k

                    d, k = jax.lax.cond(m > 0, projected, plain, None)
                    # release multipliers mu = A^T G^+ (H d + g)
                    r = (op.matvec(c, d) * free3 + g).reshape(-1)[idx]
                    mu = a_t(rows_l, vals, wf @ (wf.T @ jnp.where(tmask, r, 0.0)))
                    col = jnp.sqrt(jnp.sum(vals * vals, axis=1))
                    keep = ~(mu * col < -1e-8 * gnorm)
                    return d, k, keep, nt

                def crossing(d, pair, m):
                    ds = contact_lib.sample_values(kdev, d * free3)
                    after = gaps + jnp.einsum("si,sci->sc", ds, normals_all)
                    cand = (after < sep) & ((targets > 0) | (gaps < dir_near * sep))
                    far = cand & (gaps >= dir_near * sep)
                    tc = (gaps - sep) / jnp.maximum(gaps - after, 1e-300)
                    tmin = jnp.min(jnp.where(far, tc, jnp.inf))
                    cand = cand & (~far | (tc <= newton.ADD_BAND * tmin))
                    inset = jnp.zeros(npairs, bool).at[jnp.where(jnp.arange(mcap) < m, pair, npairs)].set(
                        True, mode="drop")
                    return (cand.reshape(-1) & ~inset)

                def set_hash(pair, m, sel):
                    on = (jnp.arange(mcap) < m) & sel
                    return jnp.sum(jnp.where(on, mix(pair), jnp.uint64(0))), jnp.sum(on).astype(jnp.int32)

                def body(st):
                    pair, rhs, m, rounds, cg, hashes, sizes, _, _, _, _, umax = st
                    h, sz = set_hash(pair, m, jnp.ones(mcap, bool))
                    hashes = hashes.at[rounds].set(h)
                    sizes = sizes.at[rounds].set(sz)
                    d, k, keep, nt = solve(pair, rhs, m, st[7], rounds > 0)
                    cg = cg + k
                    rounds = rounds + 1
                    add = crossing(d, pair, m)
                    n_add = jnp.sum(add).astype(jnp.int32)
                    over = (nt > tcap) | (m + n_add > mcap)

                    def do_add(_):
                        pos = (jnp.cumsum(add) - 1 + m).astype(jnp.int32)  # appended in pair order, as np.argwhere
                        slot = jnp.where(add, pos, mcap)
                        ids = jnp.arange(npairs, dtype=jnp.int32)
                        gap_flat = gaps.reshape(-1)
                        r_add = jnp.where(gap_flat < dir_near * sep, 0.0, targets * (sep - gap_flat))
                        pair2 = pair.at[slot].set(ids, mode="drop")
                        rhs2 = rhs.at[slot].set(r_add, mode="drop")
                        return pair2, rhs2, m + n_add, False

                    def do_release(_):
                        active = jnp.arange(mcap) < m
                        kept = keep & active
                        h2, sz2 = set_hash(pair, m, keep)
                        in_seen = jnp.any((hashes == h2) & (sizes == sz2) & (jnp.arange(HASH_SLOTS) < rounds))
                        stop = (rounds >= newton.ACTIVE_ROUNDS) | (m == 0) | jnp.all(keep | ~active) | in_seen
                        pos = (jnp.cumsum(kept) - 1).astype(jnp.int32)
                        slot = jnp.where(kept, pos, mcap)
                        pair2 = jnp.full(mcap, -1, jnp.int32).at[slot].set(pair, mode="drop")
                        rhs2 = jnp.zeros(mcap).at[slot].set(rhs, mode="drop")
                        m2 = jnp.sum(kept).astype(jnp.int32)
                        return (jnp.where(stop, pair, pair2), jnp.where(stop, rhs, rhs2), jnp.where(stop, m, m2),
                                stop)

                    adding = (n_add > 0) & (rounds < newton.ADD_ROUNDS) & ~over
                    # on an overflow report the size the set needed (m + n_add), not the capped one, so the caller
                    # sizes the capacities from it instead of doubling (iteration 188)
                    attempted = jnp.where(over, m + n_add, 0)
                    pair, rhs, m, stop = jax.lax.cond(adding, do_add, do_release, None)
                    done = stop | over
                    umax = jnp.maximum(umax, jnp.stack([jnp.maximum(m, attempted), nt]))
                    return pair, rhs, m, rounds, cg, hashes, sizes, d, done, over, n_add, umax

                st = (pair_init, rhs0, m0.astype(jnp.int32), jnp.int32(0), jnp.int32(0),
                      jnp.zeros(HASH_SLOTS, jnp.uint64), jnp.zeros(HASH_SLOTS, jnp.int32), jnp.zeros((n, 3)),
                      jnp.bool_(False), jnp.bool_(False), jnp.int32(0), jnp.zeros(2, jnp.int32))
                st = jax.lax.while_loop(lambda s: ~s[8], body, st)
                pair, rhs, m, rounds, cg, _, _, d, _, over, _, umax = st
                held = (jnp.arange(mcap) < m) & (rhs == 0.0)
                exclude = jnp.zeros(npairs, bool).at[jnp.where(held, pair, npairs)].set(True, mode="drop")
                info = jnp.stack([cg, over.astype(jnp.int32), jnp.sum(held).astype(jnp.int32), rounds, m, umax[0],
                                  umax[1]])
                return d, exclude.reshape(gaps.shape), info, pair, rhs

            self._device_direction = direction

            hessian_data = self._hessian_data
            gradient_f = self._gradient
            energy_f = self._energy
            constraints = self._constraints

            def active_set(g, gaps, normals_all, ncap, tcap, prune_rounds, excl=None):
                """``GpuProblem._active_set`` on the device: near pairs (gap < 2 sep, argwhere order), pruned
                min-norm multipliers, the kept pairs (compacted in near order) and the KKT residual."""
                ncol = gaps.shape[1]
                near_mask = (gaps < newton.NEAR_MULT * sep).reshape(-1)
                nn = jnp.sum(near_mask).astype(jnp.int32)
                near = jnp.nonzero(near_mask, size=ncap, fill_value=0)[0].astype(jnp.int32)
                rows, vals = set_arrays(near, nn, normals_all, ncol, False)
                g_flat = g.reshape(-1)
                gscale = jnp.maximum(jnp.linalg.norm(g_flat), 1e-300)
                col = jnp.sqrt(jnp.sum(vals * vals, axis=1))
                valid = jnp.arange(ncap) < nn
                start = valid if excl is None else valid & ~excl[near]

                def lam_of(alive):
                    vm = vals * alive[:, None]
                    nt, rows_l, idx, q, wf, _ = factors(rows, vm, tcap)
                    g_t = jnp.where(jnp.arange(tcap) < nt, g_flat[idx], 0.0)
                    return a_t(rows_l, vm, wf @ (wf.T @ g_t)) * alive, nt, idx, q

                def body(st):
                    alive, _, rounds, _, ntmax, _, _, _, _ = st
                    lam, nt, idx, q = lam_of(alive)
                    neg = (lam * col < -1e-8 * gscale) & alive
                    alive2 = alive & ~neg
                    settled = ~jnp.any(neg) | ~jnp.any(alive2)
                    return alive2, lam, rounds + 1, settled, jnp.maximum(ntmax, nt), alive, nt, idx, q

                st = (start, jnp.zeros(ncap), jnp.int32(0), jnp.bool_(False), jnp.int32(0), start, jnp.int32(0),
                      jnp.zeros(tcap, jnp.int32), jnp.zeros((tcap, tcap)))
                st = jax.lax.while_loop(lambda s: (~s[3]) & (s[2] < prune_rounds), body, st)
                _, lam, prounds, settled, ntmax, used, nt_u, idx_u, q_u = st
                keep = (lam * col > 1e-8 * gscale) & valid

                # the kept set is usually the last pruning round's set: reuse its factor (one tri_pchol call fewer
                # per active-set evaluation, iteration 184); otherwise factor the kept set
                def refactor(_):
                    nt2, _, idx2, q2, _, _ = factors(rows, vals * keep[:, None], tcap)
                    return nt2, idx2, q2

                reuse = jnp.all(keep == used)
                nt, idx, q = jax.lax.cond(reuse, lambda _: (nt_u, idx_u, q_u), refactor, None)
                tmask = jnp.arange(tcap) < nt
                sub = jnp.where(tmask, g_flat[idx], 0.0)
                r_t = sub - q @ (q.T @ sub)
                touched = jnp.zeros(g_flat.shape[0], bool).at[jnp.where(tmask, idx, g_flat.shape[0])].set(
                    True, mode="drop")
                rest = jnp.sum(jnp.where(touched, 0.0, g_flat * g_flat))
                resid = jnp.where(jnp.any(keep), jnp.sqrt(jnp.sum(r_t * r_t) + rest), gscale)
                m = jnp.sum(keep).astype(jnp.int32)
                slot = jnp.where(keep, jnp.cumsum(keep) - 1, ncap).astype(jnp.int32)
                pairs = jnp.full(ncap, -1, jnp.int32).at[slot].set(near, mode="drop")
                over = (nn > ncap) | (ntmax > tcap)
                dropped = jnp.zeros(gaps.size, bool).at[jnp.where(valid & ~keep, near, gaps.size)].set(
                    True, mode="drop")
                # work: factorisations of this evaluation (pruning rounds, plus one unless the factor was reused)
                return pairs, m, resid, settled, over, jnp.stack([nn, ntmax, prounds + (~reuse).astype(jnp.int32)]), \
                    dropped

            @functools.partial(jax.jit, static_argnums=(4, 5, 6, 7))
            def newton_step(u0, ut, up, prm, mcap, ncap, tcap, opts):
                """``Problem.solve`` for one time step on the device. opts = (tol, max_newton, cg_max, armijo,
                max_backtracks, rounding, forcing_max, stall_passes, stall_ratio, prune_rounds). Exits early with a
                flag when a capacity overflows, the pruning does not settle, or the heuristic stops making progress
                (flag 4; the host then finishes the step)."""
                (tol, max_newton, cg_max, armijo, max_bt, rounding, forcing_max, stall_passes, stall_ratio,
                 prune_rounds) = opts
                g0w = prm[0]
                g = gradient_f(u0, ut, up)
                e = energy_f(u0, ut, up)
                # prm[1] > 0: resuming an overflowed step (iteration 188) keeps the step's original normaliser
                g0 = jnp.where(prm[1] > 0, prm[1], jnp.maximum(jnp.linalg.norm(g), g0w))
                gaps, normals_all = constraints(u0)
                pairs, m, resid, settled, over, ua, dropped0 = active_set(g, gaps, normals_all, ncap, tcap,
                                                                          prune_rounds)
                ratio = jnp.where(g0 > 0, resid / g0, 0.0)
                flag = jnp.where(over, 1, jnp.where(~settled, 2, 0)).astype(jnp.int32)
                conv = ratio <= tol
                # state: u, g, e, gaps, normals, pairs, m, ratio, newton, cg, trunc, conv, stalled, best, since, lowest, flag
                usage0 = jnp.stack([jnp.int32(0), ua[0], ua[1]])  # max set size, near count, touched dofs
                usage0 = jnp.concatenate([usage0, usage0])  # [3:6]: the same at the last iteration (CAPS_LAST)
                # work counters (iteration 190): direction rounds, redone directions, active-set factorisations,
                # line-search energy evaluations
                work0 = jnp.stack([jnp.int32(0), jnp.int32(0), ua[2], jnp.int32(0)])
                st = (u0, g, e, gaps, normals_all, pairs, m, ratio, jnp.int32(0), jnp.int32(0), jnp.int32(0), conv,
                      jnp.bool_(False), ratio, jnp.int32(0), ratio, flag, usage0, work0, dropped0)

                def cond(s):
                    return (~s[11]) & (s[8] < max_newton) & (s[16] == 0)

                def body(s):
                    (u, g, e, gaps, normals_all, pairs, m, ratio, nw, cgt, trunc, conv, stalled, best, since, lowest,
                     flag, usage, work, dropped) = s
                    c, dinv = hessian_data(u, up)
                    rtol = jnp.minimum(forcing_max, ratio ** newton.FORCING_POW)
                    p0 = pairs[:mcap] if ncap >= mcap else jnp.full(mcap, -1, jnp.int32).at[:ncap].set(pairs)
                    d, ex, info, _, _ = direction(c, dinv, g, rtol, gaps, normals_all, p0, m, mcap, tcap, cg_max,
                                                  newton.TARGET_FRAC)
                    slope = jnp.sum(g * d)

                    def redo_at(frac, prev):
                        def run(_):
                            d2, ex2, info2, _, _ = direction(c, dinv, g, rtol, gaps, normals_all, p0, m, mcap, tcap,
                                                             cg_max, frac)
                            pi = prev[2]
                            return d2, ex2, info2.at[0].add(pi[0]).at[1].max(pi[1]).at[3].add(
                                pi[3] - info[3]).at[5].max(pi[5]).at[6].max(pi[6])
                        return run

                    def redo(_):
                        if REDO_FRAC > 0:  # middle rung (iteration 216): far targets at a smaller fraction first
                            mid = redo_at(REDO_FRAC, (d, ex, info))(None)
                            return jax.lax.cond(jnp.sum(g * mid[0]) >= 0.0, redo_at(0.0, mid), lambda _: mid, None)
                        return redo_at(0.0, (d, ex, info))(None)

                    redone = slope >= 0.0
                    rounds1 = info[3]
                    d, ex, info = jax.lax.cond(redone, redo, lambda _: (d, ex, info), None)
                    slope = jnp.sum(g * d)
                    dover = (info[1] > 0) | (m > mcap)
                    step0 = op.max_step(u, d, ex)
                    gnorm = jnp.linalg.norm(g)

                    def ls_body(ls):
                        i, step, _, _, done, _, _ = ls
                        trial = u + step * d
                        e_t = energy_f(trial, ut, up)
                        armijo_ok = e_t <= e + armijo * step * slope
                        rounding_case = (~armijo_ok) & (jnp.abs(e_t - e) <= rounding * jnp.maximum(jnp.abs(e), 1.0))
                        g_t = jax.lax.cond(rounding_case, lambda _: gradient_f(trial, ut, up),
                                           lambda _: jnp.zeros_like(u), None)
                        grad_ok = rounding_case & (jnp.linalg.norm(g_t) < gnorm)
                        stop = armijo_ok | grad_ok
                        return (i + 1, jnp.where(stop, step, 0.5 * step), step, e_t, stop, grad_ok, g_t)

                    ls = (jnp.int32(0), step0, step0, e, jnp.bool_(False), jnp.bool_(False), jnp.zeros_like(u))
                    ls = jax.lax.while_loop(lambda l: (~l[4]) & (l[0] < max_bt), ls_body, ls)
                    n_ls, _, step_used, e_new, _, have_g, g_t = ls
                    u_new = u + step_used * d
                    g_new = jax.lax.cond(have_g, lambda _: g_t, lambda _: gradient_f(u_new, ut, up), None)
                    gaps2, normals2 = constraints(u_new)
                    if PRUNE_WARM:
                        aw = active_set(g_new, gaps2, normals2, ncap, tcap, prune_rounds, dropped)

                        def cold(_):
                            ac = active_set(g_new, gaps2, normals2, ncap, tcap, prune_rounds)
                            return ac[:5] + (ac[5].at[2].add(aw[5][2]), ac[6])

                        # the warm set is kept when it converges, or improves on the best ratio as the cold rule asks
                        warm_ok = aw[3] & ~aw[4] & ((aw[2] / g0 <= tol) | (aw[2] / g0 < 0.5 * best))
                        pairs2, m2, resid, settled, aover, ua2, dropped2 = jax.lax.cond(
                            warm_ok, lambda _: aw, cold, None)
                    elif PRUNE_SLACK > 0:
                        slack = dropped & (gaps2.reshape(-1) >= PRUNE_SLACK * sep)
                        pairs2, m2, resid, settled, aover, ua2, dropped2 = active_set(
                            g_new, gaps2, normals2, ncap, tcap, prune_rounds, slack)
                        dropped2 = dropped2 | slack
                    else:
                        pairs2, m2, resid, settled, aover, ua2, dropped2 = active_set(
                            g_new, gaps2, normals2, ncap, tcap, prune_rounds)
                    if TRACE_ITER:
                        jax.debug.print("    it {nw} ratio {r:.3e} -> {r2:.3e} step0 {s0:.3e} step {s:.3e} ls {nl} "
                                        "redo {rd} rounds {ro} cg {cg} m {m} -> {m2} held {h} nt {nt} dover {dv}",
                                        nw=nw, r=ratio, r2=resid / g0, s0=step0, s=step_used, nl=n_ls, rd=redone,
                                        ro=jnp.where(redone, rounds1 + info[3], info[3]), cg=info[0], m=m, m2=m2, h=info[2],
                                        nt=info[6], dv=dover)
                    usage_now = jnp.stack([info[5], ua2[0], jnp.maximum(info[6], ua2[1])])
                    usage2 = jnp.concatenate([jnp.maximum(usage[:3], usage_now), usage_now])
                    rounds_all = jnp.where(redone, rounds1 + info[3], info[3])
                    work2 = work + jnp.stack([rounds_all, redone.astype(jnp.int32), ua2[2], n_ls])
                    ratio2 = resid / g0
                    nw2 = nw + 1
                    conv2 = ratio2 <= tol
                    improved = ratio2 < 0.5 * best
                    best2 = jnp.where(improved, ratio2, best)
                    since2 = jnp.where(improved, 0, since + 1)
                    lowest2 = jnp.minimum(lowest, ratio2)
                    stall_now = (~conv2) & (lowest2 <= stall_ratio) & (since2 >= stall_passes)
                    # flag 4: the working-set heuristic makes no progress (newton.ROBUST switch, iteration 180); the
                    # host solves the step again with the degenerate-safe direction
                    no_progress = ((~(conv2 | stall_now)) & (since2 >= newton.ROBUST_AFTER) & (ratio2 > stall_ratio)
                                   & (jnp.abs(slope) < newton.ROBUST_SLOPE * jnp.maximum(jnp.abs(e_new), 1.0))
                                   & newton.ROBUST)
                    flag2 = jnp.where(dover, 3, jnp.where(aover, 1, jnp.where(~settled, 2, jnp.where(
                        no_progress, 4, 0)))).astype(jnp.int32)
                    new = (u_new, g_new, e_new, gaps2, normals2, pairs2, m2, ratio2, nw2, cgt + info[0],
                           trunc + (step0 < 1.0).astype(jnp.int32), conv2 | stall_now, stall_now, best2, since2,
                           lowest2, flag2, usage2, work2, dropped2)
                    # a direction overflow leaves the iterate untouched for the host
                    return jax.tree_util.tree_map(lambda a, b: jnp.where(dover, a, b), (*s[:16], flag2, usage2, work2, dropped), new)

                st = jax.lax.while_loop(cond, body, st)
                (u, g, e, _, _, pairs, m, ratio, nw, cgt, trunc, conv, stalled, best, since, lowest, flag, usage,
                 work, _) = st
                stats = jnp.stack([ratio, e, nw.astype(jnp.float64), cgt.astype(jnp.float64),
                                   trunc.astype(jnp.float64), conv.astype(jnp.float64), stalled.astype(jnp.float64),
                                   m.astype(jnp.float64), flag.astype(jnp.float64), best, since.astype(jnp.float64),
                                   lowest, g0, usage[0].astype(jnp.float64), usage[1].astype(jnp.float64),
                                   usage[2].astype(jnp.float64), *work.astype(jnp.float64),
                                   *usage[3:].astype(jnp.float64)])
                return u, stats

            self._newton_step = newton_step

        def solve(self, u0, u_tilde=None, options=None, *, warm_up=True, u_prev=None):
            """Stage 5b: the whole step on the device (``newton_step``), one read at the end. Capacities only grow:
            on an overflow the step is solved again from u0 with doubled capacities; when the multipliers' pruning
            does not settle, ``GpuProblem.solve`` (host rounds, with the bounded / clipped fallbacks) solves the step."""
            if (os.environ.get("DIFF_VBD_IMPLICIT_DEVICE_STEP", "1") == "0" or self.contact is None
                    or not hasattr(self, "_newton_step")):
                return super().solve(u0, u_tilde, options, warm_up=warm_up, u_prev=u_prev)
            options = options if options is not None else newton.NewtonOptions()
            u0 = jnp.asarray(u0, dtype=jnp.float64)
            u_tilde = jnp.zeros_like(u0) if u_tilde is None else jnp.asarray(u_tilde, dtype=jnp.float64)
            u_prev = u0 if u_prev is None else jnp.asarray(u_prev, dtype=jnp.float64)
            opts = (float(options.tol), int(options.max_newton), int(options.cg_max), float(options.armijo),
                    int(options.max_backtracks), float(options.rounding), float(options.forcing_max),
                    int(options.stall_passes), float(options.stall_ratio), int(newton.PRUNE_ROUNDS))
            prm = jnp.asarray([self.weight_norm, 0.0])
            if not hasattr(self, "_step_caps"):
                self._step_caps = [256, 256, 128]  # mcap, ncap, tcap
            prof = os.environ.get("DIFF_VBD_JAX_PROFILE")  # "first,last,dir": trace solves first..last
            self._solve_calls = getattr(self, "_solve_calls", 0) + 1
            if prof:
                first, last, pdir = prof.split(",")
                if self._solve_calls == int(first):
                    jax.profiler.start_trace(pdir, create_perfetto_trace=True)
            start = time.perf_counter()
            u_start, done = u0, np.zeros(3)  # resume point; Newton, CG, truncations of the overflowed attempts
            for attempt in range(8):
                mcap, ncap, tcap = self._step_caps
                u, stats = self._newton_step(u_start, u_tilde, u_prev, prm, mcap, ncap, tcap, opts)
                st = np.asarray(stats)
                flag = int(st[8])
                if flag in (1, 3):
                    if RESUME:
                        # the returned iterate is the last accepted one (a direction overflow leaves it untouched):
                        # continue from it with the step's g0 instead of solving the step again from u0
                        u_start = u
                        prm = jnp.asarray([self.weight_norm, float(st[12])])
                        done += st[[2, 3, 4]]
                    if tcap >= TCAP_MAX:  # the dense factors would not fit tri_pchol: rare, solve on the host
                        break
                    # jump to the measured need (the near count is exact even on overflow) instead of doubling:
                    # each new capacity recompiles newton_step and reruns the step (6 doublings, 29.7 s, iteration 181)
                    used_m, used_n, used_t = (int(x) for x in st[13:16])
                    size = max(2 * mcap, _pow2(1.5 * max(used_m, used_n) + 32, 128))
                    self._step_caps = [size, size, min(max(2 * tcap, _pow2(1.5 * used_t + 32, 64)), TCAP_MAX)]
                    self.device_fallbacks += 1
                    if os.environ.get("DIFF_VBD_IMPLICIT_TRACE"):
                        print(f"    device step overflow (flag {flag}): caps -> {self._step_caps}", file=sys.stderr,
                              flush=True)
                    continue
                break
            if flag != 0:
                self.device_fallbacks += 1
                if os.environ.get("DIFF_VBD_IMPLICIT_TRACE"):
                    print(f"    device step flag {flag}: host solve", file=sys.stderr, flush=True)
                return super().solve(u0, u_tilde, options, warm_up=False, u_prev=u_prev)
            if prof and self._solve_calls == int(last):
                jax.profiler.stop_trace()
            ratio, e, nw, cgt, trunc, conv, stalled, m = st[:8]
            nw, cgt, trunc = nw + done[0], cgt + done[1], trunc + done[2]
            used_m, used_n, used_t = (int(x) for x in (st[20:23] if CAPS_LAST == 1 else st[13:16]))
            if CAPS_LAST == 2 or (CAPS_LAST == 3 and 4 * _pow2(1.5 * int(st[22]) + 32, 64)
                                  <= _pow2(1.5 * used_t + 32, 64)):
                used_t = int(st[22])
            # next step's capacities from this step's use (the set and near lists share one size)
            # no hysteresis: the factor cost grows with tcap (tri_pchol ~13.9 ms per call at T = 4096 against ~10.9
            # at 1024; iteration 182), and with the persistent compilation cache a capacity change costs little
            size = _pow2(1.5 * max(used_m, used_n) + 32, 128)
            if CAPS_HYST and size < self._step_caps[0] and 4 * size > self._step_caps[0]:
                size = self._step_caps[0]
            self._step_caps = [size, size, min(_pow2(1.5 * used_t + 32, 64), TCAP_MAX)]
            seconds = time.perf_counter() - start
            if os.environ.get("DIFF_VBD_IMPLICIT_TRACE"):
                w = st[16:20]  # this attempt only: direction rounds, redos, active-set factorisations, line search
                print(f"  device step: newton {int(nw)} cg {int(cgt)} ratio {ratio:.2e} caps {self._step_caps} "
                      f"{seconds:.3f}s rounds {int(w[0])} redo {int(w[1])} afact {int(w[2])} ls {int(w[3])} "
                      f"attempt_newton {int(st[2])}", file=sys.stderr, flush=True)
            return newton.SolveReport(np.asarray(u), bool(conv), int(nw), int(cgt), float(ratio), float(e),
                                      float(self.elastic(u)), seconds, int(trunc), bool(stalled), int(m))

        def _caps(self, pairs, near):
            rows = self._knodes[np.concatenate([pairs[:, 0], near[:, 0]])] if len(pairs) + len(near) else np.zeros((0, 8), int)
            t_near = 3 * len(np.unique(rows)) if rows.size else 0
            mcap = _pow2(2 * max(len(pairs), len(near)) + 64)
            tcap = _pow2(2 * t_near + 64)
            return mcap, tcap

        def _direction(self, c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals, targets=True):
            if os.environ.get("DIFF_VBD_IMPLICIT_DEVICE_DIR", "1") == "0" or not hasattr(self, "_gaps_dev"):
                return super()._direction(c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals, targets)
            t0 = time.perf_counter()
            pairs = pairs.reshape(-1, 2)
            ncol = self._gaps_all.shape[1]
            mcap, tcap = self._caps(pairs, near.reshape(-1, 2))
            if tcap > TCAP_MAX:
                self.device_fallbacks += 1
                return super()._direction(c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals, targets)
            pair0 = np.full(mcap, -1, np.int32)
            pair0[:len(pairs)] = pairs[:, 0] * ncol + pairs[:, 1]
            d, exclude, info, pair, rhs = self._device_direction(
                c, dinv, g, jnp.float64(rtol), self._gaps_dev, self._normals_dev, jnp.asarray(pair0),
                jnp.int32(len(pairs)), mcap, tcap, int(cg_max), float(newton.TARGET_FRAC if targets else 0.0))
            info, pair, rhs = jax.device_get((info, pair, rhs))
            cg, over, n_held, rounds, m = (int(x) for x in info[:5])  # info[5:]: the set and factor sizes used
            if over:
                self.device_fallbacks += 1
                if os.environ.get("DIFF_VBD_IMPLICIT_TRACE"):
                    print(f"    device direction overflow (mcap {mcap}, tcap {tcap}): host rounds", file=sys.stderr,
                          flush=True)
                return super()._direction(c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals, targets)
            sel = (np.arange(len(pair)) < m) & (rhs == 0.0)
            held = np.stack([pair[sel] // ncol, pair[sel] % ncol], axis=1).astype(np.int64)
            self._device_exclude = exclude
            if os.environ.get("DIFF_VBD_IMPLICIT_TRACE"):
                print(f"    device direction: rounds {rounds} set {m} held {n_held} cg {cg} mcap {mcap} tcap {tcap} "
                      f"{time.perf_counter() - t0:.3f}s", file=sys.stderr, flush=True)
            return d, cg, held

    return DeviceProblem
