"""Stage-3 study: the Newton direction with the linearised contact constraints by an augmented Lagrangian, no projector.

Direction QP at an iterate: min 1/2 d^T H d + g^T d  s.t.  a_s^T d >= r_s,  r_s = sep (1 + eta) - gap_s,
over candidates (gap < 2 sep, plus points the step would carry below sep). Inequality AL with multipliers mu_s >= 0
and penalty rho: each round solves (H + rho sum_{active} a a^T) d = -g + sum_{active} a (mu + rho r) by the CUDA
PCG (the a a^T blocks have the element pattern: tri_cblocks), then mu <- max(0, mu + rho (r - a^T d)); active =
{mu + rho (r - a^T d) > 0}. The margin eta puts held points slightly outside the separation, so an inexact solve
still moves them outward and the feasible step does not stall on them (no exclusion needed).
Stop test: |g - sum mu_s a_s| with the last direction's multipliers (any mu >= 0 bounds the distance from g to the cone).
Everything here is host orchestration of device kernels; the device-only version is stage 5.
"""
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp

from diff_vbd.solver.implicit import contact as contact_lib
from diff_vbd.solver.implicit.gpu import make_gpu_problem

ETA = 1.0  #: held points aim at sep (1 + ETA); a round's constraints count as met within 0.5 ETA sep
RHO_SCALE = 10.0  #: rho = RHO_SCALE x mean diagonal of H
AL_ROUNDS = 40
MODE = os.environ.get("DIFF_VBD_AL_MODE", "penalty")
BETA_SCALE = float(os.environ.get("DIFF_VBD_BETA", "1e4"))  #: penalty mode: beta = BETA_SCALE x mean diagonal of H
PEN_RTOL = 1e-6
ADD_MAX = 16
RELEASE_MAX = 2
MU_RTOL = 1e-3
INNER_RTOL = 1e-2  #: residual reduction of each AL round's correction solve


def _pad(n):
    return max(64, 1 << (max(n, 1) - 1).bit_length())


def make_al_problem():
    GpuProblem = make_gpu_problem()

    class AlProblem(GpuProblem):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._mu = {}
            self._kn = np.asarray(self.gpu.knodes)
            self._kb = np.asarray(self.gpu.kbasis)
            self._freeh = np.asarray(self.gpu.free)
            self.al_rounds = 0

        def _scatter(self, pairs, normals, coef):
            out = np.zeros((self.gpu.n, 3))
            p = pairs[:, 0]
            np.add.at(out, self._kn[p].ravel(), (self._kb[p][:, :, None] * (coef[:, None] * normals)[:, None, :]).reshape(-1, 3))
            return out * self._freeh[:, None]

        def _gather(self, pairs, normals, d):
            p = pairs[:, 0]
            return np.einsum("pk,pki,pi->p", self._kb[p], d[self._kn[p]] * self._freeh[self._kn[p]][..., None], normals)

        def _active_set(self, u, g):
            gaps, normals = (np.asarray(t) for t in self._constraints(u))
            self._gaps_all, self._normals_all = gaps, normals
            g_flat = np.asarray(g)
            near = np.argwhere(gaps < (2.0 + ETA) * self.contact.separation)
            if len(near) == 0:
                return near, np.zeros((0, 3)), float(np.linalg.norm(g_flat)), near, np.zeros((0, 3))
            n = normals[near[:, 0], near[:, 1]]
            mu = np.array([self._mu.get((int(s), int(c)), 0.0) for s, c in near])
            resid = g_flat - self._scatter(near, n, mu)
            keep = mu > 0
            return near[keep], n[keep], float(np.linalg.norm(resid)), near, n

        def _direction(self, c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals, targets=True):
            if MODE == "al":
                return self._direction_al(c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals, targets)
            # MODE "penalty": stiff penalty beta a a^T on the band's points aimed at sep (1 + ETA); release rounds by
            # the sign of the implied force; points the step would carry below sep (1 + ETA/2) join (at most ADD_MAX
            # rounds). Multipliers mu = beta (r - a^T d) for the stop test.
            op = self.gpu
            sep = self.contact.separation
            eta = ETA * sep
            gaps_all, normals_all = self._gaps_all, self._normals_all
            cand = np.asarray(near, dtype=np.int64).reshape(-1, 2)
            gh = np.asarray(g)
            diag = np.asarray(c[op.diag]).reshape(-1, 9)[:, [0, 4, 8]]
            beta = BETA_SCALE * float(diag.mean())
            cg = 0
            releases = adds = 0
            while True:
                self.al_rounds += 1
                ncand = normals_all[cand[:, 0], cand[:, 1]] if len(cand) else np.zeros((0, 3))
                r = sep + eta - gaps_all[cand[:, 0], cand[:, 1]] if len(cand) else np.zeros(0)
                if len(cand):
                    m = len(cand)
                    mp = _pad(m)
                    pts = np.zeros(mp, np.int32); nn = np.zeros((mp, 3)); w = np.zeros(mp)
                    pts[:m] = cand[:, 0]; nn[:m] = ncand; w[:m] = beta
                    vals = c + op.constraint_blocks(jnp.asarray(pts), jnp.asarray(nn), jnp.asarray(w))
                    rhs = -gh + self._scatter(cand, ncand, beta * r)
                else:
                    vals, rhs = c, -gh
                jinv = jax.ffi.ffi_call("tri_jacobi", jax.ShapeDtypeStruct((op.n, 9), jnp.float64))(vals, op.diag, op.free)
                dj, k = op.pcg(vals, jinv, jnp.asarray(rhs), min(rtol, PEN_RTOL) if len(cand) else rtol, cg_max)
                cg += int(k)
                d = np.asarray(dj)
                ad = self._gather(cand, ncand, d) if len(cand) else np.zeros(0)
                mu = beta * (r - ad)
                ds = np.asarray(contact_lib.sample_values(self._kdev, dj * self.free))
                after = gaps_all + np.einsum("si,sci->sc", ds, normals_all)
                new = np.argwhere(after < sep + 0.5 * eta)
                if len(new) and len(cand):
                    have = set(map(tuple, cand.tolist()))
                    new = np.array([p for p in new.tolist() if tuple(p) not in have], dtype=np.int64).reshape(-1, 2)
                if os.environ.get("DIFF_VBD_IMPLICIT_TRACE"):
                    print(f"    pen cand {len(cand)} new {len(new)} pull {int((mu < 0).sum())} cg {int(k)} "
                          f"min(ad-r) {float((ad - r).min()) if len(cand) else 0:.2e} beta {beta:.2e} g.d {float(np.sum(gh * d)):.3e}",
                          file=sys.stderr, flush=True)
                if len(new) and adds < ADD_MAX:
                    adds += 1
                    cand = np.concatenate([cand, new])
                    continue
                pull = mu < 0
                if pull.any() and releases < RELEASE_MAX:
                    releases += 1
                    cand = cand[~pull]
                    continue
                break
            self._mu = {(int(s), int(cc)): float(v) for (s, cc), v in zip(cand.tolist(), mu) if v > 0}
            return dj, cg, np.zeros((0, 2), np.int64)

        def _direction_al(self, c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals, targets=True):
            op = self.gpu
            sep = self.contact.separation
            eta = ETA * sep
            gaps_all, normals_all = self._gaps_all, self._normals_all
            cand = np.asarray(near, dtype=np.int64).reshape(-1, 2)
            ncand = normals_all[cand[:, 0], cand[:, 1]] if len(cand) else np.zeros((0, 3))
            mu = np.array([self._mu.get((int(s), int(cc)), 0.0) for s, cc in cand])
            r = sep + eta - gaps_all[cand[:, 0], cand[:, 1]] if len(cand) else np.zeros(0)
            diag = np.asarray(c[op.diag]).reshape(-1, 9)[:, [0, 4, 8]]
            rho = RHO_SCALE * float(diag.mean())
            gh = np.asarray(g)
            d = np.zeros_like(gh)
            ad = np.zeros(len(cand))
            cg = 0
            prev_act = None
            for rnd in range(AL_ROUNDS):
                self.al_rounds += 1
                act = (mu + rho * (r - ad)) > 0 if len(cand) else np.zeros(0, bool)
                if act.any():
                    m = int(act.sum())
                    mp = _pad(m)
                    pts = np.zeros(mp, np.int32); nn = np.zeros((mp, 3)); w = np.zeros(mp)
                    pts[:m] = cand[act, 0]; nn[:m] = ncand[act]; w[:m] = rho
                    vals = c + op.constraint_blocks(jnp.asarray(pts), jnp.asarray(nn), jnp.asarray(w))
                    rhs = -gh + self._scatter(cand[act], ncand[act], mu[act] + rho * r[act])
                else:
                    vals, rhs = c, -gh
                jinv = jax.ffi.ffi_call("tri_jacobi", jax.ShapeDtypeStruct((op.n, 9), jnp.float64))(vals, op.diag, op.free)
                dj = jnp.asarray(d)
                res = jnp.asarray(rhs) - op.matvec(vals, dj)  # warm start: solve for the correction
                tol = rtol if rnd == 0 and not act.any() else INNER_RTOL  # each round reduces its correction's residual
                delta, k = op.pcg(vals, jinv, res, tol, cg_max)
                cg += int(k)
                dj = dj + delta
                d = np.asarray(dj)
                ad = self._gather(cand, ncand, d) if len(cand) else np.zeros(0)
                mu_new = np.maximum(0.0, mu + rho * (r - ad)) if len(cand) else mu
                ds = np.asarray(contact_lib.sample_values(self._kdev, dj * self.free))
                after = gaps_all + np.einsum("si,sci->sc", ds, normals_all)
                new = np.argwhere(after < sep + 0.5 * eta)
                if len(new) and len(cand):
                    have = set(map(tuple, cand.tolist()))
                    new = np.array([p for p in new.tolist() if tuple(p) not in have], dtype=np.int64).reshape(-1, 2)
                change = float(np.max(np.abs(mu_new - mu))) if len(cand) else 0.0
                mu = mu_new
                if os.environ.get("DIFF_VBD_IMPLICIT_TRACE"):
                    print(f"    al {rnd} cand {len(cand)} act {int(act.sum())} new {len(new)} cg {int(k)} min(ad-r) "
                          f"{float((ad - r).min()) if len(cand) else 0:.2e} change {change:.2e} mu_max "
                          f"{float(mu.max()) if len(mu) else 0:.2e} rho {rho:.2e} g.d {float(np.sum(gh * d)):.3e}",
                          file=sys.stderr, flush=True)
                if len(new):
                    cand = np.concatenate([cand, new])
                    ncand = np.concatenate([ncand, normals_all[new[:, 0], new[:, 1]]])
                    gn = gaps_all[new[:, 0], new[:, 1]]
                    r = np.concatenate([r, sep + eta - gn])
                    ad = np.concatenate([ad, after[new[:, 0], new[:, 1]] - gn])
                    mu = np.concatenate([mu, np.zeros(len(new))])
                    prev_act = None
                    continue
                act_now = (mu + rho * (r - ad)) > 0 if len(cand) else np.zeros(0, bool)
                met = (not len(cand)) or bool(np.all(ad >= r - 0.5 * eta))
                stable = prev_act is not None and np.array_equal(prev_act, act_now)
                if met and (stable or not act_now.any()):
                    break
                prev_act = act_now
            self._mu = {(int(s), int(cc)): float(v) for (s, cc), v in zip(cand.tolist(), mu) if v > 0}
            return jnp.asarray(d), cg, np.zeros((0, 2), np.int64)

    return AlProblem
