// One time step's whole Newton loop in one persistent cooperative kernel.
//
// The kernel is launched once per time step and stays resident until the stop test is met or the
// budget is spent. Every phase is a loop ``for (i = id; i < items; i += threads)`` over the whole
// grid, and phases are separated by grid barriers; control scalars (residual norms, CG scalars,
// trial energies, pair count) are accumulated on the device and read by every thread after a
// barrier, so all threads take the same branches and nothing returns to the host inside a step.
//
// A Newton pass (the plain-JAX form of the same loop is reference.py):
//   P1  detection reset; primitive radii at the anchor (detect.cu's cell sizes)
//   P2  hash-grid insert | vertex terms (inertia, collider barrier and friction: gradient and 3x3
//       blocks) | per-tet state (elastic.cu tet_state)
//   P3  narrow phase (vertex-triangle, edge-edge) | tet rows: gradient and blocks, summed straight
//       into the block-sparse rows (pcgb.cu's assembly)
//   P4  pair columns (pair.cu: barrier with the lagged Gauss-Newton switch, lagged friction)
//   P5  gradient mask; nearest collider; DAT probe along -g (collider part)
//   P6  DAT probe, pair part
//   P7  contact frame, projector, projected gradient and its norms; block-Jacobi (first pass)
//       -> stop test on the free residual
//   PCG pcgb.cu's loop and preconditioner (double precision)
//   L   slope; energy at the iterate; Armijo backtracking on the clipped (":cv") step
//   U   update, DAT truncation from the anchor (collider and pair parts), travel cap
//
// Before the first pass, with ``own`` set, the kernel measures its own stop threshold (the binding
// used to do this in JAX, at 1 to 19 ms a step):
//   A   at the step's start: detection and gradient only -> RMS of the gradient; then the first
//       iterate, the caller's ``x0`` pulled back from the step's start by DAT
//   B   at the caller's guess: gradient and contact frame with the pair set of A -> free residual
//   threshold = max(stop_ratio * min(A, B), round_off_ratio * A, stop_absolute)
// The first pass reuses A's pair set. With ``own`` 0 the threshold is prm[11] and ``x0`` is taken
// as it is (control runs and the pass-level test).
//
// The coarse inverse is an input: it is built outside (galerkin.cu and a dense factor) on the steps
// that rebuild it. Device functions of detect.cu, pair.cu, elastic.cu and pcgb.cu are reused by
// including those files in namespaces; their kernels are not called.
//
// Differentiation: nothing in this kernel is differentiated. The step's derivative rule is the
// implicit one at the converged state (gradient.py: one adjoint PCG solve with the raw Hessian and
// one VJP of the residual); Newton iterations, DAT, the line search and the pair set carry none.
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include "xla/ffi/api/ffi.h"

namespace dtc {
#include "detect.cu"
}
namespace prc {
#include "pair.cu"
}
namespace elc {
#include "elastic.cu"
}
namespace pbc {
#include "pcgb.cu"
}
namespace psc {
#include "pcgs.cu"
}
#undef MARK
#undef NV
#undef TPB
#undef PER_BLOCK
#undef ROWS

namespace ffi = xla::ffi;
namespace cg = cooperative_groups;

#define ROW_WIDTH 13

// -DNEWTON_MK_PHASES: thread 0 adds %globaltimer nanoseconds per phase to S[16..31] (a phase ends at
// a grid barrier, so its clock spans the whole grid): 0 detection reset and radii, 1 insert + vertex
// terms + tet states, 2 narrow phase + tet rows, 3 pair columns, 4 mask + nearest + probe, 5 probe
// DAT, 6 frame + Jacobi, 7 PCG, 8 slope + energy at the iterate, 9 line-search trials, 10 update and
// collider DAT, 11 pair DAT, 12 truncation.
#ifdef NEWTON_MK_PHASES
__device__ __forceinline__ unsigned long long step_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define MARK(slot)                                   \
  if (tid == 0) {                                    \
    unsigned long long now_ns = step_ns();           \
    a.S[16 + (slot)] += (double)(now_ns - phase_ns); \
    phase_ns = now_ns;                               \
  }
#else
#define MARK(slot)
#endif

struct SA {
  int n, nt, nc, ns, ntri, ne, cap, table, k, m, budget, max_cg, max_bt, has_pairs;
  long long nnz, entries;
  const double *x0, *guess, *target, *prev, *presc, *rest, *mass, *freem, *mu, *lam, *law, *col, *prm, *values, *linv, *rw;
  const int *tets, *sverts, *tris, *edges, *rowptr, *cols, *slots, *diag, *nodes, *empty, *rnode, *rvert;
  double *x, *rows, *stats;
  int* info;
  double *g, *gp, *d, *r, *z, *p, *hp, *y, *xt, *disp, *nrm, *ratios, *room, *dist, *rad, *proj, *jinv, *vb, *dj, *ts,
      *pblk, *vals, *rc, *S, *sph;
  int *flags, *pairs, *types, *head, *next, *cnt;
  unsigned long long* u64;  // 0 min squared distance, 1 triangle radius, 2 edge length, 3 min ratio (bit patterns)
  long long* cells;
  int chunk, interleave;
  // single-precision PCG: float CG vectors and float copies of the operator, as in pcgs.cu
  int single;
  int law_kind;  // 0: stable Neo-Hookean; else elastic.cu's LAW_* of the record ``law``
  elc::LawDims dims;  // the law's validated shape
  int tstride;   // doubles of per-tet state in ``ts``
  int own;      // 1: measure the stop threshold and truncate the first iterate here (stages A and B)
  int stall;    // passes without a tenth's improvement (and no truncation) after which the loop exits; 0: never
  float *fd, *fr, *fz, *fp, *fhp, *fy, *fvals, *fproj, *fjinv, *ffree, *fval, *frw, *fpair, *fcoef;
};

__device__ __forceinline__ double inf_d() { return __longlong_as_double(0x7ff0000000000000LL); }
__device__ __forceinline__ unsigned long long bits(double v) { return (unsigned long long)__double_as_longlong(v); }
__device__ __forceinline__ double unbits(unsigned long long b) { return __longlong_as_double((long long)b); }

// ---- analytic colliders (contact/colliders.py). col: kind, normal(3), offset, center(3), radius, outside, enabled
__device__ __forceinline__ double collider_sd(const double* c, const double* x, double* nrm, double* odist) {
  if (c[0] == 0.0) {
    nrm[0] = c[1]; nrm[1] = c[2]; nrm[2] = c[3];
    *odist = 0.0;
    return c[1] * x[0] + c[2] * x[1] + c[3] * x[2] - c[4];
  }
  double o[3] = {x[0] - c[5], x[1] - c[6], x[2] - c[7]};
  double dist = sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + 1.0e-24);
  double sgn = c[9] != 0.0 ? 1.0 : -1.0;
  for (int i = 0; i < 3; ++i) nrm[i] = sgn * o[i] / dist;
  *odist = dist;
  return c[9] != 0.0 ? dist - c[8] : c[8] - dist;
}

// Distance to and normal of the nearest enabled collider (first minimum).
__device__ void nearest(const SA& a, const double* x, double* dist, double* nrm) {
  double best = inf_d();
  nrm[0] = nrm[1] = nrm[2] = 0.0;
  for (int c = 0; c < a.nc; ++c) {
    const double* cc = a.col + 11 * c;
    if (cc[10] == 0.0) continue;
    double nn[3], od;
    double sd = collider_sd(cc, x, nn, &od);
    if (sd < best) { best = sd; nrm[0] = nn[0]; nrm[1] = nn[1]; nrm[2] = nn[2]; }
  }
  *dist = best;
}

// dat.collider_truncation_ratio
__device__ double collider_ratio(const SA& a, const double* anchor, const double* disp, double relax, double sep) {
  double ratio = 1.0;
  for (int c = 0; c < a.nc; ++c) {
    const double* cc = a.col + 11 * c;
    if (cc[10] == 0.0) continue;
    double r;
    if (cc[0] == 1.0 && cc[9] == 0.0) {
      double limit = fmax(cc[8] - sep, 0.0);
      double o[3] = {anchor[0] - cc[5], anchor[1] - cc[6], anchor[2] - cc[7]};
      double aa = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
      double b = o[0] * disp[0] + o[1] * disp[1] + o[2] * disp[2];
      double q = fmin(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - limit * limit, 0.0);
      bool moving = aa > 0.0;
      double sa = moving ? aa : 1.0;
      double hit = (-b + sqrt(fmax(b * b - sa * q, 0.0))) / sa;
      r = hit * relax >= 1.0 ? 1.0 : relax * hit;
      r = moving ? r : 1.0;
    } else {
      double nn[3], od;
      double sd = collider_sd(cc, anchor, nn, &od);
      r = prc::relaxed_ratio(sd - sep, -(nn[0] * disp[0] + nn[1] * disp[1] + nn[2] * disp[2]), relax);
    }
    ratio = fmin(ratio, r);
  }
  return ratio;
}

// friction.tangent_basis
__device__ __forceinline__ void tangent_basis(const double* n, double* f1, double* f2) {
  double ax[3] = {fabs(n[0]) < 0.9 ? 1.0 : 0.0, fabs(n[0]) < 0.9 ? 0.0 : 1.0, 0.0};
  double c[3] = {n[1] * ax[2] - n[2] * ax[1], n[2] * ax[0] - n[0] * ax[2], n[0] * ax[1] - n[1] * ax[0]};
  double l = sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + 1.0e-24);
  for (int i = 0; i < 3; ++i) f1[i] = c[i] / l;
  f2[0] = n[1] * f1[2] - n[2] * f1[1];
  f2[1] = n[2] * f1[0] - n[0] * f1[2];
  f2[2] = n[0] * f1[1] - n[1] * f1[0];
}

// One vertex's inertia, collider barrier and lagged collider friction: energy, and with ``grad`` the
// gradient (3) and the unmasked 3x3 block (potential.inertia_potential, contact.potential.
// collider_contact_energy, friction.collider_friction_energy).
__device__ double vertex_terms(const SA& a, const prc::Params& P, int v, const double* x, double* grad, double* H) {
  const double* tg = a.target + 3 * v;
  const double* pv = a.prev + 3 * v;
  const double mdt = a.mass[v] / (P.dt * P.dt);
  double r[3] = {x[0] - tg[0], x[1] - tg[1], x[2] - tg[2]};
  double en = 0.5 * mdt * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
  if (grad) {
    for (int i = 0; i < 3; ++i) {
      grad[i] = mdt * r[i];
      for (int j = 0; j < 3; ++j) H[3 * i + j] = i == j ? mdt : 0.0;
    }
  }
  if (!P.enabled) return en;
  for (int c = 0; c < a.nc; ++c) {
    const double* cc = a.col + 11 * c;
    if (cc[10] == 0.0) continue;
    double nn[3], od;
    double gap = collider_sd(cc, x, nn, &od);
    if (gap < P.d_hat) {
      if (!grad) {
        en += P.kappa * prc::gap_energy<double>(P.use_barrier, P.use_cubic, gap, P.d_hat, true);
      } else {
        prc::J s = prc::jvar(gap, 0, 0);
        prc::J E = prc::gap_energy(P.use_barrier, P.use_cubic, s, P.d_hat, true);
        en += P.kappa * E.v;
        const double b1 = P.kappa * E.g[0], b2 = P.kappa * E.gd[0];
        // Hess(gap): 0 for a plane; sgn (I - o o^T / dist^2) / dist for a sphere (n n^T = o o^T / dist^2)
        const double hs = cc[0] == 0.0 ? 0.0 : (cc[9] != 0.0 ? 1.0 : -1.0) / od;
        for (int i = 0; i < 3; ++i) {
          grad[i] += b1 * nn[i];
          for (int j = 0; j < 3; ++j)
            H[3 * i + j] += b2 * nn[i] * nn[j] + b1 * hs * ((i == j ? 1.0 : 0.0) - nn[i] * nn[j]);
        }
      }
    }
    double pn[3], pod;
    double pgap = collider_sd(cc, pv, pn, &pod);
    if (pgap < P.d_hat) {
      prc::J g1 = prc::jvar(pgap, 0, -1);
      prc::J e1 = prc::gap_energy(P.use_barrier, P.use_cubic, g1, P.d_hat, true);
      const double muN = P.mu * P.kappa * fabs(e1.g[0]);
      double f1[3], f2[3];
      tangent_basis(pn, f1, f2);
      double dx[3] = {x[0] - pv[0], x[1] - pv[1], x[2] - pv[2]};
      double s1 = dx[0] * f1[0] + dx[1] * f1[1] + dx[2] * f1[2];
      double s2 = dx[0] * f2[0] + dx[1] * f2[1] + dx[2] * f2[2];
      double slip = sqrt(s1 * s1 + s2 * s2 + 1.0e-24), evh = P.eps_v * P.dt, f0, d1, d2;
      if (slip < evh) {
        double sc = slip / evh;
        f0 = evh * (-(sc * sc * sc) * (1.0 / 3.0) + sc * sc + 1.0 / 3.0);
        d1 = -sc * sc + 2.0 * sc;
        d2 = (2.0 - 2.0 * sc) / evh;
      } else {
        f0 = slip; d1 = 1.0; d2 = 0.0;
      }
      en += muN * f0;
      if (grad) {
        double u1 = s1 / slip, u2 = s2 / slip, q = d1 / slip;
        double ga = muN * d1 * u1, gb = muN * d1 * u2;
        double h11 = muN * (d2 * u1 * u1 + q * (1.0 - u1 * u1));
        double h12 = muN * (d2 * u1 * u2 - q * u1 * u2);
        double h22 = muN * (d2 * u2 * u2 + q * (1.0 - u2 * u2));
        for (int i = 0; i < 3; ++i) {
          grad[i] += ga * f1[i] + gb * f2[i];
          for (int j = 0; j < 3; ++j)
            H[3 * i + j] += f1[i] * (h11 * f1[j] + h12 * f2[j]) + f2[i] * (h12 * f1[j] + h22 * f2[j]);
        }
      }
    }
  }
  return en;
}

// ---- pair.cu's kernels as per-item device functions ---------------------------------------------
__device__ __forceinline__ void load_pair(const double* x, const double* prev, const double* rest, const int* vs,
                                          prc::V<double>* xv, prc::V<double>* pv, prc::V<double>* rv) {
  for (int q = 0; q < 4; ++q) {
    int v = vs[q];
    xv[q] = {x[3 * v], x[3 * v + 1], x[3 * v + 2]};
    pv[q] = {prev[3 * v], prev[3 * v + 1], prev[3 * v + 2]};
    rv[q] = {rest[3 * v], rest[3 * v + 1], rest[3 * v + 2]};
  }
}

__device__ __forceinline__ void friction_scalars(double slip, double evh, double* f0, double* d1, double* d2) {
  if (slip < evh) {
    double sc = slip / evh;
    *f0 = evh * (-(sc * sc * sc) * (1.0 / 3.0) + sc * sc + 1.0 / 3.0);
    *d1 = -sc * sc + 2.0 * sc;
    *d2 = (2.0 - 2.0 * sc) / evh;
  } else {
    *f0 = slip; *d1 = 1.0; *d2 = 0.0;
  }
}

// pair_kernel: thread (pair e, column k) of 16 per pair. Gradient scattered into a.g, masked block
// into a.pblk, and on the step's first pass the diagonal 3x3 blocks into a.dj (block-Jacobi).
__device__ void pair_item(const SA& a, const prc::Params& P, long long t, int np, bool gn, bool first, bool blocks) {
  int e = (int)(t >> 4), k = (int)(t & 15);
  if (e >= np || k >= 12) return;
  if (!blocks && k != 0) return;  // gradient only: column 0 carries it
  double* B = a.pblk + 144 * (size_t)e;
  const int* vs = a.pairs + 4 * e;
  int b = k / 3, j = k % 3;
  double col[12], gr[12];
  for (int p = 0; p < 12; ++p) { col[p] = 0.0; gr[p] = 0.0; }
  if (P.enabled) {
    prc::V<double> xv[4], pv[4], rv[4];
    load_pair(a.x, a.prev, a.rest, vs, xv, pv, rv);
    int type = a.types[e];
    double gx, mx, gp, mp;
    prc::gap_and_mollifier<double>(xv, xv, rv, type, gx, mx);
    prc::gap_and_mollifier<double>(pv, pv, rv, type, gp, mp);
    if (gx < P.d_hat) {
      prc::J E = prc::barrier_jet(xv, rv, type, P, k);
      for (int p = 0; p < 12; ++p) { col[p] = E.gd[p]; gr[p] = E.g[p]; }
      if (gn) {
        prc::V<prc::G> xg[4];
        for (int q = 0; q < 4; ++q) {
          xg[q] = {prc::gconst(xv[q].x), prc::gconst(xv[q].y), prc::gconst(xv[q].z)};
          xg[q].x.g[3 * q] = 1.0; xg[q].y.g[3 * q + 1] = 1.0; xg[q].z.g[3 * q + 2] = 1.0;
        }
        prc::G ggap, gmoll;
        prc::gap_and_mollifier(xg, xv, rv, type, ggap, gmoll);
        prc::J s = prc::jvar(ggap.v, 0, 0);
        double b2 = prc::gap_energy(P.use_barrier, P.use_cubic, s, P.d_hat, true).gd[0];
        b2 = isfinite(b2) ? fmax(b2, 0.0) : 0.0;
        double c = P.kappa * gmoll.v * b2 * ggap.g[k];
        for (int p = 0; p < 12; ++p) col[p] = c * ggap.g[p];
      }
    }
    if (P.mu != 0.0 && gp < P.d_hat) {
      prc::Frame F = prc::friction_frame(pv, rv, type, P);
      double r[3] = {0.0, 0.0, 0.0};
      for (int q = 0; q < 4; ++q) {
        r[0] += F.w[q] * (xv[q].x - pv[q].x);
        r[1] += F.w[q] * (xv[q].y - pv[q].y);
        r[2] += F.w[q] * (xv[q].z - pv[q].z);
      }
      double s1 = r[0] * F.f1[0] + r[1] * F.f1[1] + r[2] * F.f1[2];
      double s2 = r[0] * F.f2[0] + r[1] * F.f2[1] + r[2] * F.f2[2];
      double slip = sqrt(s1 * s1 + s2 * s2 + 1.0e-24), f0, d1, d2;
      friction_scalars(slip, P.eps_v * P.dt, &f0, &d1, &d2);
      double u1 = s1 / slip, u2 = s2 / slip, q = d1 / slip;
      double g1 = F.muN * d1 * u1, g2 = F.muN * d1 * u2;
      double h11 = F.muN * (d2 * u1 * u1 + q * (1.0 - u1 * u1));
      double h12 = F.muN * (d2 * u1 * u2 - q * u1 * u2);
      double h22 = F.muN * (d2 * u2 * u2 + q * (1.0 - u2 * u2));
      double c1 = h11 * F.f1[j] + h12 * F.f2[j], c2 = h12 * F.f1[j] + h22 * F.f2[j];
      for (int p = 0; p < 12; ++p) {
        int aa = p / 3, i = p % 3;
        col[p] += F.w[aa] * F.w[b] * (F.f1[i] * c1 + F.f2[i] * c2);
        gr[p] += F.w[aa] * (g1 * F.f1[i] + g2 * F.f2[i]);
      }
    }
  }
  if (k == 0) {
    for (int p = 0; p < 12; ++p)
      if (gr[p] != 0.0) atomicAdd(a.g + 3 * vs[p / 3] + p % 3, gr[p]);
  }
  if (!blocks) return;
  double fq = a.freem[3 * vs[b] + j];
  for (int p = 0; p < 12; ++p) {
    int aa = p / 3, i = p % 3;
    double value = fq != 0.0 ? col[p] * a.freem[3 * vs[aa] + i] * fq : 0.0;
    B[((aa * 4 + b) * 3 + i) * 3 + j] = value;
    if (first && aa == b && value != 0.0) atomicAdd(a.dj + 9 * (size_t)vs[b] + 3 * i + j, value);
  }
}

// pair_energy_kernel for one pair at positions x
__device__ double pair_energy_item(const SA& a, const prc::Params& P, const double* x, int e) {
  if (!P.enabled) return 0.0;
  const int* vs = a.pairs + 4 * e;
  prc::V<double> xv[4], pv[4], rv[4];
  load_pair(x, a.prev, a.rest, vs, xv, pv, rv);
  int type = a.types[e];
  double gx, mx, gp, mp, en = 0.0;
  prc::gap_and_mollifier<double>(xv, xv, rv, type, gx, mx);
  prc::gap_and_mollifier<double>(pv, pv, rv, type, gp, mp);
  if (gx < P.d_hat) en = P.kappa * mx * prc::gap_energy<double>(P.use_barrier, P.use_cubic, gx, P.d_hat, true);
  if (P.mu != 0.0 && gp < P.d_hat) {
    prc::Frame F = prc::friction_frame(pv, rv, type, P);
    double r[3] = {0.0, 0.0, 0.0};
    for (int q = 0; q < 4; ++q) {
      r[0] += F.w[q] * (xv[q].x - pv[q].x);
      r[1] += F.w[q] * (xv[q].y - pv[q].y);
      r[2] += F.w[q] * (xv[q].z - pv[q].z);
    }
    double s1 = r[0] * F.f1[0] + r[1] * F.f1[1] + r[2] * F.f1[2];
    double s2 = r[0] * F.f2[0] + r[1] * F.f2[1] + r[2] * F.f2[2];
    double slip = sqrt(s1 * s1 + s2 * s2 + 1.0e-24), f0, d1, d2;
    friction_scalars(slip, P.eps_v * P.dt, &f0, &d1, &d2);
    en += F.muN * f0;
  }
  return en;
}

// dat_kernel for one pair: ratios min-scattered onto the pair's vertices
__device__ void dat_item(const SA& a, const double* anchor, const double* disp, int e, double relaxation,
                         double separation) {
  const int* vs = a.pairs + 4 * e;
  int type = a.types[e];
  prc::V<double> av[4], dv[4];
  prc::V<prc::G> xa[4];
  for (int q = 0; q < 4; ++q) {
    int v = vs[q];
    av[q] = {anchor[3 * v], anchor[3 * v + 1], anchor[3 * v + 2]};
    dv[q] = {disp[3 * v], disp[3 * v + 1], disp[3 * v + 2]};
    xa[q] = {prc::gconst(av[q].x), prc::gconst(av[q].y), prc::gconst(av[q].z)};
    xa[q].x.g[3 * q] = 1.0; xa[q].y.g[3 * q + 1] = 1.0; xa[q].z.g[3 * q + 2] = 1.0;
  }
  prc::G dsq = type == 0 ? prc::pt_dist_sq(xa, prc::classify_pt(av)) : prc::ee_dist_sq(xa, prc::classify_ee(av));
  prc::G gapj = prc::msqrt(dsq + 1.0e-24);
  double gap = gapj.v;
  double sa[4] = {1.0, type == 0 ? 0.0 : 1.0, 0.0, 0.0};
  double n[3] = {0.0, 0.0, 0.0};
  for (int q = 0; q < 4; ++q)
    for (int i = 0; i < 3; ++i) n[i] += sa[q] * gapj.g[3 * q + i];
  double nl = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + 1.0e-30);
  for (int i = 0; i < 3; ++i) n[i] /= nl;
  double w[4], closing[4], sign[4], sb[3] = {0.0, 0.0, 0.0}, appa = 0.0, appb = 0.0;
  for (int q = 0; q < 4; ++q) {
    w[q] = gapj.g[3 * q] * n[0] + gapj.g[3 * q + 1] * n[1] + gapj.g[3 * q + 2] * n[2];
    double side_b = 1.0 - sa[q];
    sign[q] = sa[q] - side_b;
    sb[0] += -w[q] * side_b * av[q].x; sb[1] += -w[q] * side_b * av[q].y; sb[2] += -w[q] * side_b * av[q].z;
    closing[q] = -sign[q] * (dv[q].x * n[0] + dv[q].y * n[1] + dv[q].z * n[2]);
    double app = fmax(closing[q], 0.0);
    appa = fmax(appa, app * sa[q]);
    appb = fmax(appb, app * side_b);
  }
  double total = appa + appb, safe_gap = fmax(gap, 1.0e-30);
  double fb = (total > 0.0 && gap >= 2.0 * separation) ? appb / (total > 0.0 ? total : 1.0) : 0.5;
  double minimum = fmin(fmax(0.05, separation / safe_gap), 0.5);
  fb = fmin(fmax(fb, minimum), 1.0 - minimum);
  double pp[3] = {sb[0] + fb * gap * n[0], sb[1] + fb * gap * n[1], sb[2] + fb * gap * n[2]};
  for (int q = 0; q < 4; ++q) {
    double room = sign[q] * ((av[q].x - pp[0]) * n[0] + (av[q].y - pp[1]) * n[1] + (av[q].z - pp[2]) * n[2]) - separation;
    double r = prc::relaxed_ratio(room, closing[q], relaxation);
    if (r < 1.0) prc::atomic_min_nonneg(a.ratios + vs[q], r > 0.0 ? r : 0.0);
  }
}

// ---- elastic.cu's block kernel, per row (tet e, vertex u, component i), from the stored state ----
// a.ts per tet, stable Neo-Hookean: f (0..8), cof (9..17), w (18..29), vol, s_dev, s_vol, s_ff, lam'.
// Another law (a.law_kind): elastic.cu's LAW_STATE layout, which shares f, cof, w and vol.
__device__ __forceinline__ void tet_store(const SA& a, int e) {
  double* st = a.ts + (size_t)a.tstride * (size_t)e;
  if (a.law_kind) {
    elc::law_store(a.x, a.rest, a.tets + 4 * e, a.mu[e], a.lam[e], a.law, a.dims, st);
    return;
  }
  elc::TetState o;
  elc::tet_state(a.x, a.rest, a.tets + 4 * e, a.mu[e], a.lam[e], o);
  for (int c = 0; c < 3; ++c)
    for (int i = 0; i < 3; ++i) {
      st[3 * c + i] = o.f[c][i];
      st[9 + 3 * c + i] = o.cof[c][i];
    }
  for (int v = 0; v < 4; ++v)
    for (int c = 0; c < 3; ++c) st[18 + 3 * v + c] = o.w[v][c];
  st[30] = o.vol; st[31] = o.s_dev; st[32] = o.s_vol; st[33] = 2.0 * o.mu / (o.ic1 * o.ic1); st[34] = o.lam;
}

__device__ void tet_row(const SA& a, long long r, bool blocks) {
  const int e = (int)(r / 12), lane = (int)(r % 12);
  const int* t = a.tets + 4 * e;
  const double* st = a.ts + (size_t)a.tstride * (size_t)e;
  const double* f = st;
  const double* cof = st + 9;
  const double* W = st + 18;
  const double vol = st[30];
  const int u = lane / 3, i = lane % 3;
  double q[9];
  if (a.law_kind) {
    double gv;
    elc::law_row(st, u, i, blocks, &gv, q);
    gv *= vol;
    if (gv != 0.0) atomicAdd(a.g + 3 * t[u] + i, gv);
    if (!blocks) return;
  } else {
    const double s_dev = st[31], s_vol = st[32], s_ff = st[33], lam = st[34];
    const double wf = W[3 * u + 0] * f[0 + i] + W[3 * u + 1] * f[3 + i] + W[3 * u + 2] * f[6 + i];
    const double wc = W[3 * u + 0] * cof[0 + i] + W[3 * u + 1] * cof[3 + i] + W[3 * u + 2] * cof[6 + i];
    {
      const double gv = vol * (s_dev * wf + s_vol * wc);
      if (gv != 0.0) atomicAdd(a.g + 3 * t[u] + i, gv);
    }
    if (!blocks) return;
    for (int b = 0; b < 3; ++b)
      for (int j = 0; j < 3; ++j) {
        double v = s_ff * wf * f[3 * b + j] + lam * wc * cof[3 * b + j];
        if (i == j) {
          v += W[3 * u + b] * s_dev;
        } else {
          const int k = 3 - i - j;
          const double eps = ((j - i + 3) % 3 == 1) ? 1.0 : -1.0;
          for (int aa = 0; aa < 3; ++aa) {
            if (aa == b) continue;
            const int c = 3 - aa - b;
            const double sign = ((b - aa + 3) % 3 == 1) ? -s_vol : s_vol;
            v += W[3 * u + aa] * sign * (-eps * f[3 * c + k]);
          }
        }
        q[3 * b + j] = v;
      }
  }
  const double mu_i = a.freem[3 * t[u] + i] * vol;
  if (mu_i == 0.0) return;
  for (int v = 0; v < 4; ++v) {
    double* V = a.vals + 9LL * a.slots[16LL * e + u * 4 + v] + 3 * i;
    for (int j = 0; j < 3; ++j) {
      const double sv = W[3 * v + 0] * q[j] + W[3 * v + 1] * q[3 + j] + W[3 * v + 2] * q[6 + j];
      const double value = mu_i * a.freem[3 * t[v] + j] * sv;
      if (value != 0.0) atomicAdd(V + j, value);
    }
  }
}

// ---- detect.cu's kernels, per item ----------------------------------------------------------------
__device__ void insert_item(const double* pos, const int* prims, int arity, int i, double h, int mask, int* head,
                            int* next, long long* cells, double* spheres) {
  dtc::V3 m = {0, 0, 0};
  for (int k = 0; k < arity; ++k) {
    dtc::V3 q = dtc::ld(pos, prims[arity * i + k]);
    m.x += q.x; m.y += q.y; m.z += q.z;
  }
  m.x /= arity; m.y /= arity; m.z /= arity;
  double r2 = 0.0;
  for (int k = 0; k < arity; ++k) {
    dtc::V3 d = dtc::sub(dtc::ld(pos, prims[arity * i + k]), m);
    r2 = fmax(r2, dtc::dot(d, d));
  }
  spheres[4 * i] = m.x; spheres[4 * i + 1] = m.y; spheres[4 * i + 2] = m.z; spheres[4 * i + 3] = sqrt(r2);
  long long* c = cells + 3 * i;
  dtc::cell_of(m, h, c);
  int b = dtc::hash3(c[0], c[1], c[2], mask);
  next[i] = atomicExch(head + b, i);
}

// ``rad`` (vertex-local radii, or null): a pair is kept within half the sum of its two primitives'
// radii, a primitive's radius being the largest of its vertices'. ``band`` is then the largest radius
// any vertex can have, which the cells were sized for.
__device__ __forceinline__ double prim_radius(const double* rad, int i0, int i1, int i2) {
  return fmax(rad[i0], fmax(rad[i1], rad[i2]));
}

__device__ void vt_item(const SA& a, const double* pos, long long gid, double band, double h, const double* rad) {
  int s = (int)(gid / 27), o = (int)(gid % 27);
  int dx = o / 9 - 1, dy = (o / 3) % 3 - 1, dz = o % 3 - 1;
  const int mask = a.table - 1;
  const int* head = a.head;
  const int* next = a.next;
  const long long* cells = a.cells;
  const double* spheres = a.sph;
  double band_sq = band * band;
  int v = a.sverts[s];
  dtc::V3 p = dtc::ld(pos, v);
  long long c[3];
  dtc::cell_of(p, h, c);
  long long x = c[0] + dx, y = c[1] + dy, z = c[2] + dz;
  for (int t = head[dtc::hash3(x, y, z, mask)]; t >= 0; t = next[t]) {
    const long long* tc = cells + 3 * t;
    if (tc[0] != x || tc[1] != y || tc[2] != z) continue;
    if (!rad && !dtc::sphere_near(p, spheres + 4 * t, 0.0, band)) continue;
    int i0 = a.tris[3 * t], i1 = a.tris[3 * t + 1], i2 = a.tris[3 * t + 2];
    if (rad) {
      band = 0.5 * (rad[v] + prim_radius(rad, i0, i1, i2));
      band_sq = band * band;
      if (!dtc::sphere_near(p, spheres + 4 * t, 0.0, band)) continue;
    }
    if (i0 == v || i1 == v || i2 == v) continue;
    double sq = dtc::point_triangle(p, dtc::ld(pos, i0), dtc::ld(pos, i1), dtc::ld(pos, i2));
    if (sq <= band_sq) dtc::emit(a.cnt, a.cap, a.pairs, a.types, 0, v, i0, i1, i2, sq, a.u64);
  }
}

__device__ void ee_item(const SA& a, const double* pos, long long gid, double band, const double* rad) {
  int e = (int)(gid / 27), o = (int)(gid % 27);
  int dx = o / 9 - 1, dy = (o / 3) % 3 - 1, dz = o % 3 - 1;
  const int mask = a.table - 1;
  const int* head = a.head + a.table;
  const int* next = a.next + a.ntri;
  const long long* cells = a.cells + 3 * (size_t)a.ntri;
  const double* spheres = a.sph + 4 * (size_t)a.ntri;
  double band_sq = band * band;
  int a0 = a.edges[2 * e], a1 = a.edges[2 * e + 1];
  dtc::V3 p0 = dtc::ld(pos, a0), p1 = dtc::ld(pos, a1);
  const long long* c = cells + 3 * e;
  dtc::V3 mid = {spheres[4 * e], spheres[4 * e + 1], spheres[4 * e + 2]};
  double ra = spheres[4 * e + 3];
  long long x = c[0] + dx, y = c[1] + dy, z = c[2] + dz;
  for (int b = head[dtc::hash3(x, y, z, mask)]; b >= 0; b = next[b]) {
    if (b <= e) continue;
    const long long* bc = cells + 3 * b;
    if (bc[0] != x || bc[1] != y || bc[2] != z) continue;
    if (!rad && !dtc::sphere_near(mid, spheres + 4 * b, ra, band)) continue;
    int b0 = a.edges[2 * b], b1 = a.edges[2 * b + 1];
    if (rad) {
      band = 0.5 * (fmax(rad[a0], rad[a1]) + fmax(rad[b0], rad[b1]));
      band_sq = band * band;
      if (!dtc::sphere_near(mid, spheres + 4 * b, ra, band)) continue;
    }
    if (b0 == a0 || b0 == a1 || b1 == a0 || b1 == a1) continue;
    dtc::V3 q0 = dtc::ld(pos, b0), q1 = dtc::ld(pos, b1);
    if (!dtc::boxes_near(p0, p1, q0, q1, band)) continue;
    double sq = dtc::edge_edge(p0, p1, q0, q1);
    if (sq <= band_sq) dtc::emit(a.cnt, a.cap, a.pairs, a.types, 1, a0, a1, b0, b1, sq, a.u64);
  }
}

// ---- block-Jacobi: pcg.jacobi_from_blocks for one vertex (cyclic Jacobi eigen-decomposition) -------
__device__ void jacobi_block(const double* D, const double* fr, double eps, double* out) {
  double A[3][3], V[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double bij = fr[i] * D[3 * i + j] * fr[j] + (i == j ? 1.0 - fr[i] : 0.0);
      double bji = fr[j] * D[3 * j + i] * fr[i] + (i == j ? 1.0 - fr[i] : 0.0);
      A[i][j] = 0.5 * (bij + bji);
      V[i][j] = i == j ? 1.0 : 0.0;
    }
  for (int sweep = 0; sweep < 16; ++sweep) {
    double off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
    double dg = A[0][0] * A[0][0] + A[1][1] * A[1][1] + A[2][2] * A[2][2];
    if (off <= 1.0e-32 * dg || off == 0.0) break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        double apq = A[p][q];
        if (apq == 0.0) continue;
        double theta = (A[q][q] - A[p][p]) / (2.0 * apq);
        double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < 3; ++k) {
          double akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          double apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; ++k) {
          double vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  double w[3];
  for (int i = 0; i < 3; ++i) w[i] = 1.0 / fmax(A[i][i], eps);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) out[3 * i + j] = V[i][0] * w[0] * V[j][0] + V[i][1] * w[1] * V[j][1] + V[i][2] * w[2] * V[j][2];
}

// The loop's energy at positions ``x`` (inertia, colliders, elasticity, pairs), summed into *slot.
__device__ __forceinline__ void energy_phase(const SA& a, const prc::Params& P, const double* x, int np, double* slot,
                                             long long sid, long long stride) {
  double en = 0.0;
  for (long long v = sid; v < a.n; v += stride) en += vertex_terms(a, P, (int)v, x + 3 * v, nullptr, nullptr);
  for (long long e = sid; e < a.nt; e += stride) {
    if (a.law_kind) {
      en += elc::law_energy(x, a.rest, a.tets + 4 * e, a.mu[e], a.lam[e], a.law, a.dims);
    } else {
      elc::TetState o;
      elc::tet_state(x, a.rest, a.tets + 4 * e, a.mu[e], a.lam[e], o);
      en += o.energy;
    }
  }
  for (long long e = sid; e < np; e += stride) en += pair_energy_item(a, P, x, (int)e);
  pbc::block_add(en, slot);
}

// NewtonCG.propose's ``admissible`` with ``:cv``: the linear clip to the room DAT would grant, then
// each vertex pushed back along its collider's normal to the floor the clip allows. xt = x + step.
__device__ __forceinline__ void trial_vertex(const SA& a, long long v, double alpha, double relax, double sep) {
  const double* x = a.x + 3 * v;
  const double* n = a.nrm + 3 * v;
  double step[3] = {alpha * a.d[3 * v], alpha * a.d[3 * v + 1], alpha * a.d[3 * v + 2]};
  const double dist = a.dist[v];
  const bool finite = isfinite(dist);
  double closing = -(step[0] * n[0] + step[1] * n[1] + step[2] * n[2]);
  double excess = fmax(closing - 0.999 * relax * a.room[v], 0.0);
  if (!finite) excess = 0.0;
  for (int i = 0; i < 3; ++i) step[i] += excess * n[i];
  double trial[3] = {x[0] + step[0], x[1] + step[1], x[2] + step[2]};
  double after, na[3];
  nearest(a, trial, &after, na);
  if (finite && isfinite(after)) {
    double floor = sep + (1.0 - 0.999 * relax) * fmax(dist - sep, 0.0);
    double deficit = fmax(floor - after, 0.0);
    for (int i = 0; i < 3; ++i) step[i] += deficit * na[i];
  }
  for (int i = 0; i < 3; ++i) a.xt[3 * v + i] = x[i] + step[i];
}

__global__ void step_kernel(SA a) {
  cg::grid_group grid = cg::this_grid();
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  // Item ids. ``wsid``: warps interleaved across blocks, lanes consecutive: a warp holds consecutive
  // items (the 16 columns of two pairs take the same branches; accesses coalesce) and small item
  // counts still reach every SM. ``sid``: on small meshes threads interleaved across blocks (uniform
  // FP64 loops over a few thousand vertices spread thinly over all SMs, as pcgb.cu); on large ones
  // ``wsid``. With lanes holding 32 different pairs of one column, the pair phase diverged on every
  // classification branch and ran 2.4 times slower than pair.cu.
  const long long wsid = ((long long)(threadIdx.x >> 5) * gridDim.x + blockIdx.x) * 32 + (threadIdx.x & 31);
  const long long sid = a.interleave ? (long long)threadIdx.x * gridDim.x + blockIdx.x : wsid;
  const long long n3 = 3LL * a.n;
  const double* prm = a.prm;
  const prc::Params P{prm[0], prm[1], prm[2], prm[3], prm[4], prm[5] != 0.0, prm[6] != 0.0, prm[7] != 0.0};
  const double qr = prm[8], relax = prm[9], sep = prm[10], forcing = prm[12];
  double threshold = prm[11];  // with ``own``: replaced after stage B
  const double stop_ratio = prm[21], round_off_ratio = prm[22], stop_absolute = prm[23];
  const double hybrid = prm[13], jeps = prm[14], near_sep = prm[15], probe_sep = prm[16];
  // Line-search and stall constants come from the binding (kernel.py), which the JAX reference shares.
  const double ULP = 2.220446049250313e-16;
  const double armijo = prm[17], round_scale = prm[18] * ULP, stall_gain = prm[19], stall_scale = prm[20] * ULP;
  // Travel cap per update. Two vertices that each move at most this far close a gap by less than
  // relax * (qr - margin), so a pair no detection saw (further apart than qr) stays apart; with
  // margin = d_hat it also stays outside the contact energy's range, so the energy the line search
  // compares misses no term. margin = prm[24] (0: the cap is half the radius).
  const double cap_limit = 0.5 * relax * fmax(qr - prm[24], 0.0);
  // prm[25] != 0: the cap shortens an update as a whole (every vertex by the factor the furthest
  // one needs), which keeps the update on the line the search tested and moves a body in flight
  // without distorting it. 0: each vertex is clipped by itself.
  const bool cap_uniform = prm[25] != 0.0 && a.has_pairs && P.enabled;
  // Vertex-local radii (prm[26] = N > 0, prm[27] = the largest radius): at every detection each
  // vertex gets the radius at which the move it is expected to make fits into N updates, between qr
  // and prm[27]. Expected move: on a step's first detection the way to the inertial target (or to
  // the prescribed position); later the displacement the previous update intended before any
  // truncation. A pair is detected within half the sum of its primitives' radii and a vertex travels
  // at most relax / 2 of its own radius (less the margin), so two primitives no detection paired
  // cannot close the gap between them: sum of their largest moves < relax * (their band - margin).
  const double local_passes = a.has_pairs ? prm[26] : 0.0, radius_max = fmax(prm[27], qr);
  const bool local = local_passes > 0.0;
  const double* rad = local ? a.rad : nullptr;
  const double cap_margin = prm[24];
  // Advancing (prm[28] = the most extra moves per pass, 0: none). When the travel cap, and no contact,
  // stopped some vertices short of where the update meant to take them, the kernel detects again at
  // the position reached and moves on along what is left of the same update, DAT and cap applied
  // against the new pair set, without another Newton solve; again until no vertex is held back by
  // the cap alone. A vertex whose move DAT decided, at a collider or pair, stops for the pass. After
  // every such move the energy is evaluated at the position reached, with the pair set just detected;
  // a move that raises it is undone and ends the pass (the update has run into contacts its line
  // search did not hold, or past the minimum along its path). Each kept move is
  // as safe as an update (fresh detection, same bounds), and a body in flight reaches the point the
  // line search tested. prm[29] > 0 (validation): the call ends after that many moves in all.
  const int advance_max = (a.has_pairs && !local && !cap_uniform) ? (int)prm[28] : 0;
  const int move_budget = (int)prm[29];
  int moves = 0;
  const double band = fmax(local ? radius_max : qr, 1.0e-12);

  pbc::Args pa;
  pa.n = a.n; pa.nt = a.nt; pa.np = 0; pa.k = a.k; pa.m = a.m; pa.max_cg = a.max_cg; pa.nnz = a.nnz;
  pa.forcing = forcing;
  pa.g = a.gp; pa.vblk = nullptr; pa.tblk = nullptr; pa.pblk = a.pblk; pa.proj = a.proj; pa.jinv = a.jinv;
  pa.freem = a.freem; pa.values = a.values; pa.linv = a.linv;
  pa.tets = a.tets; pa.pairs = a.pairs; pa.nodes = a.nodes; pa.empty = a.empty; pa.rowptr = a.rowptr;
  pa.cols = a.cols; pa.slots = a.slots; pa.diag = a.diag; pa.limit = nullptr; pa.rnode = a.rnode; pa.rvert = a.rvert;
  pa.rw = a.rw; pa.entries = a.entries;
  pa.d = a.d; pa.r = a.r; pa.z = a.z; pa.p = a.p; pa.hp = a.hp; pa.y = a.y; pa.rc = a.rc; pa.S = a.S; pa.vals = a.vals;
  pa.info = nullptr; pa.interleave = a.interleave; pa.chunk = a.chunk;
  psc::Args fa;
  fa.n = a.n; fa.nt = a.nt; fa.np = 0; fa.k = a.k; fa.m = a.m; fa.max_cg = a.max_cg; fa.nnz = a.nnz;
  fa.entries = a.entries; fa.forcing = forcing;
  fa.g = a.gp; fa.vblk = nullptr; fa.tblk = nullptr; fa.pblk = a.pblk; fa.proj = a.proj; fa.jinv = a.jinv;
  fa.freem = a.freem; fa.values = a.values; fa.linv = a.linv; fa.rw = a.rw;
  fa.tets = a.tets; fa.pairs = a.pairs; fa.nodes = a.nodes; fa.empty = a.empty; fa.rowptr = a.rowptr;
  fa.cols = a.cols; fa.slots = a.slots; fa.diag = a.diag; fa.limit = nullptr; fa.rnode = a.rnode; fa.rvert = a.rvert;
  fa.d = a.d; fa.rc = a.rc; fa.S = a.S; fa.info = nullptr;
  fa.fd = a.fd; fa.r = a.fr; fa.z = a.fz; fa.p = a.fp; fa.hp = a.fhp; fa.y = a.fy; fa.vals = a.fvals;
  fa.fproj = a.fproj; fa.fjinv = a.fjinv; fa.ffree = a.ffree; fa.fval = a.fval; fa.frw = a.frw;
  fa.fpair = a.fpair; fa.fcoef = a.fcoef; fa.interleave = a.interleave; fa.chunk = a.chunk;
  if (a.single) {  // per-step float copies of what does not change inside a step
    for (long long i = sid; i < n3; i += stride) a.ffree[i] = (float)a.freem[i];
    for (long long i = sid; i < (long long)a.k * a.n; i += stride) a.fval[i] = (float)a.values[i];
    for (long long i = sid; i < a.entries; i += stride) a.frw[i] = (float)a.rw[i];
  }

  // start: x = x0 (with ``own``: the step's start, for stage A); every accumulator at its neutral value
  for (long long i = sid; i < n3; i += stride) a.x[i] = a.own ? a.prev[i] : a.x0[i];
  if (tid == 0) {
    for (int i = 0; i < 32; ++i) a.S[i] = 0.0;
    a.cnt[0] = 0;
    a.u64[0] = bits(inf_d()); a.u64[1] = 0ull; a.u64[2] = 0ull; a.u64[3] = bits(inf_d());
  }
  grid.sync();
#ifdef NEWTON_MK_PHASES
  unsigned long long phase_ns = step_ns();
#endif

  int k = 0, np = 0, found_max = 0, detections = 0, converged = 0, nonfinite = 0;
  double last_free = 0.0;  // the free residual of the latest stop test (stats[3])
  int stalled = 0, flat = 0;  // stall exit (a.stall > 0): thread 0 counts, everyone reads info[5] after a barrier
  double best = 1.0e300;
  double g0 = 0.0, gn_norm = 0.0, min_sq = inf_d();
  int stage = a.own ? 2 : 0;  // 2: stage A (at the step's start), 1: stage B (at the guess), 0: Newton passes
  double rms_start = 0.0, free_guess = 0.0;
  while (k < a.budget) {
    const double* anchor = k == 0 ? a.prev : a.x;
    const bool first = k == 0;
    const bool gn = first || (gn_norm > hybrid * g0);
    const bool blocks = stage == 0;  // stages A and B need the gradient only
    // Stage B and, with ``own``, the first pass keep stage A's pair set (same anchor: the step's start).
    const bool detect = a.has_pairs && (!a.own || stage == 2 || k > 0);
    // P1: detection reset and primitive radii at the anchor
    if (detect) {
      for (long long i = sid; i < 2LL * a.table; i += stride) a.head[i] = -1;
      double tr = 0.0, er = 0.0;
      for (long long t = sid; t < a.ntri; t += stride) {
        dtc::V3 q0 = dtc::ld(anchor, a.tris[3 * t]), q1 = dtc::ld(anchor, a.tris[3 * t + 1]), q2 = dtc::ld(anchor, a.tris[3 * t + 2]);
        dtc::V3 m = {(q0.x + q1.x + q2.x) / 3.0, (q0.y + q1.y + q2.y) / 3.0, (q0.z + q1.z + q2.z) / 3.0};
        dtc::V3 d0 = dtc::sub(q0, m), d1 = dtc::sub(q1, m), d2 = dtc::sub(q2, m);
        tr = fmax(tr, sqrt(fmax(dtc::dot(d0, d0), fmax(dtc::dot(d1, d1), dtc::dot(d2, d2)))));
      }
      for (long long e = sid; e < a.ne; e += stride) {
        dtc::V3 d = dtc::sub(dtc::ld(anchor, a.edges[2 * e]), dtc::ld(anchor, a.edges[2 * e + 1]));
        er = fmax(er, sqrt(dtc::dot(d, d)));
      }
      if (tr > 0.0) atomicMax(a.u64 + 1, bits(tr));
      if (er > 0.0) atomicMax(a.u64 + 2, bits(er));
      if (local) {
        double widest = 0.0;
        for (long long v = sid; v < a.n; v += stride) {
          double sq = 0.0;
          for (int i = 0; i < 3; ++i) {
            const long long c = 3 * v + i;
            const double move = first ? (a.freem[c] != 0.0 ? a.target[c] : a.presc[c]) - a.prev[c] : a.disp[c];
            sq += move * move;
          }
          const double r = fmin(fmax(cap_margin + sqrt(sq) / (0.5 * relax * local_passes), qr), radius_max);
          a.rad[v] = r;
          widest = fmax(widest, r);
        }
        if (widest > 0.0) atomicMax(reinterpret_cast<unsigned long long*>(a.S + 7), bits(widest));
      }
      grid.sync();
      MARK(0);
    }
    // P2: insert | zero the assembled rows | vertex terms | tet states
    if (detect) {
      const double h_tri = band + unbits(a.u64[1]), h_edge = band + unbits(a.u64[2]);
      for (long long t = sid; t < a.ntri; t += stride)
        insert_item(anchor, a.tris, 3, (int)t, h_tri, a.table - 1, a.head, a.next, a.cells, a.sph);
      for (long long e = sid; e < a.ne; e += stride)
        insert_item(anchor, a.edges, 2, (int)e, h_edge, a.table - 1, a.head + a.table, a.next + a.ntri,
                    a.cells + 3 * (size_t)a.ntri, a.sph + 4 * (size_t)a.ntri);
    }
    if (blocks)
      for (long long i = sid; i < 9LL * a.nnz; i += stride) a.vals[i] = 0.0;
    if (first && blocks)
      for (long long i = sid; i < 9LL * a.n; i += stride) a.dj[i] = 0.0;
    for (long long v = sid; v < a.n; v += stride) {
      double H[9];
      vertex_terms(a, P, (int)v, a.x + 3 * v, a.g + 3 * v, H);
      if (!blocks) continue;
      const double* fr = a.freem + 3 * v;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) a.vb[9 * v + 3 * i + j] = H[3 * i + j] * fr[i] * fr[j];
    }
    for (long long e = sid; e < a.nt; e += stride) tet_store(a, (int)e);
    grid.sync();
    MARK(1);
    // P3: narrow phase | tet rows and vertex blocks into the assembled rows | reset of the pass's accumulators
    double h_tri = 0.0;
    if (detect) {
      h_tri = band + unbits(a.u64[1]);
      for (long long gid = wsid; gid < 27LL * a.ns; gid += stride) vt_item(a, anchor, gid, band, h_tri, rad);
      for (long long gid = wsid; gid < 27LL * a.ne; gid += stride) ee_item(a, anchor, gid, band, rad);
    }
#ifndef NEWTON_MK_JOINT_NARROW
    // A barrier between the narrow phase and the tet rows (-DNEWTON_MK_JOINT_NARROW removes it; the
    // build without it is the layout up to iteration 138). Profile slot 14 = tet rows.
    if (detect) {
      grid.sync();
      MARK(2);
    }
#endif
    if (tid == 0) {
      for (int i = 0; i < 6; ++i) a.S[i] = 0.0;
      for (int i = 8; i < 16; ++i) a.S[i] = 0.0;
      a.S[6] = 0.0;  // furthest truncated move of the pass (cap_uniform), as a bit pattern
      a.u64[3] = bits(inf_d());
    }
    for (long long i = sid; i < 2LL * a.m; i += stride) a.rc[i] = 0.0;
    for (long long r = sid; r < 12LL * a.nt; r += stride) tet_row(a, r, blocks);
    for (long long v = sid; blocks && v < a.n; v += stride) {
      const double* B = a.vb + 9 * v;
      double* V = a.vals + 9LL * a.diag[v];
      for (int q = 0; q < 9; ++q)
        if (B[q] != 0.0) atomicAdd(V + q, B[q]);
    }
    grid.sync();
#ifdef NEWTON_MK_PHASES
    MARK(14);
#else
    MARK(2);
#endif
    if (detect) {
      int found = a.cnt[0];
      np = found < a.cap ? found : a.cap;
      if (found > found_max) found_max = found;
      double sq = unbits(a.u64[0]);
      if (sq < min_sq) min_sq = sq;
      ++detections;
      // More pairs than the buffer holds: the pair set is incomplete, so nothing computed from it
      // is of use. Leave now; the caller reads the count and runs the step again with a larger buffer.
      if (found > a.cap) break;
    }
    pa.np = np; fa.np = np;
    // P4: pair columns
    if (np > 0) {
      for (long long t = wsid; t < 16LL * np; t += stride) pair_item(a, P, t, np, gn, first, blocks);
      grid.sync();
      MARK(3);
    }
    // P5: gradient mask, nearest collider, DAT probe along -g (collider part)
    for (long long v = sid; v < a.n; v += stride) {
      double* g = a.g + 3 * v;
      for (int i = 0; i < 3; ++i)
        if (a.freem[3 * v + i] == 0.0) g[i] = 0.0;
      double dist;
      nearest(a, a.x + 3 * v, &dist, a.nrm + 3 * v);
      a.dist[v] = dist;
      a.room[v] = fmax(dist - sep, 0.0);
      double len = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
      double sc = -probe_sep * sep / (len > 0.0 ? len : 1.0);
      double* dp = a.disp + 3 * v;
      for (int i = 0; i < 3; ++i) dp[i] = sc * g[i];
      a.ratios[v] = collider_ratio(a, a.x + 3 * v, dp, relax, sep);
    }
    grid.sync();
    MARK(4);
    // P6: DAT probe, pair part
    if (np > 0) {
      for (long long e = sid; e < np; e += stride) dat_item(a, a.x, a.disp, (int)e, relax, sep);
      grid.sync();
      MARK(5);
    }
    // P7: frame, projector, projected gradient, block-Jacobi, PCG start; detection accumulators reset
    if (tid == 0) { a.cnt[0] = 0; a.u64[0] = bits(inf_d()); a.u64[1] = 0ull; a.u64[2] = 0ull; }
    {
      double gg = 0.0, fg = 0.0, nb = 0.0;
      for (long long v = sid; v < a.n; v += stride) {
        const double* g = a.g + 3 * v;
        const double* dp = a.disp + 3 * v;
        const double* n = a.nrm + 3 * v;
        double r = fmin(fmax(a.ratios[v], 0.0), 1.0);
        if (!P.enabled) r = 1.0;
        if (a.has_pairs) {
          double len = r * sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
          const double limit = local ? 0.5 * relax * fmax(a.rad[v] - cap_margin, 0.0) : cap_limit;
          double scale = len > limit ? limit / (len > 0.0 ? len : 1.0) : 1.0;
          if (!P.enabled) scale = 1.0;
          r *= scale;
        }
        const double glen = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        const bool blocked = r < 0.5 && glen > 0.0;
        const bool near_c = a.room[v] <= near_sep * sep;
        const bool held = blocked && !near_c;
        const bool active = near_c && (g[0] * n[0] + g[1] * n[1] + g[2] * n[2]) > 0.0;
        a.flags[v] = (active ? 1 : 0) | (held ? 2 : 0);
        double* Pm = a.proj + 9 * v;
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j)
            Pm[3 * i + j] = held ? 0.0 : (i == j ? 1.0 : 0.0) - (active ? n[i] * n[j] : 0.0);
        // frame.project: the normal component removed on active vertices, everything on held ones
        double along = g[0] * n[0] + g[1] * n[1] + g[2] * n[2];
        for (int i = 0; i < 3; ++i) {
          double kept = held ? 0.0 : (active ? g[i] - along * n[i] : g[i]);
          a.gp[3 * v + i] = kept;
          a.d[3 * v + i] = 0.0;
          a.r[3 * v + i] = -kept;
          gg += g[i] * g[i];
          fg += kept * kept;
        }
        if (active || held) nb += 1.0;
        if (!blocks) continue;
        if (first) {
          double D[9];
          const double* Vd = a.vals + 9LL * a.diag[v];
          for (int q = 0; q < 9; ++q) D[q] = Vd[q] + a.dj[9 * v + q];
          jacobi_block(D, a.freem + 3 * v, jeps, a.jinv + 9 * v);
          if (a.single)
            for (int q = 0; q < 9; ++q) a.fjinv[9 * v + q] = (float)a.jinv[9 * v + q];
        }
        if (a.single) {
          for (int q = 0; q < 9; ++q) a.fproj[9 * v + q] = (float)Pm[q];
          for (int i = 0; i < 3; ++i) {
            a.fd[3 * v + i] = 0.0f;
            a.fr[3 * v + i] = -(float)a.gp[3 * v + i];
          }
          psc::masked_residual(fa, v);
        } else {
          pbc::masked_residual(pa, v);
        }
      }
      pbc::block_add(gg, a.S + 8);
      pbc::block_add(fg, a.S + 0);
      pbc::block_add(nb, a.S + 9);
    }
    grid.sync();
    MARK(6);
    const double gg_all = a.S[8], gg = a.S[0], blocked_count = a.S[9];
    const double free_rms = sqrt(gg / (double)n3), grad_rms = sqrt(gg_all / (double)n3);
    if (stage == 2) {
      // Stage A done. The first iterate: x0 pulled back from the step's start by DAT (the update's
      // truncation, with the displacement x0 - start), kept in xt while stage B runs at the guess.
      rms_start = grad_rms;
      for (long long v = sid; v < a.n; v += stride) {
        double* dp = a.disp + 3 * v;
        for (int i = 0; i < 3; ++i) dp[i] = a.x0[3 * v + i] - a.prev[3 * v + i];
        a.ratios[v] = collider_ratio(a, a.prev + 3 * v, dp, relax, sep);
      }
      grid.sync();
      if (np > 0) {
        for (long long e = sid; e < np; e += stride) dat_item(a, a.prev, a.disp, (int)e, relax, sep);
        grid.sync();
      }
      for (long long v = sid; v < a.n; v += stride) {
        const double* dp = a.disp + 3 * v;
        double r = fmin(fmax(a.ratios[v], 0.0), 1.0);
        if (!P.enabled) r = 1.0;
        if (a.has_pairs) {
          double len = r * sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
          const double limit = local ? 0.5 * relax * fmax(a.rad[v] - cap_margin, 0.0) : cap_limit;
          double scale = len > limit ? limit / (len > 0.0 ? len : 1.0) : 1.0;
          if (!P.enabled) scale = 1.0;
          r *= scale;
        }
        for (int i = 0; i < 3; ++i) {
          a.xt[3 * v + i] = a.prev[3 * v + i] + r * dp[i];
          a.x[3 * v + i] = a.guess[3 * v + i];
        }
      }
      grid.sync();
      stage = 1;
      continue;
    }
    if (stage == 1) {
      // Stage B done: the threshold, and x = the first iterate.
      free_guess = free_rms;
      threshold = fmax(fmax(stop_ratio * fmin(rms_start, free_guess), round_off_ratio * rms_start), stop_absolute);
      for (long long i = sid; i < n3; i += stride) a.x[i] = a.xt[i];
      grid.sync();
      stage = 0;
      continue;
    }
    last_free = free_rms;
    // A residual that is not finite cannot recover: leave now (every thread reads the same sum) and
    // let the host raise, instead of running the pass budget out on NaNs.
    if (!isfinite(free_rms)) {
      nonfinite = 1;
      break;
    }
    if (free_rms <= threshold) {
      converged = 1;
      MARK(13);
      break;
    }
    const double norm = sqrt(gg);
    if (first) g0 = norm;
    gn_norm = norm;

    const double tolerance = forcing * forcing * gg;
    int kc = 0;
    bool bad = false;
    if (a.single) {
    // ---- PCG: pcgs.cu's iteration (float vectors and operator; dots reduced in double) ----
    for (long long i = wsid; i < 9LL * a.nnz; i += stride) a.fvals[i] = (float)a.vals[i];
    for (long long i = wsid; i < 144LL * np; i += stride) a.fpair[i] = (float)a.pblk[i];
    unsigned long long unused_ns = 0;
    psc::precondition(fa, grid, sid, tid, stride, unused_ns);
    grid.sync();
    double rs = gg, rz = a.S[5];
    for (long long i = sid; i < n3; i += stride) a.fp[i] = a.fz[i];
    grid.sync();
    while (!bad && kc < a.max_cg && rs > tolerance) {
      if (tid == 0) { a.S[2] = 0.0; a.S[3] = 0.0; a.S[4] = 0.0; a.S[5] = 0.0; }
      for (long long i = sid; i < 2LL * a.m; i += stride) a.rc[i] = 0.0;
      for (long long v = sid; v < a.n; v += stride) {
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
        for (int j = a.rowptr[v]; j < a.rowptr[v + 1]; ++j) {
          const float* M = a.fvals + 9LL * j;
          const float* pb = a.fp + 3 * a.cols[j];
          h0 += M[0] * pb[0] + M[1] * pb[1] + M[2] * pb[2];
          h1 += M[3] * pb[0] + M[4] * pb[1] + M[5] * pb[2];
          h2 += M[6] * pb[0] + M[7] * pb[1] + M[8] * pb[2];
        }
        a.fhp[3 * v] = h0;
        a.fhp[3 * v + 1] = h1;
        a.fhp[3 * v + 2] = h2;
      }
      if (np) {
        grid.sync();
        psc::pair_matvec(fa, sid, stride);
      }
      grid.sync();
      float cv = 0.0f, pp = 0.0f;
      for (long long v = sid; v < a.n; v += stride) {
        float h[3];
        psc::mat3(a.fproj + 9 * v, a.fhp + 3 * v, h);
        for (int i = 0; i < 3; ++i) {
          a.fhp[3 * v + i] = h[i];
          cv += a.fp[3 * v + i] * h[i];
          pp += a.fp[3 * v + i] * a.fp[3 * v + i];
        }
      }
      psc::block_add((double)cv, a.S + 2);
      psc::block_add((double)pp, a.S + 3);
      grid.sync();
      double curvature = a.S[2], pnorm = a.S[3];
      bad = !(curvature > 1.0e-14 * pnorm);
      if (bad) {
        if (kc == 0)
          for (long long i = sid; i < n3; i += stride) a.fd[i] = a.fp[i];
        ++kc;
        break;
      }
      float alpha_cg = (float)(rz / curvature);
      for (long long v = sid; v < a.n; v += stride) {
        for (int i = 0; i < 3; ++i) {
          a.fd[3 * v + i] += alpha_cg * a.fp[3 * v + i];
          a.fr[3 * v + i] -= alpha_cg * a.fhp[3 * v + i];
        }
        psc::masked_residual(fa, v);
      }
      grid.sync();
      psc::precondition(fa, grid, sid, tid, stride, unused_ns);
      grid.sync();
      double rs_new = a.S[4], rz_new = a.S[5];
      float beta = (float)(rz_new / rz);
      for (long long i = sid; i < n3; i += stride) a.fp[i] = a.fz[i] + beta * a.fp[i];
      rs = rs_new;
      rz = rz_new;
      ++kc;
      grid.sync();
    }
    grid.sync();  // the curvature exit writes fd after its last barrier
    for (long long i = sid; i < n3; i += stride) a.d[i] = (double)a.fd[i];
    } else {
    // ---- PCG: pcgb.cu's iteration ----
    pbc::precondition(pa, grid, sid, tid, stride);
    grid.sync();
    double rs = gg, rz = a.S[5];
    for (long long i = sid; i < n3; i += stride) a.p[i] = a.z[i];
    grid.sync();
    while (!bad && kc < a.max_cg && rs > tolerance) {
      if (tid == 0) { a.S[2] = 0.0; a.S[3] = 0.0; a.S[4] = 0.0; a.S[5] = 0.0; }
      for (long long i = sid; i < 2LL * a.m; i += stride) a.rc[i] = 0.0;
      for (long long v = sid; v < a.n; v += stride) {
        double h0 = 0.0, h1 = 0.0, h2 = 0.0;
        for (int j = a.rowptr[v]; j < a.rowptr[v + 1]; ++j) {
          const double* M = a.vals + 9LL * j;
          const double* pb = a.p + 3 * a.cols[j];
          h0 += M[0] * pb[0] + M[1] * pb[1] + M[2] * pb[2];
          h1 += M[3] * pb[0] + M[4] * pb[1] + M[5] * pb[2];
          h2 += M[6] * pb[0] + M[7] * pb[1] + M[8] * pb[2];
        }
        a.hp[3 * v] = h0;
        a.hp[3 * v + 1] = h1;
        a.hp[3 * v + 2] = h2;
      }
      if (np) {
        grid.sync();
        pbc::pair_matvec(pa, sid, stride);
      }
      grid.sync();
      double cv = 0.0, pp = 0.0;
      for (long long v = sid; v < a.n; v += stride) {
        double h[3];
        pbc::mat3(a.proj + 9 * v, a.hp + 3 * v, h);
        for (int i = 0; i < 3; ++i) {
          a.hp[3 * v + i] = h[i];
          cv += a.p[3 * v + i] * h[i];
          pp += a.p[3 * v + i] * a.p[3 * v + i];
        }
      }
      pbc::block_add(cv, a.S + 2);
      pbc::block_add(pp, a.S + 3);
      grid.sync();
      double curvature = a.S[2], pnorm = a.S[3];
      bad = !(curvature > 1.0e-14 * pnorm);
      if (bad) {
        if (kc == 0)
          for (long long i = sid; i < n3; i += stride) a.d[i] = a.p[i];
        ++kc;
        break;
      }
      double alpha_cg = rz / curvature;
      for (long long v = sid; v < a.n; v += stride) {
        for (int i = 0; i < 3; ++i) {
          a.d[3 * v + i] += alpha_cg * a.p[3 * v + i];
          a.r[3 * v + i] -= alpha_cg * a.hp[3 * v + i];
        }
        pbc::masked_residual(pa, v);
      }
      grid.sync();
      pbc::precondition(pa, grid, sid, tid, stride);
      grid.sync();
      double rs_new = a.S[4], rz_new = a.S[5];
      double beta = rz_new / rz;
      for (long long i = sid; i < n3; i += stride) a.p[i] = a.z[i] + beta * a.p[i];
      rs = rs_new;
      rz = rz_new;
      ++kc;
      grid.sync();
    }
    }
    grid.sync();  // the curvature exit writes d after its last barrier
    MARK(7);

    // ---- line search (NewtonCG.propose) ----
    {
      double sl = 0.0;
      for (long long i = sid; i < n3; i += stride) sl += a.gp[i] * a.d[i];
      pbc::block_add(sl, a.S + 10);
    }
    grid.sync();
    double slope = a.S[10];
    const bool descent = slope < 0.0;
    if (!descent) {
      for (long long i = sid; i < n3; i += stride) a.d[i] = -a.gp[i];
      slope = -gg;
    }
    energy_phase(a, P, a.x, np, a.S + 11, sid, stride);
    grid.sync();
    MARK(8);
    const double f0 = a.S[11];
    const double rounding = round_scale * fabs(f0);
    double alpha = 1.0;
    int backtracks = 0;
    double change = 0.0;      // |energy change| of the last trial evaluated
    bool exhausted = false;   // the line search ran out of backtracks
    while (true) {
      double* slot = a.S + 12 + (backtracks & 1);
      if (tid == 0) *slot = 0.0;
      for (long long v = sid; v < a.n; v += stride) trial_vertex(a, v, alpha, relax, sep);
      grid.sync();
      if (backtracks >= a.max_bt) { exhausted = true; break; }  // the last length is taken without an evaluation, as the JAX loop does
      energy_phase(a, P, a.xt, np, slot, sid, stride);
      grid.sync();
      const double value = *slot;
      change = fabs(value - f0);
      const bool ok = (value <= f0 + armijo * alpha * slope) || (fabs(value - f0) <= rounding);
      if (ok) break;
      alpha *= 0.5;
      ++backtracks;
    }
    MARK(9);

    // ---- update and DAT truncation from the anchor ----
    for (long long v = sid; v < a.n; v += stride) {
      double* dp = a.disp + 3 * v;
      for (int i = 0; i < 3; ++i) {
        const double xi = a.x[3 * v + i];
        const double upd = a.freem[3 * v + i] != 0.0 ? a.xt[3 * v + i] - xi : a.presc[3 * v + i] - xi;
        dp[i] = xi + upd - anchor[3 * v + i];
      }
      a.ratios[v] = collider_ratio(a, anchor + 3 * v, dp, relax, sep);
    }
    grid.sync();
    MARK(10);
    if (np > 0) {
      for (long long e = sid; e < np; e += stride) dat_item(a, anchor, a.disp, (int)e, relax, sep);
      grid.sync();
      MARK(11);
    }
    double shrink = 1.0;
    if (cap_uniform) {
      double furthest = 0.0;
      for (long long v = sid; v < a.n; v += stride) {
        const double* dp = a.disp + 3 * v;
        const double r = fmin(fmax(a.ratios[v], 0.0), 1.0);
        furthest = fmax(furthest, r * sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]));
      }
      if (furthest > 0.0) atomicMax(reinterpret_cast<unsigned long long*>(a.S + 6), bits(furthest));
      grid.sync();
      const double reached = a.S[6];
      shrink = reached > cap_limit ? cap_limit / reached : 1.0;
    }
    {
      // ``cut`` splits into two disjoint counts by the bound that decided the vertex's move: DAT at a
      // collider or a pair (the travel cap then left the move as DAT had it), or the travel cap, which
      // is the detection radius and no contact (whether or not DAT had shortened the move before).
      double cut = 0.0, least = 1.0, cut_contact = 0.0, cut_radius = 0.0;
      for (long long v = sid; v < a.n; v += stride) {
        const double* dp = a.disp + 3 * v;
        double r = fmin(fmax(a.ratios[v], 0.0), 1.0);
        if (!P.enabled) r = 1.0;
        bool by_contact = r < 1.0;
        if (cap_uniform) {
          if (shrink < 1.0) by_contact = false;
          r *= shrink;
        } else if (a.has_pairs) {
          double len = r * sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
          const double limit = local ? 0.5 * relax * fmax(a.rad[v] - cap_margin, 0.0) : cap_limit;
          double scale = len > limit ? limit / (len > 0.0 ? len : 1.0) : 1.0;
          if (!P.enabled) scale = 1.0;
          if (scale < 1.0) by_contact = false;
          r *= scale;
        }
        const double ax = anchor[3 * v], ay = anchor[3 * v + 1], az = anchor[3 * v + 2];
        a.x[3 * v] = ax + r * dp[0];
        a.x[3 * v + 1] = ay + r * dp[1];
        a.x[3 * v + 2] = az + r * dp[2];
        if (advance_max > 0) {
          // xt: where the move started; disp: what is left of the update (nothing after a contact)
          const double left = by_contact ? 0.0 : 1.0 - r;
          a.xt[3 * v] = ax; a.xt[3 * v + 1] = ay; a.xt[3 * v + 2] = az;
          a.disp[3 * v] = left * dp[0]; a.disp[3 * v + 1] = left * dp[1]; a.disp[3 * v + 2] = left * dp[2];
        }
        if (r < 1.0) {
          cut += 1.0;
          if (by_contact) cut_contact += 1.0; else cut_radius += 1.0;
        }
        least = fmin(least, r);
      }
      pbc::block_add(cut, a.S + 14);
      pbc::block_add(cut_contact, a.S + 15);
      pbc::block_add(cut_radius, a.S + 1);
      if (least < 1.0) atomicMin(a.u64 + 3, bits(least > 0.0 ? least : 0.0));
      if (tid == 0 && advance_max > 0) a.S[13] = 0.0;  // the energy after this move, if advancing follows
    }
    grid.sync();
    MARK(12);
    ++moves;
    // ---- advancing along the rest of the update ----
    // The count of vertices the cap alone held back alternates between S[1] and S[6], so that thread 0
    // can clear the slot of the next move while nobody reads it; S[15] collects the contact stops.
    int subs = 0, undone = 0;
    bool overflow = false;
    double reached_energy = 0.0;
    if (advance_max > 0 && a.S[1] > 0.0 && !(move_budget > 0 && moves >= move_budget)) {
      energy_phase(a, P, a.x, np, a.S + 13, sid, stride);  // the energy the first move ended at
      grid.sync();
      reached_energy = a.S[13];
    }
    while (subs < advance_max && !(move_budget > 0 && moves >= move_budget)) {
      const double pending = a.S[(subs & 1) ? 6 : 1];
      if (pending <= 0.0) break;
      double* slot = a.S + ((subs & 1) ? 1 : 6);
      ++subs;
      ++moves;
      for (long long i = sid; i < 2LL * a.table; i += stride) a.head[i] = -1;
      {
        double tr = 0.0, er = 0.0;
        for (long long t = sid; t < a.ntri; t += stride) {
          dtc::V3 q0 = dtc::ld(a.x, a.tris[3 * t]), q1 = dtc::ld(a.x, a.tris[3 * t + 1]), q2 = dtc::ld(a.x, a.tris[3 * t + 2]);
          dtc::V3 m = {(q0.x + q1.x + q2.x) / 3.0, (q0.y + q1.y + q2.y) / 3.0, (q0.z + q1.z + q2.z) / 3.0};
          dtc::V3 d0 = dtc::sub(q0, m), d1 = dtc::sub(q1, m), d2 = dtc::sub(q2, m);
          tr = fmax(tr, sqrt(fmax(dtc::dot(d0, d0), fmax(dtc::dot(d1, d1), dtc::dot(d2, d2)))));
        }
        for (long long e = sid; e < a.ne; e += stride) {
          dtc::V3 d = dtc::sub(dtc::ld(a.x, a.edges[2 * e]), dtc::ld(a.x, a.edges[2 * e + 1]));
          er = fmax(er, sqrt(dtc::dot(d, d)));
        }
        if (tr > 0.0) atomicMax(a.u64 + 1, bits(tr));
        if (er > 0.0) atomicMax(a.u64 + 2, bits(er));
      }
      grid.sync();
      const double hs_tri = band + unbits(a.u64[1]), hs_edge = band + unbits(a.u64[2]);
      for (long long t = sid; t < a.ntri; t += stride)
        insert_item(a.x, a.tris, 3, (int)t, hs_tri, a.table - 1, a.head, a.next, a.cells, a.sph);
      for (long long e = sid; e < a.ne; e += stride)
        insert_item(a.x, a.edges, 2, (int)e, hs_edge, a.table - 1, a.head + a.table, a.next + a.ntri,
                    a.cells + 3 * (size_t)a.ntri, a.sph + 4 * (size_t)a.ntri);
      grid.sync();
      for (long long gid = wsid; gid < 27LL * a.ns; gid += stride) vt_item(a, a.x, gid, band, hs_tri, nullptr);
      for (long long gid = wsid; gid < 27LL * a.ne; gid += stride) ee_item(a, a.x, gid, band, nullptr);
      grid.sync();
      {
        const int found = a.cnt[0];
        np = found < a.cap ? found : a.cap;
        if (found > found_max) found_max = found;
        const double sq = unbits(a.u64[0]);
        if (sq < min_sq) min_sq = sq;
        ++detections;
        if (found > a.cap) { overflow = true; break; }
      }
      for (long long v = sid; v < a.n; v += stride)
        a.ratios[v] = collider_ratio(a, a.x + 3 * v, a.disp + 3 * v, relax, sep);
      grid.sync();
      if (np > 0) {
        for (long long e = sid; e < np; e += stride) dat_item(a, a.x, a.disp, (int)e, relax, sep);
        grid.sync();
      }
      if (tid == 0) {
        a.cnt[0] = 0; a.u64[0] = bits(inf_d()); a.u64[1] = 0ull; a.u64[2] = 0ull;
        a.S[(subs & 1) ? 1 : 6] = 0.0;  // the slot the move after this one counts into
        a.S[12] = 0.0;                  // the energy this move ends at
      }
      {
        double stopped = 0.0, capped = 0.0;
        for (long long v = sid; v < a.n; v += stride) {
          double* dp = a.disp + 3 * v;
          double r = fmin(fmax(a.ratios[v], 0.0), 1.0);
          if (!P.enabled) r = 1.0;
          bool by_contact = r < 1.0;
          const double len = r * sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
          if (P.enabled && len > cap_limit) { r *= cap_limit / len; by_contact = false; }
          const double left = by_contact ? 0.0 : 1.0 - r;
          for (int i = 0; i < 3; ++i) {
            const double xi = a.x[3 * v + i];
            a.xt[3 * v + i] = xi;
            a.x[3 * v + i] = xi + r * dp[i];
            dp[i] *= left;
          }
          if (r < 1.0) {
            if (by_contact) stopped += 1.0; else capped += 1.0;
          }
        }
        pbc::block_add(stopped, a.S + 15);
        pbc::block_add(capped, slot);
      }
      grid.sync();
      energy_phase(a, P, a.x, np, a.S + 12, sid, stride);
      grid.sync();
      const double energy = a.S[12];
      if (!(energy <= reached_energy + round_scale * fabs(reached_energy))) {
        // Undo the move (xt holds where it started) and leave the rest to the next Newton pass.
        for (long long i = sid; i < n3; i += stride) a.x[i] = a.xt[i];
        grid.sync();
        --moves;
        undone = 1;
        break;
      }
      reached_energy = energy;
    }
    if (overflow) break;
    // What the pass ended with: contact stops in all its moves, and vertices the cap still held back.
    const double cut_radius_end = advance_max > 0 ? a.S[((subs - undone) & 1) ? 6 : 1] : a.S[1];
    const double cut_end = advance_max > 0 ? a.S[15] + cut_radius_end : a.S[14];
    if (tid == 0) {
      double* row = a.rows + ROW_WIDTH * (size_t)k;
      const double least = unbits(a.u64[3]);
      row[0] = free_rms; row[1] = grad_rms; row[2] = (double)kc; row[3] = alpha; row[4] = (double)backtracks;
      row[5] = cut_end / (double)a.n; row[6] = least < 1.0 ? least : 1.0; row[7] = blocked_count / (double)a.n;
      row[8] = (double)np; row[9] = (bad ? 1.0 : 0.0) + (descent ? 0.0 : 2.0);
      row[10] = a.S[15] / (double)a.n; row[11] = cut_radius_end / (double)a.n; row[12] = (double)(subs - undone);
      if (a.stall > 0) {
        // A pass counts when it does not improve the best residual by a tenth, DAT did not cut the step
        // (creeping up to a contact is slow progress, not a stall), and the step the line search took
        // changed the energy by no more than its rounding (or the search ran out of backtracks): the
        // energy cannot tell that step from no step. A pass whose step lowered the energy measurably
        // is ordinary slow progress (residuals rise and fall while contacts sort themselves out) and
        // resets the count.
        if (free_rms < stall_gain * best) { best = free_rms; flat = 0; }
        else if (cut_end <= 0.0 && (exhausted || change <= stall_scale * fabs(f0))) ++flat;
        else flat = 0;
        a.info[5] = flat >= a.stall ? 1 : 0;
      }
    }
    ++k;
    if (move_budget > 0 && moves >= move_budget) break;
    if (a.stall > 0) {
      grid.sync();
      if (a.info[5]) { stalled = 1; break; }
    }
  }
  if (tid == 0) {
    a.info[0] = k; a.info[1] = found_max; a.info[2] = detections; a.info[3] = converged ? 1 : (stalled ? 2 : 0);
    a.info[4] = moves; a.info[5] = stalled; a.info[6] = np; a.info[7] = nonfinite;
    a.stats[0] = min_sq; a.stats[1] = g0; a.stats[2] = gn_norm; a.stats[3] = last_free;
    a.stats[4] = rms_start; a.stats[5] = free_guess; a.stats[6] = threshold;
    a.stats[7] = local ? a.S[7] : qr;  // the largest query radius any vertex had in the step
  }
}

static ffi::Error StepImpl(cudaStream_t stream, int32_t budget, int32_t max_cg, int32_t max_bt, int32_t capacity,
                           int32_t has_pairs, int64_t table, int32_t single,
                           int32_t stall, int32_t own, int32_t law_kind, int32_t law_n0, int32_t law_n1,
                           ffi::Buffer<ffi::F64> x0, ffi::Buffer<ffi::F64> guess, ffi::Buffer<ffi::F64> target,
                           ffi::Buffer<ffi::F64> prev, ffi::Buffer<ffi::F64> presc, ffi::Buffer<ffi::F64> rest,
                           ffi::Buffer<ffi::F64> mass, ffi::Buffer<ffi::F64> freem, ffi::Buffer<ffi::S32> tets,
                           ffi::Buffer<ffi::F64> mu, ffi::Buffer<ffi::F64> lam, ffi::Buffer<ffi::F64> law, ffi::Buffer<ffi::F64> col,
                           ffi::Buffer<ffi::F64> prm, ffi::Buffer<ffi::S32> sverts, ffi::Buffer<ffi::S32> tris,
                           ffi::Buffer<ffi::S32> edges, ffi::Buffer<ffi::S32> rowptr, ffi::Buffer<ffi::S32> cols,
                           ffi::Buffer<ffi::S32> slots, ffi::Buffer<ffi::S32> diag, ffi::Buffer<ffi::S32> nodes,
                           ffi::Buffer<ffi::F64> values, ffi::Buffer<ffi::F64> linv, ffi::Buffer<ffi::S32> empty,
                           ffi::Buffer<ffi::S32> rnode, ffi::Buffer<ffi::S32> rvert, ffi::Buffer<ffi::F64> rw,
                           ffi::ResultBuffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> rows,
                           ffi::ResultBuffer<ffi::S32> info, ffi::ResultBuffer<ffi::F64> stats,
                           ffi::ResultBuffer<ffi::F64> wd, ffi::ResultBuffer<ffi::S32> wi,
                           ffi::ResultBuffer<ffi::S64> wl) {
  SA a;
  a.n = (int)(x0.element_count() / 3);
  a.nt = (int)(tets.element_count() / 4);
  a.nc = (int)(col.element_count() / 11);
  a.ns = (int)sverts.element_count();
  a.ntri = (int)(tris.element_count() / 3);
  a.ne = (int)(edges.element_count() / 2);
  a.cap = capacity;
  a.table = (int)table;
  a.k = a.n ? (int)(nodes.element_count() / a.n) : 0;
  a.m = (int)empty.element_count();
  a.budget = budget; a.max_cg = max_cg; a.max_bt = max_bt; a.has_pairs = has_pairs; a.stall = stall; a.own = own ? 1 : 0;
  a.nnz = (long long)cols.element_count();
  a.entries = (long long)rnode.element_count();
  const long long record = elc::law_record_size(law_kind, law_n0, law_n1);
  if (record < 0) return ffi::Error::InvalidArgument("step: unknown law or term counts");
  if (law_kind != 0 && (long long)law.element_count() != record)
    return ffi::Error::InvalidArgument("step: the law record's length does not match the law");
  a.dims.kind = law_kind; a.dims.n0 = law_n0; a.dims.n1 = law_n1;
  if (budget < 0 || max_cg < 0 || max_bt < 0 || capacity < 0 || stall < 0)
    return ffi::Error::InvalidArgument("step: counts must not be negative");
  {
    const size_t n3 = 3 * (size_t)a.n;
    if (x0.element_count() % 3 || tets.element_count() % 4 || col.element_count() % 11 || tris.element_count() % 3 ||
        edges.element_count() % 2)
      return ffi::Error::InvalidArgument("step: an array's length does not match its row width");
    if (target.element_count() != n3 || prev.element_count() != n3 || presc.element_count() != n3 ||
        rest.element_count() != n3 || freem.element_count() != n3 || x->element_count() != n3 ||
        mass.element_count() != (size_t)a.n)
      return ffi::Error::InvalidArgument("step: vertex arrays do not match x0");
    if (mu.element_count() != (size_t)a.nt || lam.element_count() != (size_t)a.nt)
      return ffi::Error::InvalidArgument("step: mu and lam must hold one value per tet");
    if (a.n > 0 && (a.k < 1 || nodes.element_count() != (size_t)a.k * (size_t)a.n))
      return ffi::Error::InvalidArgument("step: coarse node lists do not match the mesh");
    if (values.element_count() != nodes.element_count() || linv.element_count() != (size_t)a.m * (size_t)a.m ||
        rvert.element_count() != rnode.element_count() || rw.element_count() != rnode.element_count())
      return ffi::Error::InvalidArgument("step: coarse arrays do not match");
    if (info->element_count() != 8) return ffi::Error::InvalidArgument("step: info must hold 8 values");
  }
  a.law_kind = law_kind; a.tstride = law_kind ? LAW_STATE : SNH_STATE; a.law = law.typed_data();
  if (prm.element_count() != 30) return ffi::Error::InvalidArgument("step: 30 parameters expected");
  if (guess.element_count() != x0.element_count()) return ffi::Error::InvalidArgument("step: guess must have x0's shape");
  if (has_pairs && (table <= 0 || (table & (table - 1)))) return ffi::Error::InvalidArgument("step: table must be a power of two");
  if ((long long)rowptr.element_count() != a.n + 1 || (long long)slots.element_count() != 16LL * a.nt ||
      (long long)diag.element_count() != a.n)
    return ffi::Error::InvalidArgument("step: pattern arrays do not match the mesh");
  if ((long long)rows->element_count() != (long long)ROW_WIDTH * budget)
    return ffi::Error::InvalidArgument("step: rows buffer does not match the budget");
  a.x0 = x0.typed_data(); a.guess = guess.typed_data(); a.target = target.typed_data(); a.prev = prev.typed_data(); a.presc = presc.typed_data();
  a.rest = rest.typed_data(); a.mass = mass.typed_data(); a.freem = freem.typed_data(); a.mu = mu.typed_data();
  a.lam = lam.typed_data(); a.col = col.typed_data(); a.prm = prm.typed_data(); a.values = values.typed_data();
  a.linv = linv.typed_data(); a.rw = rw.typed_data();
  a.tets = tets.typed_data(); a.sverts = sverts.typed_data(); a.tris = tris.typed_data(); a.edges = edges.typed_data();
  a.rowptr = rowptr.typed_data(); a.cols = cols.typed_data(); a.slots = slots.typed_data(); a.diag = diag.typed_data();
  a.nodes = nodes.typed_data(); a.empty = empty.typed_data(); a.rnode = rnode.typed_data(); a.rvert = rvert.typed_data();
  a.x = x->typed_data(); a.rows = rows->typed_data(); a.stats = stats->typed_data(); a.info = info->typed_data();
  if (stats->element_count() != 8) return ffi::Error::InvalidArgument("step: stats must hold 8 values");

  // double work (kernel.py sizes it the same way)
  const size_t n = (size_t)a.n, n3 = 3 * n, prims = (size_t)a.ntri + (size_t)a.ne, m2 = 2 * (size_t)(a.m > 0 ? a.m : 1);
  double* w = wd->typed_data();
  a.g = w; w += n3; a.gp = w; w += n3; a.d = w; w += n3; a.r = w; w += n3; a.z = w; w += n3; a.p = w; w += n3;
  a.hp = w; w += n3; a.y = w; w += n3; a.xt = w; w += n3; a.disp = w; w += n3; a.nrm = w; w += n3;
  a.ratios = w; w += n; a.room = w; w += n; a.dist = w; w += n; a.rad = w; w += n;
  a.proj = w; w += 9 * n; a.jinv = w; w += 9 * n; a.vb = w; w += 9 * n; a.dj = w; w += 9 * n;
  a.ts = w; w += (size_t)a.tstride * (size_t)a.nt;
  a.pblk = w; w += 144 * (size_t)a.cap;
  a.vals = w; w += 9 * (size_t)a.nnz;
  a.rc = w; w += m2;
  a.S = w; w += 32;
  a.sph = w; w += 4 * prims;
  // Optional tail: float work for the single-precision PCG, present when the caller sized it in.
  {
    const size_t floats = 18 * n + 9 * (size_t)a.nnz + 18 * n + n3 + (size_t)a.k * n + (size_t)a.entries +
                          144 * (size_t)a.cap + (size_t)(a.m > 0 ? a.m : 1);
    const size_t used = (size_t)(w - wd->typed_data());
    a.single = single ? 1 : 0;
    if (a.single) {
      if (wd->element_count() != used + (floats + 1) / 2)
        return ffi::Error::InvalidArgument("step: double work must carry the float tail for single-precision PCG");
      float* f = reinterpret_cast<float*>(w);
      a.fd = f; f += n3; a.fr = f; f += n3; a.fz = f; f += n3; a.fp = f; f += n3; a.fhp = f; f += n3; a.fy = f; f += n3;
      a.fvals = f; f += 9 * (size_t)a.nnz; a.fproj = f; f += 9 * n; a.fjinv = f; f += 9 * n; a.ffree = f; f += n3;
      a.fval = f; f += (size_t)a.k * n; a.frw = f; f += (size_t)a.entries; a.fpair = f; f += 144 * (size_t)a.cap;
      a.fcoef = f;
      w += (floats + 1) / 2;
    }
  }
  if ((size_t)(w - wd->typed_data()) != wd->element_count()) return ffi::Error::InvalidArgument("step: double work size");
  int* iw = wi->typed_data();
  a.flags = iw; iw += n; a.pairs = iw; iw += 4 * (size_t)a.cap; a.types = iw; iw += (size_t)a.cap;
  a.head = iw; iw += 2 * (size_t)a.table; a.next = iw; iw += prims; a.cnt = iw; iw += 4;
  if ((size_t)(iw - wi->typed_data()) != wi->element_count()) return ffi::Error::InvalidArgument("step: int work size");
  long long* lw = reinterpret_cast<long long*>(wl->typed_data());
  a.u64 = reinterpret_cast<unsigned long long*>(lw);
  a.cells = lw + 4;
  if (4 + 3 * prims != wl->element_count()) return ffi::Error::InvalidArgument("step: int64 work size");

  int device = 0, sms = 0, per_sm = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  int threads = 256;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, (void*)step_kernel, threads, 0);
  int blocks = sms * (per_sm > 0 ? per_sm : 1);
  long long items = 16LL * a.n;
  if (12LL * a.nt > items) items = 12LL * a.nt;
  if (27LL * a.ns > items) items = 27LL * a.ns;
  if (27LL * a.ne > items) items = 27LL * a.ne;
  if (32LL * a.m > items) items = 32LL * a.m;
  long long needed = (items + threads - 1) / threads;
  if (needed < blocks) blocks = (int)(needed > 0 ? needed : 1);
  a.interleave = (long long)a.n < (long long)blocks * threads ? 1 : 0;
  {
    long long per_chunk = a.entries / (256LL * threads);
    a.chunk = per_chunk < 1 ? 1 : per_chunk > 4 ? 4 : (int)per_chunk;
  }
  void* params[] = {&a};
  cudaError_t err = cudaLaunchCooperativeKernel((void*)step_kernel, blocks, threads, params, 0, stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(Step, StepImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<int32_t>("budget")
                                  .Attr<int32_t>("max_cg")
                                  .Attr<int32_t>("max_bt")
                                  .Attr<int32_t>("capacity")
                                  .Attr<int32_t>("has_pairs")
                                  .Attr<int64_t>("table")
                                  .Attr<int32_t>("single")      // 1: single-precision PCG (float tail in the double work)
                                  .Attr<int32_t>("stall")       // exit after this many passes without progress; 0: never
                                  .Attr<int32_t>("own")         // 1: the kernel measures its threshold and truncates x0
                                  .Attr<int32_t>("law_kind")    // 0: stable Neo-Hookean; else a LAW_* (elastic.cu)
                                  .Attr<int32_t>("law_n0")      // the law's term counts (elastic.cu, LawDims)
                                  .Attr<int32_t>("law_n1")
                                  .Arg<ffi::Buffer<ffi::F64>>()   // x0 (V, 3): the first iterate (own: before truncation)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // guess (V, 3): where stage B measures (own only)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // inertial target (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // step-start positions (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // prescribed positions (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // rest positions (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // mass (V,)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // free mask (V, 3)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // tets (T, 4)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // mu (T,)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // lam (T,)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // law record (elastic.cu)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // colliders (C, 11)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // parameters (24,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // surface vertices (S,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // surface triangles (F, 3)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // surface edges (E, 2)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // BSR row pointers (V + 1,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // BSR columns (nnz,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // slot of each tet block (T, 16)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // slot of each diagonal block (V,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // coarse nodes (V, K)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // coarse weights (V, K)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // coarse inverse (m, m)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // empty (m,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // restriction node (R,), sorted
                                  .Arg<ffi::Buffer<ffi::S32>>()   // restriction vertex (R,)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // restriction weight (R,)
                                  .Ret<ffi::Buffer<ffi::F64>>()   // x (V, 3)
                                  .Ret<ffi::Buffer<ffi::F64>>()   // rows (budget, 10)
                                  .Ret<ffi::Buffer<ffi::S32>>()   // info: passes, worst found, detections, 1 converged / 2 stalled, -, stalled, pairs of the last detection, residual not finite
                                  .Ret<ffi::Buffer<ffi::F64>>()   // stats: min squared distance, g0, last norm, last free residual, start RMS, guess residual, threshold
                                  .Ret<ffi::Buffer<ffi::F64>>()   // double work
                                  .Ret<ffi::Buffer<ffi::S32>>()   // int work
                                  .Ret<ffi::Buffer<ffi::S64>>()); // int64 work
