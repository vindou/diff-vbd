// Mesh-mesh contact pairs: energy, gradient and the masked 12x12 Hessian block of each pair's
// barrier + lagged friction, in one kernel.
//
// A literal port of the JAX value functions in src/diff_vbd/solver/contact (distances.py,
// barrier.py, potential.py, friction.py). The barrier is differentiated by a hyper-dual jet (one
// Hessian column per thread); the lagged friction is analytic in its two slip coordinates. jnp.where becomes
// a branch on values and lax.stop_gradient a plain double, which is exactly how JAX
// differentiates them, so the blocks equal jax.hessian of the same energy up to round-off.
//
// Frozen quantities (classification, mollifier threshold, the friction normal force, contact
// normal, weights and tangent basis) are evaluated at the step-start positions in plain doubles
// or a first-order use of the same jet. Inactive or padded pairs write zeros.
#include <cuda_runtime.h>
#include <cstdint>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// Built with -DNEWTON_MK_CMDBUF (build: --define NEWTON_MK_CMDBUF), the handlers declare themselves command-buffer
// compatible so XLA can capture them in CUDA graphs; default builds keep XLA's default handling.
#ifdef NEWTON_MK_CMDBUF
#define NEWTON_MK_TRAITS {ffi::Traits::kCmdBufferCompatible}
#else
#define NEWTON_MK_TRAITS {}
#endif

#define NV 12

// Hyper-dual over the pair's 12 coordinates with one extra direction: value v, its derivative d
// along the thread's direction e_k, gradient g[12], and gd[12] = d(g)/d(e_k), i.e. column k of the
// Hessian. Twelve threads per pair (k = 0..11) give the whole block; 26 doubles per value instead
// of 91 for a full second-order jet, which spilled about 160 KB per thread.
struct J {
  double v, d, g[NV], gd[NV];
};

__device__ __forceinline__ J jconst(double c) {
  J r;
  r.v = c; r.d = 0.0;
  for (int i = 0; i < NV; ++i) { r.g[i] = 0.0; r.gd[i] = 0.0; }
  return r;
}
// coordinate k; dir is the thread's Hessian column (or -1 for none)
__device__ __forceinline__ J jvar(double c, int k, int dir) {
  J r = jconst(c);
  r.g[k] = 1.0;
  if (k == dir) r.d = 1.0;
  return r;
}
__device__ __forceinline__ J operator+(const J& a, const J& b) {
  J r;
  r.v = a.v + b.v; r.d = a.d + b.d;
  for (int i = 0; i < NV; ++i) { r.g[i] = a.g[i] + b.g[i]; r.gd[i] = a.gd[i] + b.gd[i]; }
  return r;
}
__device__ __forceinline__ J operator-(const J& a, const J& b) {
  J r;
  r.v = a.v - b.v; r.d = a.d - b.d;
  for (int i = 0; i < NV; ++i) { r.g[i] = a.g[i] - b.g[i]; r.gd[i] = a.gd[i] - b.gd[i]; }
  return r;
}
__device__ __forceinline__ J operator-(const J& a) { return jconst(0.0) - a; }
__device__ __forceinline__ J operator*(const J& a, double s) {
  J r;
  r.v = a.v * s; r.d = a.d * s;
  for (int i = 0; i < NV; ++i) { r.g[i] = a.g[i] * s; r.gd[i] = a.gd[i] * s; }
  return r;
}
__device__ __forceinline__ J operator*(double s, const J& a) { return a * s; }
__device__ __forceinline__ J operator+(const J& a, double s) { J r = a; r.v += s; return r; }
__device__ __forceinline__ J operator+(double s, const J& a) { return a + s; }
__device__ __forceinline__ J operator-(const J& a, double s) { J r = a; r.v -= s; return r; }
__device__ __forceinline__ J operator-(double s, const J& a) { return (-a) + s; }
__device__ __forceinline__ J operator*(const J& a, const J& b) {
  J r;
  r.v = a.v * b.v;
  r.d = a.d * b.v + a.v * b.d;
  for (int i = 0; i < NV; ++i) {
    r.g[i] = a.g[i] * b.v + a.v * b.g[i];
    r.gd[i] = a.gd[i] * b.v + a.g[i] * b.d + a.d * b.g[i] + a.v * b.gd[i];
  }
  return r;
}
// f(a) with f' = d1, f'' = d2 at a.v
__device__ __forceinline__ J chain(const J& a, double f, double d1, double d2) {
  J r;
  r.v = f;
  r.d = d1 * a.d;
  for (int i = 0; i < NV; ++i) {
    r.g[i] = d1 * a.g[i];
    r.gd[i] = d1 * a.gd[i] + d2 * a.d * a.g[i];
  }
  return r;
}
__device__ __forceinline__ J jinv(const J& a) { double x = a.v; return chain(a, 1.0 / x, -1.0 / (x * x), 2.0 / (x * x * x)); }
__device__ __forceinline__ J operator/(const J& a, const J& b) { return a * jinv(b); }
__device__ __forceinline__ J operator/(const J& a, double s) { return a * (1.0 / s); }
__device__ __forceinline__ J jsqrt(const J& a) {
  double s = sqrt(a.v);
  return chain(a, s, 0.5 / s, -0.25 / (s * a.v));
}
__device__ __forceinline__ J jlog(const J& a) { double x = a.v; return chain(a, log(x), 1.0 / x, -1.0 / (x * x)); }

// First-order jet (value and gradient) for the frozen step-start gap: 13 doubles instead of 26.
struct G {
  double v, g[NV];
};
__device__ __forceinline__ G gconst(double c) { G r; r.v = c; for (int i = 0; i < NV; ++i) r.g[i] = 0.0; return r; }
__device__ __forceinline__ G operator+(const G& a, const G& b) { G r; r.v = a.v + b.v; for (int i = 0; i < NV; ++i) r.g[i] = a.g[i] + b.g[i]; return r; }
__device__ __forceinline__ G operator-(const G& a, const G& b) { G r; r.v = a.v - b.v; for (int i = 0; i < NV; ++i) r.g[i] = a.g[i] - b.g[i]; return r; }
__device__ __forceinline__ G operator*(const G& a, const G& b) {
  G r; r.v = a.v * b.v; for (int i = 0; i < NV; ++i) r.g[i] = a.g[i] * b.v + a.v * b.g[i]; return r;
}
__device__ __forceinline__ G operator*(const G& a, double s) { G r; r.v = a.v * s; for (int i = 0; i < NV; ++i) r.g[i] = a.g[i] * s; return r; }
__device__ __forceinline__ G operator*(double s, const G& a) { return a * s; }
__device__ __forceinline__ G operator+(const G& a, double s) { G r = a; r.v += s; return r; }
__device__ __forceinline__ G operator-(double s, const G& a) { G r = a * -1.0; r.v += s; return r; }
__device__ __forceinline__ G operator/(const G& a, const G& b) {
  double ib = 1.0 / b.v; G r; r.v = a.v * ib;
  for (int i = 0; i < NV; ++i) r.g[i] = a.g[i] * ib - a.v * b.g[i] * (ib * ib);
  return r;
}
__device__ __forceinline__ G operator/(const G& a, double s) { return a * (1.0 / s); }
__device__ __forceinline__ G msqrt(const G& a) { double s = sqrt(a.v); G r = a * (0.5 / s); r.v = s; return r; }
__device__ __forceinline__ double val(const G& x) { return x.v; }
__device__ __forceinline__ double val(double x) { return x; }
__device__ __forceinline__ double val(const J& x) { return x.v; }
__device__ __forceinline__ double msqrt(double x) { return sqrt(x); }
__device__ __forceinline__ J msqrt(const J& x) { return jsqrt(x); }
__device__ __forceinline__ double mlog(double x) { return log(x); }
__device__ __forceinline__ J mlog(const J& x) { return jlog(x); }
template <class T> __device__ __forceinline__ T cst(double c);
template <> __device__ __forceinline__ double cst<double>(double c) { return c; }
template <> __device__ __forceinline__ J cst<J>(double c) { return jconst(c); }
template <> __device__ __forceinline__ G cst<G>(double c) { return gconst(c); }

template <class T> struct V { T x, y, z; };
template <class T> __device__ __forceinline__ V<T> vsub(const V<T>& a, const V<T>& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
template <class T> __device__ __forceinline__ T vdot(const V<T>& a, const V<T>& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <class T> __device__ __forceinline__ V<T> vcross(const V<T>& a, const V<T>& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// ---- distances.py ---------------------------------------------------------------------------
template <class T> __device__ T safe_den(const T& d) { return val(d) > 0.0 ? d : cst<T>(1.0); }
template <class T> __device__ T pp_sq(const V<T>& a, const V<T>& b) { V<T> d = vsub(a, b); return vdot(d, d); }
template <class T> __device__ T pe_sq(const V<T>& p, const V<T>& e0, const V<T>& e1) {
  V<T> edge = vsub(e1, e0), off = vsub(p, e0);
  V<T> c = vcross(edge, off);
  return vdot(c, c) / safe_den(vdot(edge, edge));
}
template <class T> __device__ T pl_sq(const V<T>& p, const V<T>& t0, const V<T>& t1, const V<T>& t2) {
  V<T> n = vcross(vsub(t1, t0), vsub(t2, t0));
  T s = vdot(vsub(p, t0), n);
  return s * s / safe_den(vdot(n, n));
}
template <class T> __device__ T ll_sq(const V<T>& a0, const V<T>& a1, const V<T>& b0, const V<T>& b1) {
  V<T> n = vcross(vsub(a1, a0), vsub(b1, b0));
  T s = vdot(vsub(b0, a0), n);
  return s * s / safe_den(vdot(n, n));
}
template <class T> __device__ T pt_dist_sq(const V<T>* x, int type) {
  switch (type) {
    case 0: return pp_sq(x[0], x[1]);
    case 1: return pp_sq(x[0], x[2]);
    case 2: return pp_sq(x[0], x[3]);
    case 3: return pe_sq(x[0], x[1], x[2]);
    case 4: return pe_sq(x[0], x[2], x[3]);
    case 5: return pe_sq(x[0], x[3], x[1]);
    default: return pl_sq(x[0], x[1], x[2], x[3]);
  }
}
template <class T> __device__ T ee_dist_sq(const V<T>* x, int type) {
  switch (type) {
    case 0: return pp_sq(x[0], x[2]);
    case 1: return pp_sq(x[0], x[3]);
    case 2: return pp_sq(x[1], x[2]);
    case 3: return pp_sq(x[1], x[3]);
    case 4: return pe_sq(x[2], x[0], x[1]);
    case 5: return pe_sq(x[3], x[0], x[1]);
    case 6: return pe_sq(x[0], x[2], x[3]);
    case 7: return pe_sq(x[1], x[2], x[3]);
    default: return ll_sq(x[0], x[1], x[2], x[3]);
  }
}
__device__ int classify_pt(const V<double>* x) {
  V<double> p = x[0], t0 = x[1], t1 = x[2], t2 = x[3];
  V<double> ab = vsub(t1, t0), ac = vsub(t2, t0), ap = vsub(p, t0);
  double d1 = vdot(ab, ap), d2 = vdot(ac, ap);
  bool in_t0 = d1 <= 0.0 && d2 <= 0.0;
  V<double> bp = vsub(p, t1);
  double d3 = vdot(ab, bp), d4 = vdot(ac, bp);
  bool in_t1 = d3 >= 0.0 && d4 <= d3;
  V<double> cp = vsub(p, t2);
  double d5 = vdot(ab, cp), d6 = vdot(ac, cp);
  bool in_t2 = d6 >= 0.0 && d5 <= d6;
  double vc = d1 * d4 - d3 * d2;
  bool in_e0 = vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0;
  double va = d3 * d6 - d5 * d4;
  bool in_e1 = va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0;
  double vb = d5 * d2 - d1 * d6;
  bool in_e2 = vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0;
  return in_t0 ? 0 : in_t1 ? 1 : in_t2 ? 2 : in_e0 ? 3 : in_e1 ? 4 : in_e2 ? 5 : 6;
}
__device__ double proj_param(V<double> p, V<double> e0, V<double> e1) {
  V<double> e = vsub(e1, e0);
  double l = vdot(e, e);
  return vdot(vsub(p, e0), e) / (l > 0.0 ? l : 1.0);
}
__device__ int classify_ee(const V<double>* x) {
  V<double> a0 = x[0], a1 = x[1], b0 = x[2], b1 = x[3];
  V<double> u = vsub(a1, a0), v = vsub(b1, b0), w = vsub(a0, b0);
  double a = vdot(u, u), b = vdot(u, v), c = vdot(v, v), d = vdot(u, w), e = vdot(v, w);
  double den = a * c - b * b;
  bool parallel = den <= 1.0e-12 * a * c;
  double sd = parallel ? 1.0 : den;
  double s = (b * e - c * d) / sd, t = (a * e - b * d) / sd;
  bool interior = !parallel && s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0;
  double tb0 = proj_param(b0, a0, a1), tb1 = proj_param(b1, a0, a1);
  double ta0 = proj_param(a0, b0, b1), ta1 = proj_param(a1, b0, b1);
  auto in = [](double q) { return q >= 0.0 && q <= 1.0; };
  const double inf = __longlong_as_double(0x7ff0000000000000LL);
  double cand[9] = {pp_sq(a0, b0), pp_sq(a0, b1), pp_sq(a1, b0), pp_sq(a1, b1),
                    in(tb0) ? pe_sq(b0, a0, a1) : inf, in(tb1) ? pe_sq(b1, a0, a1) : inf,
                    in(ta0) ? pe_sq(a0, b0, b1) : inf, in(ta1) ? pe_sq(a1, b0, b1) : inf,
                    interior ? ll_sq(a0, a1, b0, b1) : inf};
  int best = 0;  // jnp.argmin: first minimum; NaN never appears for valid pairs
  for (int k = 1; k < 9; ++k)
    if (cand[k] < cand[best]) best = k;
  return best;
}
// (gap, mollifier) with classification and mollifier threshold frozen at the given positions
template <class T> __device__ void gap_and_mollifier(const V<T>* x, const V<double>* xv, const V<double>* rest,
                                                     int pair_type, T& gap, T& moll) {
  T dsq;
  if (pair_type == 0) {
    dsq = pt_dist_sq(x, classify_pt(xv));
    moll = cst<T>(1.0);
  } else {
    dsq = ee_dist_sq(x, classify_ee(xv));
    V<double> ra = vsub(rest[1], rest[0]), rb = vsub(rest[3], rest[2]);
    double eps_x = 1.0e-3 * vdot(ra, ra) * vdot(rb, rb);
    V<T> cr = vcross(vsub(x[1], x[0]), vsub(x[3], x[2]));
    T c = vdot(cr, cr);
    T ratio = c / (eps_x > 0.0 ? eps_x : 1.0);
    moll = val(c) < eps_x ? ratio * (2.0 - ratio) : cst<T>(1.0);
  }
  gap = msqrt(dsq + 1.0e-24);
}

// ---- barrier.py: gap_energy (before kappa) ------------------------------------------------------
template <class T> __device__ T gap_energy(bool use_barrier, bool use_cubic, const T& gap, double dh, bool active) {
  bool in_range = active && val(gap) < dh;
  if (use_cubic) {
    if (!in_range) return cst<T>(0.0);
    T ex = dh - gap;
    return ex * ex * ex;
  }
  if (use_barrier) {
    if (!in_range) return cst<T>(0.0);
    double floor = 1.0e-9 * dh;
    const T& safe = gap;
    if (val(safe) < floor) {
      double lf = log(floor / dh);
      double vf = -((floor - dh) * (floor - dh)) * lf;
      double sf = -2.0 * (floor - dh) * lf - ((floor - dh) * (floor - dh)) / floor;
      return vf + sf * (safe - floor);
    }
    T d = safe - dh;
    return -(d * d) * mlog(safe / dh);
  }
  if (!in_range) return cst<T>(0.0);
  T ex = dh - gap;
  return 0.5 * ex * ex;
}

struct Params {
  double kappa, d_hat, mu, eps_v, dt;
  bool use_barrier, use_cubic, enabled;
};

// ---- barrier: kappa * mollifier * gap_energy as a jet (column dir of the Hessian) -----------------
__device__ J barrier_jet(const V<double>* xv, const V<double>* rest, int type, const Params& P, int dir) {
  V<J> x[4];
  for (int a = 0; a < 4; ++a) x[a] = {jvar(xv[a].x, 3 * a, dir), jvar(xv[a].y, 3 * a + 1, dir), jvar(xv[a].z, 3 * a + 2, dir)};
  J gap, moll;
  gap_and_mollifier(x, xv, rest, type, gap, moll);
  return P.kappa * moll * gap_energy(P.use_barrier, P.use_cubic, gap, P.d_hat, true);
}

// ---- lagged friction: frozen frame at the step start, then analytic in the two slip coordinates ----
// The live energy is mu N f0(|s|), s = (s1, s2) = T^T sum_a w_a (x_a - prev_a), linear in x, so its
// gradient is w_a T grad_s and its Hessian block (a, b) is w_a w_b T H_s T^T: no jet is needed.
struct Frame {
  double w[4], f1[3], f2[3], muN;
};
__device__ Frame friction_frame(const V<double>* prev, const V<double>* rest, int type, const Params& P) {
  V<G> xp[4];
  for (int a = 0; a < 4; ++a) {
    xp[a] = {gconst(prev[a].x), gconst(prev[a].y), gconst(prev[a].z)};
    xp[a].x.g[3 * a] = 1.0; xp[a].y.g[3 * a + 1] = 1.0; xp[a].z.g[3 * a + 2] = 1.0;
  }
  G pgap, pmoll;
  gap_and_mollifier(xp, prev, rest, type, pgap, pmoll);
  Frame F;
  double grow[4][3], best = -1.0;
  int row = 0;
  for (int a = 0; a < 4; ++a) {
    for (int i = 0; i < 3; ++i) grow[a][i] = pgap.g[3 * a + i];
    double s = grow[a][0] * grow[a][0] + grow[a][1] * grow[a][1] + grow[a][2] * grow[a][2];
    if (s > best) { best = s; row = a; }  // jnp.argmax: first maximum
  }
  double nn = sqrt(best + 1.0e-24);
  double n[3] = {grow[row][0] / nn, grow[row][1] / nn, grow[row][2] / nn};
  for (int a = 0; a < 4; ++a) F.w[a] = grow[a][0] * n[0] + grow[a][1] * n[1] + grow[a][2] * n[2];
  double ax[3] = {fabs(n[0]) < 0.9 ? 1.0 : 0.0, fabs(n[0]) < 0.9 ? 0.0 : 1.0, 0.0};
  double f1[3] = {n[1] * ax[2] - n[2] * ax[1], n[2] * ax[0] - n[0] * ax[2], n[0] * ax[1] - n[1] * ax[0]};
  double fl = sqrt(f1[0] * f1[0] + f1[1] * f1[1] + f1[2] * f1[2] + 1.0e-24);
  for (int i = 0; i < 3; ++i) F.f1[i] = f1[i] / fl;
  F.f2[0] = n[1] * F.f1[2] - n[2] * F.f1[1];
  F.f2[1] = n[2] * F.f1[0] - n[0] * F.f1[2];
  F.f2[2] = n[0] * F.f1[1] - n[1] * F.f1[0];
  // normal force: kappa |d gap_energy / d gap| at the previous gap, times the previous mollifier
  J g1 = jvar(pgap.v, 0, -1);
  J e1 = gap_energy(P.use_barrier, P.use_cubic, g1, P.d_hat, true);
  F.muN = P.mu * pmoll.v * P.kappa * fabs(e1.g[0]);
  return F;
}

// gn (PairGn): a device scalar; when nonzero the barrier's Hessian column is
// replaced by its Gauss-Newton part kappa * m * max(b''(gap), 0) * dgap/dx_p * dgap/dx_k (PSD; the
// b' * Hess(gap) and mollifier-derivative terms dropped).
// Energy, gradient and the friction block are unchanged. nullptr (Pair) means raw blocks.
__global__ void pair_kernel(const double* x, const double* prev, const double* rest, const int* pairs,
                            const int* types, const bool* valid, const double* freem, const double* prm, int np,
                            double* grad, double* blocks, double* energy, const double* gn = nullptr) {
  // 16 threads per pair; thread k < 12 computes Hessian column k (and k == 0 the energy and gradient)
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  int e = (int)(t >> 4), k = (int)(t & 15);
  if (e >= np || k >= NV) return;
  double* B = blocks + 144 * (size_t)e;
  const int* vs = pairs + 4 * e;
  int b = k / 3, j = k % 3;
  double col[NV], gr[NV], en = 0.0;
  for (int p = 0; p < NV; ++p) { col[p] = 0.0; gr[p] = 0.0; }
  Params P{prm[0], prm[1], prm[2], prm[3], prm[4], prm[5] != 0.0, prm[6] != 0.0, prm[7] != 0.0};
  if (valid[e] && P.enabled) {
    V<double> xv[4], pv[4], rv[4];
    for (int a = 0; a < 4; ++a) {
      int v = vs[a];
      xv[a] = {x[3 * v], x[3 * v + 1], x[3 * v + 2]};
      pv[a] = {prev[3 * v], prev[3 * v + 1], prev[3 * v + 2]};
      rv[a] = {rest[3 * v], rest[3 * v + 1], rest[3 * v + 2]};
    }
    int type = types[e];
    // Exact culls: the barrier is identically zero (with its derivatives) when the gap at x is
    // >= d_hat, and the friction when the gap at the step start is (both mask on gap < d_hat).
    double gx, mx, gp, mp;
    gap_and_mollifier<double>(xv, xv, rv, type, gx, mx);
    gap_and_mollifier<double>(pv, pv, rv, type, gp, mp);
    if (gx < P.d_hat) {
      {
        J E = barrier_jet(xv, rv, type, P, k);
        en = E.v;
        for (int p = 0; p < NV; ++p) { col[p] = E.gd[p]; gr[p] = E.g[p]; }
      }
      if (gn != nullptr && gn[0] != 0.0) {
        V<G> xg[4];
        for (int a = 0; a < 4; ++a) {
          xg[a] = {gconst(xv[a].x), gconst(xv[a].y), gconst(xv[a].z)};
          xg[a].x.g[3 * a] = 1.0; xg[a].y.g[3 * a + 1] = 1.0; xg[a].z.g[3 * a + 2] = 1.0;
        }
        G ggap, gmoll;
        gap_and_mollifier(xg, xv, rv, type, ggap, gmoll);
        J s = jvar(ggap.v, 0, 0);  // scalar gap with g[0] = d = 1: gd[0] is b''(gap)
        double b2 = gap_energy(P.use_barrier, P.use_cubic, s, P.d_hat, true).gd[0];
        b2 = isfinite(b2) ? fmax(b2, 0.0) : 0.0;
        double c = P.kappa * gmoll.v * b2 * ggap.g[k];
        for (int p = 0; p < NV; ++p) col[p] = c * ggap.g[p];
      }
    }
    if (P.mu != 0.0 && gp < P.d_hat) {
      Frame F = friction_frame(pv, rv, type, P);
      double r[3] = {0.0, 0.0, 0.0};
      for (int a = 0; a < 4; ++a) {
        r[0] += F.w[a] * (xv[a].x - pv[a].x);
        r[1] += F.w[a] * (xv[a].y - pv[a].y);
        r[2] += F.w[a] * (xv[a].z - pv[a].z);
      }
      double s1 = r[0] * F.f1[0] + r[1] * F.f1[1] + r[2] * F.f1[2];
      double s2 = r[0] * F.f2[0] + r[1] * F.f2[1] + r[2] * F.f2[2];
      double slip = sqrt(s1 * s1 + s2 * s2 + 1.0e-24);
      double evh = P.eps_v * P.dt, f0, d1, d2;
      if (slip < evh) {
        double sc = slip / evh;
        f0 = evh * (-(sc * sc * sc) * (1.0 / 3.0) + sc * sc + 1.0 / 3.0);
        d1 = -sc * sc + 2.0 * sc;
        d2 = (2.0 - 2.0 * sc) / evh;
      } else {
        f0 = slip; d1 = 1.0; d2 = 0.0;
      }
      // d slip / ds = s / slip; d2 slip / ds2 = I / slip - s s^T / slip^3
      double u1 = s1 / slip, u2 = s2 / slip, q = d1 / slip;
      double g1 = F.muN * d1 * u1, g2 = F.muN * d1 * u2;
      double h11 = F.muN * (d2 * u1 * u1 + q * (1.0 - u1 * u1));
      double h12 = F.muN * (d2 * u1 * u2 - q * u1 * u2);
      double h22 = F.muN * (d2 * u2 * u2 + q * (1.0 - u2 * u2));
      en += F.muN * f0;
      // column (b, j): w_a w_b (f1_i, f2_i) H (f1_j, f2_j)^T
      double c1 = h11 * F.f1[j] + h12 * F.f2[j], c2 = h12 * F.f1[j] + h22 * F.f2[j];
      for (int p = 0; p < NV; ++p) {
        int a = p / 3, i = p % 3;
        col[p] += F.w[a] * F.w[b] * (F.f1[i] * c1 + F.f2[i] * c2);
        gr[p] += F.w[a] * (g1 * F.f1[i] + g2 * F.f2[i]);
      }
    }
  }
  if (k == 0) {
    energy[e] = en;
    for (int p = 0; p < NV; ++p)
      if (gr[p] != 0.0) atomicAdd(grad + 3 * vs[p / 3] + p % 3, gr[p]);
  }
  // column k: blocks[a][b][i][j] at ((a*4+b)*3+i)*3+j with (b, j) = k, masked by free rows and columns
  double fq = valid[e] ? freem[3 * vs[b] + j] : 0.0;
  for (int p = 0; p < NV; ++p) {
    int a = p / 3, i = p % 3;
    B[((a * 4 + b) * 3 + i) * 3 + j] = fq != 0.0 ? col[p] * freem[3 * vs[a] + i] * fq : 0.0;
  }
}

static ffi::Error PairImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> x, ffi::Buffer<ffi::F64> prev,
                           ffi::Buffer<ffi::F64> rest, ffi::Buffer<ffi::S32> pairs, ffi::Buffer<ffi::S32> types,
                           ffi::Buffer<ffi::PRED> valid, ffi::Buffer<ffi::F64> freem, ffi::Buffer<ffi::F64> params,
                           ffi::ResultBuffer<ffi::F64> grad, ffi::ResultBuffer<ffi::F64> blocks,
                           ffi::ResultBuffer<ffi::F64> energy) {
  int np = (int)types.element_count();
  if (x.element_count() % 3 || prev.element_count() != x.element_count() || rest.element_count() != x.element_count() ||
      freem.element_count() != x.element_count() || grad->element_count() != x.element_count() ||
      pairs.element_count() != 4 * (size_t)np || valid.element_count() != (size_t)np || params.element_count() < 8 ||
      blocks->element_count() != 144 * (size_t)np || energy->element_count() != (size_t)np)
    return ffi::Error::InvalidArgument("pair: array sizes do not match");
  cudaMemsetAsync(grad->typed_data(), 0, sizeof(double) * x.element_count(), stream);
  if (np > 0) {
    const int T = 128;
    long long threads = 16LL * np;
    pair_kernel<<<(int)((threads + T - 1) / T), T, 0, stream>>>(x.typed_data(), prev.typed_data(), rest.typed_data(),
                                                   pairs.typed_data(), types.typed_data(), valid.typed_data(),
                                                   freem.typed_data(), params.typed_data(), np, grad->typed_data(),
                                                   blocks->typed_data(), energy->typed_data());
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(Pair, PairImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()    // x (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // step-start positions (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // rest positions (V, 3)
                                  .Arg<ffi::Buffer<ffi::S32>>()    // pair vertices (P, 4)
                                  .Arg<ffi::Buffer<ffi::S32>>()    // pair type (P,)
                                  .Arg<ffi::Buffer<ffi::PRED>>()   // pair valid (P,)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // free mask (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // [kappa, d_hat, mu, eps_v, dt, barrier, cubic, enabled]
                                  .Ret<ffi::Buffer<ffi::F64>>()    // gradient (V, 3)
                                  .Ret<ffi::Buffer<ffi::F64>>()    // blocks (P, 144)
                                  .Ret<ffi::Buffer<ffi::F64>>(), NEWTON_MK_TRAITS);  // energy (P,)

static ffi::Error PairGnImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> x, ffi::Buffer<ffi::F64> prev,
                             ffi::Buffer<ffi::F64> rest, ffi::Buffer<ffi::S32> pairs, ffi::Buffer<ffi::S32> types,
                             ffi::Buffer<ffi::PRED> valid, ffi::Buffer<ffi::F64> freem, ffi::Buffer<ffi::F64> params,
                             ffi::Buffer<ffi::F64> gn, ffi::ResultBuffer<ffi::F64> grad,
                             ffi::ResultBuffer<ffi::F64> blocks, ffi::ResultBuffer<ffi::F64> energy) {
  int np = (int)types.element_count();
  if (x.element_count() % 3 || prev.element_count() != x.element_count() || rest.element_count() != x.element_count() ||
      freem.element_count() != x.element_count() || grad->element_count() != x.element_count() ||
      pairs.element_count() != 4 * (size_t)np || valid.element_count() != (size_t)np || params.element_count() < 8 ||
      blocks->element_count() != 144 * (size_t)np || energy->element_count() != (size_t)np || gn.element_count() != 1)
    return ffi::Error::InvalidArgument("pair: array sizes do not match");
  cudaMemsetAsync(grad->typed_data(), 0, sizeof(double) * x.element_count(), stream);
  if (np > 0) {
    const int T = 128;
    long long threads = 16LL * np;
    pair_kernel<<<(int)((threads + T - 1) / T), T, 0, stream>>>(x.typed_data(), prev.typed_data(), rest.typed_data(),
                                                   pairs.typed_data(), types.typed_data(), valid.typed_data(),
                                                   freem.typed_data(), params.typed_data(), np, grad->typed_data(),
                                                   blocks->typed_data(), energy->typed_data(), gn.typed_data());
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(PairGn, PairGnImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()    // x (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // step-start positions (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // rest positions (V, 3)
                                  .Arg<ffi::Buffer<ffi::S32>>()    // pair vertices (P, 4)
                                  .Arg<ffi::Buffer<ffi::S32>>()    // pair type (P,)
                                  .Arg<ffi::Buffer<ffi::PRED>>()   // pair valid (P,)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // free mask (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // [kappa, d_hat, mu, eps_v, dt, barrier, cubic, enabled]
                                  .Arg<ffi::Buffer<ffi::F64>>()    // gn flag (1,): nonzero = Gauss-Newton barrier block
                                  .Ret<ffi::Buffer<ffi::F64>>()    // gradient (V, 3)
                                  .Ret<ffi::Buffer<ffi::F64>>()    // blocks (P, 144)
                                  .Ret<ffi::Buffer<ffi::F64>>(), NEWTON_MK_TRAITS);  // energy (P,)

// ---- DAT: dat.pair_truncation_ratios for every pair, min-scattered onto the vertices ----------
// Nothing here is differentiated (truncate_displacement stops the
// gradient of the factors). The vertex buffer starts from the collider ratios computed in JAX;
// ratios are >= +0, so an unsigned 64-bit atomicMin on the bit patterns is a double minimum.
__device__ __forceinline__ void atomic_min_nonneg(double* address, double value) {
  atomicMin(reinterpret_cast<unsigned long long*>(address), (unsigned long long)__double_as_longlong(value));
}
__device__ __forceinline__ double relaxed_ratio(double room, double closing, double relaxation) {
  bool approaching = closing > 0.0;
  double hit = fmax(room, 0.0) / (approaching ? closing : 1.0);
  double ratio = hit * relaxation >= 1.0 ? 1.0 : relaxation * hit;
  return approaching ? ratio : 1.0;
}
__global__ void dat_kernel(const double* anchor, const double* disp, const int* pairs, const int* types,
                           const bool* valid, const double* prm, int np, double* ratios) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= np || !valid[e]) return;  // an invalid slot asks a factor of exactly 1: no effect on a minimum
  double relaxation = prm[0], separation = prm[1];
  const int* vs = pairs + 4 * e;
  int type = types[e];
  V<double> av[4], dv[4];
  V<G> xa[4];
  for (int a = 0; a < 4; ++a) {
    int v = vs[a];
    av[a] = {anchor[3 * v], anchor[3 * v + 1], anchor[3 * v + 2]};
    dv[a] = {disp[3 * v], disp[3 * v + 1], disp[3 * v + 2]};
    xa[a] = {gconst(av[a].x), gconst(av[a].y), gconst(av[a].z)};
    xa[a].x.g[3 * a] = 1.0; xa[a].y.g[3 * a + 1] = 1.0; xa[a].z.g[3 * a + 2] = 1.0;
  }
  G dsq = type == 0 ? pt_dist_sq(xa, classify_pt(av)) : ee_dist_sq(xa, classify_ee(av));
  G gapj = msqrt(dsq + 1.0e-24);
  double gap = gapj.v;
  double sa[4] = {1.0, type == 0 ? 0.0 : 1.0, 0.0, 0.0};
  double n[3] = {0.0, 0.0, 0.0};
  for (int a = 0; a < 4; ++a)
    for (int i = 0; i < 3; ++i) n[i] += sa[a] * gapj.g[3 * a + i];
  double nl = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + 1.0e-30);
  for (int i = 0; i < 3; ++i) n[i] /= nl;
  double w[4], closing[4], sign[4], sb[3] = {0.0, 0.0, 0.0}, appa = 0.0, appb = 0.0;
  for (int a = 0; a < 4; ++a) {
    w[a] = gapj.g[3 * a] * n[0] + gapj.g[3 * a + 1] * n[1] + gapj.g[3 * a + 2] * n[2];
    double side_b = 1.0 - sa[a];
    sign[a] = sa[a] - side_b;
    sb[0] += -w[a] * side_b * av[a].x; sb[1] += -w[a] * side_b * av[a].y; sb[2] += -w[a] * side_b * av[a].z;
    closing[a] = -sign[a] * (dv[a].x * n[0] + dv[a].y * n[1] + dv[a].z * n[2]);
    double app = fmax(closing[a], 0.0);
    appa = fmax(appa, app * sa[a]);
    appb = fmax(appb, app * side_b);
  }
  double total = appa + appb, safe_gap = fmax(gap, 1.0e-30);
  double fb = (total > 0.0 && gap >= 2.0 * separation) ? appb / (total > 0.0 ? total : 1.0) : 0.5;
  double minimum = fmin(fmax(0.05, separation / safe_gap), 0.5);
  fb = fmin(fmax(fb, minimum), 1.0 - minimum);
  double pp[3] = {sb[0] + fb * gap * n[0], sb[1] + fb * gap * n[1], sb[2] + fb * gap * n[2]};
  for (int a = 0; a < 4; ++a) {
    double room = sign[a] * ((av[a].x - pp[0]) * n[0] + (av[a].y - pp[1]) * n[1] + (av[a].z - pp[2]) * n[2]) - separation;
    double r = relaxed_ratio(room, closing[a], relaxation);
    if (r < 1.0) atomic_min_nonneg(ratios + vs[a], r > 0.0 ? r : 0.0);
  }
}

static ffi::Error PairDatImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> anchor, ffi::Buffer<ffi::F64> disp,
                              ffi::Buffer<ffi::S32> pairs, ffi::Buffer<ffi::S32> types, ffi::Buffer<ffi::PRED> valid,
                              ffi::Buffer<ffi::F64> base, ffi::Buffer<ffi::F64> params,
                              ffi::ResultBuffer<ffi::F64> ratios) {
  int np = (int)types.element_count();
  if (anchor.element_count() != 3 * base.element_count() || disp.element_count() != anchor.element_count() ||
      ratios->element_count() != base.element_count() || pairs.element_count() != 4 * (size_t)np ||
      valid.element_count() != (size_t)np)
    return ffi::Error::InvalidArgument("pair dat: array sizes do not match");
  cudaMemcpyAsync(ratios->typed_data(), base.typed_data(), sizeof(double) * base.element_count(),
                  cudaMemcpyDeviceToDevice, stream);
  if (np > 0) {
    const int T = 128;
    dat_kernel<<<(np + T - 1) / T, T, 0, stream>>>(anchor.typed_data(), disp.typed_data(), pairs.typed_data(),
                                                   types.typed_data(), valid.typed_data(), params.typed_data(), np,
                                                   ratios->typed_data());
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(PairDat, PairDatImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()    // anchor positions (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // displacement since the anchor (V, 3)
                                  .Arg<ffi::Buffer<ffi::S32>>()    // pair vertices (P, 4)
                                  .Arg<ffi::Buffer<ffi::S32>>()    // pair type (P,)
                                  .Arg<ffi::Buffer<ffi::PRED>>()   // pair valid (P,)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // collider ratios (V,)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // [relaxation, separation]
                                  .Ret<ffi::Buffer<ffi::F64>>(), NEWTON_MK_TRAITS);  // vertex ratios (V,)

// ---- energy only: barrier + lagged friction per pair in plain doubles ----
// The same value functions and exact culls as pair_kernel, without the jet: what the Newton loop's
// energy (f0 and every line-search trial) needs. Not differentiated.
__global__ void pair_energy_kernel(const double* x, const double* prev, const double* rest, const int* pairs,
                                   const int* types, const bool* valid, const double* prm, int np, double* energy,
                                   int batch = 1, long long xstride = 0) {
  // ``batch`` > 1 (iteration 129): thread (k, e) reads positions k of ``x`` (K, V, 3) and writes
  // energy[k * np + e]; the step-start positions and the pair set are shared.
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)batch * np) return;
  int e = (int)(idx % np);
  x += (idx / np) * xstride;
  energy += (idx / np) * np;
  Params P{prm[0], prm[1], prm[2], prm[3], prm[4], prm[5] != 0.0, prm[6] != 0.0, prm[7] != 0.0};
  double en = 0.0;
  if (valid[e] && P.enabled) {
    const int* vs = pairs + 4 * e;
    V<double> xv[4], pv[4], rv[4];
    for (int a = 0; a < 4; ++a) {
      int v = vs[a];
      xv[a] = {x[3 * v], x[3 * v + 1], x[3 * v + 2]};
      pv[a] = {prev[3 * v], prev[3 * v + 1], prev[3 * v + 2]};
      rv[a] = {rest[3 * v], rest[3 * v + 1], rest[3 * v + 2]};
    }
    int type = types[e];
    double gx, mx, gp, mp;
    gap_and_mollifier<double>(xv, xv, rv, type, gx, mx);
    gap_and_mollifier<double>(pv, pv, rv, type, gp, mp);
    if (gx < P.d_hat) en = P.kappa * mx * gap_energy<double>(P.use_barrier, P.use_cubic, gx, P.d_hat, true);
    if (P.mu != 0.0 && gp < P.d_hat) {
      Frame F = friction_frame(pv, rv, type, P);
      double r[3] = {0.0, 0.0, 0.0};
      for (int a = 0; a < 4; ++a) {
        r[0] += F.w[a] * (xv[a].x - pv[a].x);
        r[1] += F.w[a] * (xv[a].y - pv[a].y);
        r[2] += F.w[a] * (xv[a].z - pv[a].z);
      }
      double s1 = r[0] * F.f1[0] + r[1] * F.f1[1] + r[2] * F.f1[2];
      double s2 = r[0] * F.f2[0] + r[1] * F.f2[1] + r[2] * F.f2[2];
      double slip = sqrt(s1 * s1 + s2 * s2 + 1.0e-24), evh = P.eps_v * P.dt, f0;
      if (slip < evh) {
        double sc = slip / evh;
        f0 = evh * (-(sc * sc * sc) * (1.0 / 3.0) + sc * sc + 1.0 / 3.0);
      } else {
        f0 = slip;
      }
      en += F.muN * f0;
    }
  }
  energy[e] = en;
}

static ffi::Error PairEnergyImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> x, ffi::Buffer<ffi::F64> prev,
                                 ffi::Buffer<ffi::F64> rest, ffi::Buffer<ffi::S32> pairs, ffi::Buffer<ffi::S32> types,
                                 ffi::Buffer<ffi::PRED> valid, ffi::Buffer<ffi::F64> params,
                                 ffi::ResultBuffer<ffi::F64> energy) {
  int np = (int)types.element_count();
  // Batched over a leading axis of ``x`` (jax.vmap with vmap_method="expand_dims").
  long long nv3 = (long long)rest.element_count();
  int batch = nv3 > 0 ? (int)(x.element_count() / nv3) : 1;
  if (batch < 1 || (long long)batch * nv3 != (long long)x.element_count() ||
      (long long)prev.element_count() != nv3 || (long long)batch * np != (long long)energy->element_count())
    return ffi::Error::InvalidArgument("pair energy: batch sizes do not match");
  if (pairs.element_count() != 4 * (size_t)np || valid.element_count() != (size_t)np)
    return ffi::Error::InvalidArgument("pair energy: pair arrays do not match");
  if (np > 0) {
    const int T = 128;
    pair_energy_kernel<<<(int)(((long long)batch * np + T - 1) / T), T, 0, stream>>>(
        x.typed_data(), prev.typed_data(), rest.typed_data(), pairs.typed_data(), types.typed_data(),
        valid.typed_data(), params.typed_data(), np, energy->typed_data(), batch, nv3);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(PairEnergy, PairEnergyImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()    // x (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // step-start positions (V, 3)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // rest positions (V, 3)
                                  .Arg<ffi::Buffer<ffi::S32>>()    // pair vertices (P, 4)
                                  .Arg<ffi::Buffer<ffi::S32>>()    // pair type (P,)
                                  .Arg<ffi::Buffer<ffi::PRED>>()   // pair valid (P,)
                                  .Arg<ffi::Buffer<ffi::F64>>()    // [kappa, d_hat, mu, eps_v, dt, barrier, cubic, enabled]
                                  .Ret<ffi::Buffer<ffi::F64>>(), NEWTON_MK_TRAITS);  // energy (P,)
