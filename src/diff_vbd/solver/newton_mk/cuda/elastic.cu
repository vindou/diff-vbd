// Elasticity per tet in one kernel: energy, gradient (scattered into the vertices) and the 12x12
// element Hessian block, the same blocks jax.hessian builds from materials.tet_energy.
//
// Default law, stable Neo-Hookean (materials.stable_neo_hookean_energy_density, Smith et al. 2018):
//   mu' = 4/3 mu, lam' = lam + 5/6 mu, alpha = 1 + 3/4 mu'/lam'
//   psi = mu'/2 [(Ic - 3) - log1p((Ic - 3)/4)] + lam'/2 (J - 1)(J + 1 - 2 alpha)
// With F = [f0 f1 f2] (columns) and F = Ds Dm^-1, Ds = [x1-x0, x2-x0, x3-x0]:
//   P  = mu' (1 - 1/(Ic+1)) F + lam' (J - alpha) cof(F)
//   d2psi/dF2 = mu' [(1 - 1/(Ic+1)) I9 + 2/(Ic+1)^2 vec(F) vec(F)^T]
//             + lam' [vec(cof) vec(cof)^T + (J - alpha) d2J/dF2]
// with vec stacking columns, and d2J/dF2 the skew blocks of the triple product.
//
// The other laws (constitutive.py) share one form,
//   psi = s [f(C) - c log1p((I1 - 3)/4)] + lam'/2 (J - 1)(J + 1 - 2 alpha),   C = F^T F,
// and one code path: the distortion part enters through its second Piola-Kirchhoff stress
// S = 2 d/dC and its material tangent D = 4 d2/dC2 (law_eval), the volumetric part as above:
//   P = F S + lam' (J - alpha) cof(F)
//   d2psi[dF, dF'] = S : (dF^T dF') + sym(F^T dF) : D : sym(F^T dF') + volumetric
// The law arrives as a record of doubles (laws.py): [kind, k_s, k_l, k_a, c, n0, n1, -, parameters],
// with s = mu k_s, lam' = lam + mu k_l, alpha = 1 + mu k_a / lam' per tet.

#include <cstdlib>

#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// Built with -DNEWTON_MK_CMDBUF (build: --define NEWTON_MK_CMDBUF), the handlers declare themselves command-buffer
// compatible so XLA can capture them in CUDA graphs; default builds keep XLA's default handling.
#ifdef NEWTON_MK_CMDBUF
#define NEWTON_MK_TRAITS {ffi::Traits::kCmdBufferCompatible}
#else
#define NEWTON_MK_TRAITS {}
#endif

__device__ __forceinline__ void cross3(const double* a, const double* b, double* c) {
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
}

// skew(v) w = v x w
__device__ __forceinline__ void skew(const double* v, double s, double* M /*3x3 row-major, added*/) {
  M[1] += -s * v[2]; M[2] += s * v[1];
  M[3] += s * v[2];  M[5] += -s * v[0];
  M[6] += -s * v[1]; M[7] += s * v[0];
}

// Per-tet kinematics: F and cof(F) by columns, the shape weights w, the rest volume and J.
struct TetFrame {
  double f[3][3], cof[3][3], w[4][3];
  double vol, J;
};

__device__ __forceinline__ void tet_frame(const double* x, const double* rest, const int* t, TetFrame& o) {
    double Dm[9], Ds[9];
    for (int k = 0; k < 3; ++k)
      for (int i = 0; i < 3; ++i) {
        Dm[3 * i + k] = rest[3 * t[k + 1] + i] - rest[3 * t[0] + i];
        Ds[3 * i + k] = x[3 * t[k + 1] + i] - x[3 * t[0] + i];
      }
    double det = Dm[0] * (Dm[4] * Dm[8] - Dm[5] * Dm[7]) - Dm[1] * (Dm[3] * Dm[8] - Dm[5] * Dm[6]) +
                 Dm[2] * (Dm[3] * Dm[7] - Dm[4] * Dm[6]);
    double B[9];
    const double rdet = 1.0 / det;  // one division, not nine (within an ulp of the quotients)
    B[0] = (Dm[4] * Dm[8] - Dm[5] * Dm[7]) * rdet;
    B[1] = (Dm[2] * Dm[7] - Dm[1] * Dm[8]) * rdet;
    B[2] = (Dm[1] * Dm[5] - Dm[2] * Dm[4]) * rdet;
    B[3] = (Dm[5] * Dm[6] - Dm[3] * Dm[8]) * rdet;
    B[4] = (Dm[0] * Dm[8] - Dm[2] * Dm[6]) * rdet;
    B[5] = (Dm[2] * Dm[3] - Dm[0] * Dm[5]) * rdet;
    B[6] = (Dm[3] * Dm[7] - Dm[4] * Dm[6]) * rdet;
    B[7] = (Dm[1] * Dm[6] - Dm[0] * Dm[7]) * rdet;
    B[8] = (Dm[0] * Dm[4] - Dm[1] * Dm[3]) * rdet;
    o.vol = fabs(det) / 6.0;
    for (int c = 0; c < 3; ++c)
      for (int i = 0; i < 3; ++i)
        o.f[c][i] = Ds[3 * i + 0] * B[0 + c] + Ds[3 * i + 1] * B[3 + c] + Ds[3 * i + 2] * B[6 + c];
    for (int c = 0; c < 3; ++c) {
      o.w[1][c] = B[0 + c];
      o.w[2][c] = B[3 + c];
      o.w[3][c] = B[6 + c];
      o.w[0][c] = -(o.w[1][c] + o.w[2][c] + o.w[3][c]);
    }
    cross3(o.f[1], o.f[2], o.cof[0]);
    cross3(o.f[2], o.f[0], o.cof[1]);
    cross3(o.f[0], o.f[1], o.cof[2]);
    o.J = o.f[0][0] * o.cof[0][0] + o.f[0][1] * o.cof[0][1] + o.f[0][2] * o.cof[0][2];
}

// Stable Neo-Hookean state: the kinematics, the energy and the three stress scalars.
struct TetState : TetFrame {
  double energy, mu, lam, s_dev, s_vol, ic1;
};

__device__ __forceinline__ void tet_state(const double* x, const double* rest, const int* t, double mu_raw,
                                          double lam_raw, TetState& o) {
    tet_frame(x, rest, t, o);
    const double mu = (4.0 / 3.0) * mu_raw;
    const double lam = lam_raw + (5.0 / 6.0) * mu_raw;
    const double alpha = 1.0 + 0.75 * mu / lam;
    double ic3 = 0.0;
    for (int c = 0; c < 3; ++c)
      for (int i = 0; i < 3; ++i) {
        double d = (i == c) ? 1.0 : 0.0;
        ic3 += (o.f[c][i] - d) * (o.f[c][i] + d);
      }
    const double J = o.J;
    o.energy = o.vol * (0.5 * mu * (ic3 - log1p(ic3 / 4.0)) + 0.5 * lam * (J - 1.0) * (J + 1.0 - 2.0 * alpha));
    const double ic1 = ic3 + 4.0;
    o.mu = mu; o.lam = lam; o.s_dev = mu * (1.0 - 1.0 / ic1); o.s_vol = lam * (J - alpha); o.ic1 = ic1;
}

// ---- quadratic tetrahedra (10 nodes), stable Neo-Hookean ---------------------------------------
// Nodes: the 4 corners, then the mid-edge nodes of edges 01, 12, 02, 03, 13, 23 (kinematics.py,
// TET10_EDGES). Subparametric: the rest element is the straight-edged tet of the corners, so the
// gradients of the barycentric coordinates L_k are constant, and the deformation gradient at a
// quadrature point q is F = sum_a x_a (grad N_a)^T with grad N_a = sum_k dN_a/dL_k(q) grad L_k:
//   corner a:          (4 L_a - 1) grad L_a
//   mid-edge of (i,j): 4 L_j grad L_i + 4 L_i grad L_j
// Four quadrature points, L_k = T10_A at k = q and T10_B elsewhere, weight 1/4 each.
// Per-element state (T10_STATE doubles): grad L (0..11, row k), vol (12), then per point
// (13 + 22 q): f (9, by columns as in the linear state), cof (9), s_dev, s_vol, s_ff, lam'.
// The linear element's code above is not used and not changed.
#define T10_STATE 101
#define T10_A 0.5854101966249685
#define T10_B 0.1381966011250105

// grad N_a at quadrature point q, from the barycentric gradients G (4 rows of 3).
__device__ __forceinline__ void tet10_weight(const double* G, int q, int a, double* w) {
  if (a < 4) {
    const double c = 4.0 * (a == q ? T10_A : T10_B) - 1.0;
    for (int k = 0; k < 3; ++k) w[k] = c * G[3 * a + k];
    return;
  }
  // edges 01, 12, 02, 03, 13, 23
  const int i = (a == 5) ? 1 : (a == 8) ? 1 : (a == 9) ? 2 : 0;
  const int j = (a == 4) ? 1 : (a == 5 || a == 6) ? 2 : 3;
  const double ci = 4.0 * (j == q ? T10_A : T10_B), cj = 4.0 * (i == q ? T10_A : T10_B);
  for (int k = 0; k < 3; ++k) w[k] = ci * G[3 * i + k] + cj * G[3 * j + k];
}

// The element's state at positions x (see the layout above); returns its energy. ``st`` may be
// null: then only the energy is computed.
__device__ __forceinline__ double tet10_store(const double* x, const double* rest, const int* t, double mu_raw,
                                              double lam_raw, double* st) {
  double Dm[9];
  for (int k = 0; k < 3; ++k)
    for (int i = 0; i < 3; ++i) Dm[3 * i + k] = rest[3 * t[k + 1] + i] - rest[3 * t[0] + i];
  const double det = Dm[0] * (Dm[4] * Dm[8] - Dm[5] * Dm[7]) - Dm[1] * (Dm[3] * Dm[8] - Dm[5] * Dm[6]) +
                     Dm[2] * (Dm[3] * Dm[7] - Dm[4] * Dm[6]);
  const double rdet = 1.0 / det;
  double G[12];  // rows 1..3: the inverse of Dm; row 0: minus their sum
  G[3] = (Dm[4] * Dm[8] - Dm[5] * Dm[7]) * rdet;
  G[4] = (Dm[2] * Dm[7] - Dm[1] * Dm[8]) * rdet;
  G[5] = (Dm[1] * Dm[5] - Dm[2] * Dm[4]) * rdet;
  G[6] = (Dm[5] * Dm[6] - Dm[3] * Dm[8]) * rdet;
  G[7] = (Dm[0] * Dm[8] - Dm[2] * Dm[6]) * rdet;
  G[8] = (Dm[2] * Dm[3] - Dm[0] * Dm[5]) * rdet;
  G[9] = (Dm[3] * Dm[7] - Dm[4] * Dm[6]) * rdet;
  G[10] = (Dm[1] * Dm[6] - Dm[0] * Dm[7]) * rdet;
  G[11] = (Dm[0] * Dm[4] - Dm[1] * Dm[3]) * rdet;
  for (int k = 0; k < 3; ++k) G[k] = -(G[3 + k] + G[6 + k] + G[9 + k]);
  const double vol = fabs(det) / 6.0;
  const double mu = (4.0 / 3.0) * mu_raw;
  const double lam = lam_raw + (5.0 / 6.0) * mu_raw;
  const double alpha = 1.0 + 0.75 * mu / lam;
  if (st) {
    for (int k = 0; k < 12; ++k) st[k] = G[k];
    st[12] = vol;
  }
  double energy = 0.0;
  for (int q = 0; q < 4; ++q) {
    double f[3][3];  // f[c][i]: column c, component i
    for (int c = 0; c < 3; ++c)
      for (int i = 0; i < 3; ++i) f[c][i] = 0.0;
    for (int a = 0; a < 10; ++a) {
      double w[3];
      tet10_weight(G, q, a, w);
      const double* xa = x + 3 * t[a];
      for (int c = 0; c < 3; ++c)
        for (int i = 0; i < 3; ++i) f[c][i] += xa[i] * w[c];
    }
    double cof[3][3];
    cross3(f[1], f[2], cof[0]);
    cross3(f[2], f[0], cof[1]);
    cross3(f[0], f[1], cof[2]);
    const double J = f[0][0] * cof[0][0] + f[0][1] * cof[0][1] + f[0][2] * cof[0][2];
    double ic3 = 0.0;
    for (int c = 0; c < 3; ++c)
      for (int i = 0; i < 3; ++i) {
        const double d = (i == c) ? 1.0 : 0.0;
        ic3 += (f[c][i] - d) * (f[c][i] + d);
      }
    energy += 0.25 * (0.5 * mu * (ic3 - log1p(ic3 / 4.0)) + 0.5 * lam * (J - 1.0) * (J + 1.0 - 2.0 * alpha));
    if (st) {
      double* p = st + 13 + 22 * q;
      const double ic1 = ic3 + 4.0;
      for (int c = 0; c < 3; ++c)
        for (int i = 0; i < 3; ++i) {
          p[3 * c + i] = f[c][i];
          p[9 + 3 * c + i] = cof[c][i];
        }
      p[18] = mu * (1.0 - 1.0 / ic1);
      p[19] = lam * (J - alpha);
      p[20] = 2.0 * mu / (ic1 * ic1);
      p[21] = lam;
    }
  }
  return vol * energy;
}

// Row (node u, component i) of a quadratic element from its stored state: returns the gradient
// entry and, with ``blocks``, fills acc[3 v + j] = block[u][v][i][j] for the ten nodes v. Per
// quadrature point this is the linear element's row (step.cu, tet_row) with the point's grad N.
__device__ __forceinline__ double tet10_row_values(const double* st, int u, int i, const bool blocks, double* acc) {
  const double* G = st;
  const double vol = st[12];
  double gradient = 0.0;
  if (blocks)
    for (int k = 0; k < 30; ++k) acc[k] = 0.0;
  for (int q = 0; q < 4; ++q) {
    const double* p = st + 13 + 22 * q;
    const double* f = p;
    const double* cof = p + 9;
    const double s_dev = p[18], s_vol = p[19], s_ff = p[20], lam = p[21];
    double wu[3];
    tet10_weight(G, q, u, wu);
    const double wf = wu[0] * f[0 + i] + wu[1] * f[3 + i] + wu[2] * f[6 + i];
    const double wc = wu[0] * cof[0 + i] + wu[1] * cof[3 + i] + wu[2] * cof[6 + i];
    gradient += 0.25 * (s_dev * wf + s_vol * wc);
    if (!blocks) continue;
    double qm[9];
    for (int b = 0; b < 3; ++b)
      for (int j = 0; j < 3; ++j) {
        double v = s_ff * wf * f[3 * b + j] + lam * wc * cof[3 * b + j];
        if (i == j) {
          v += wu[b] * s_dev;
        } else {
          const int k = 3 - i - j;
          const double eps = ((j - i + 3) % 3 == 1) ? 1.0 : -1.0;
          for (int aa = 0; aa < 3; ++aa) {
            if (aa == b) continue;
            const int c = 3 - aa - b;
            const double sign = ((b - aa + 3) % 3 == 1) ? -s_vol : s_vol;
            v += wu[aa] * sign * (-eps * f[3 * c + k]);
          }
        }
        qm[3 * b + j] = v;
      }
    for (int v = 0; v < 10; ++v) {
      double wv[3];
      tet10_weight(G, q, v, wv);
      for (int j = 0; j < 3; ++j) acc[3 * v + j] += 0.25 * (wv[0] * qm[j] + wv[1] * qm[3 + j] + wv[2] * qm[6 + j]);
    }
  }
  if (blocks)
    for (int k = 0; k < 30; ++k) acc[k] *= vol;
  return vol * gradient;
}

// ---- the other laws -----------------------------------------------------------------------------
#define LAW_HEAD 8
#define LAW_POLYNOMIAL 1  // sum C[p][q] (I1 - 3)^p (I2 - 3)^q; n0 x n1 coefficients, row-major
#define LAW_GENT 2        // parameters: limit Jm, fraction of Jm where the quadratic continuation starts
#define LAW_OGDEN 3       // n0 terms; parameters: moduli, exponents, squared stretch floor
#define LAW_SVK 4         // tr(E^2)
// Per-tet state of these laws: f (0..8), cof (9..17), w (18..29), vol, lam' (J - alpha), lam',
// S (33..38), D (39..59). Symmetric index pairs: 0 (0,0), 1 (1,1), 2 (2,2), 3 (1,2), 4 (0,2), 5 (0,1);
// D holds the upper triangle of the 6x6 array of components D_abcd, row by row.
#define SNH_STATE 35
#define LAW_STATE 60

// A law's static shape. The handlers take it as attributes and check the record's length against
// it (law_record_size); device code branches on it and never on the record's own values, so a
// record that does not belong to the law cannot select another branch or a longer read.
struct LawDims {
  int kind, n0, n1;
};
#define LAW_TERMS_MAX 64
// Doubles in the record of a law of this shape; -1 when the shape is not one the kernels implement.
static inline long long law_record_size(int kind, int n0, int n1) {
  switch (kind) {
    case 0: return (n0 == 0 && n1 == 0) ? 0 : -1;  // stable Neo-Hookean: the record is not read
    case LAW_POLYNOMIAL:
      return (n0 >= 1 && n1 >= 1 && n0 <= LAW_TERMS_MAX && n1 <= LAW_TERMS_MAX) ? LAW_HEAD + (long long)n0 * n1 : -1;
    case LAW_GENT: return (n0 == 0 && n1 == 0) ? LAW_HEAD + 2 : -1;
    case LAW_OGDEN: return (n0 >= 1 && n0 <= LAW_TERMS_MAX && n1 == 0) ? LAW_HEAD + 2LL * n0 + 1 : -1;
    case LAW_SVK: return (n0 == 0 && n1 == 0) ? LAW_HEAD : -1;
  }
  return -1;
}

__device__ __forceinline__ int sym6(int a, int b) { return a == b ? a : 6 - a - b; }
__device__ __forceinline__ int tri21(int A, int B) {
  if (A > B) { const int t = A; A = B; B = t; }
  return A * 6 - (A * (A - 1)) / 2 + (B - A);
}

// Eigenvalues and eigenvectors (columns of Q) of the symmetric matrix with components m[sym6],
// by cyclic Jacobi rotations: small eigenvalues keep their relative accuracy, and a diagonal
// matrix (the rest state) returns at once with Q = I.
__device__ __forceinline__ void jacobi3(const double* m, double* values, double Q[3][3]) {
  double A[3][3];
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      A[a][b] = m[sym6(a, b)];
      Q[a][b] = a == b ? 1.0 : 0.0;
    }
  for (int sweep = 0; sweep < 12; ++sweep) {
    const double off = fabs(A[0][1]) + fabs(A[0][2]) + fabs(A[1][2]);
    if (off <= 1.0e-17 * (fabs(A[0][0]) + fabs(A[1][1]) + fabs(A[2][2]))) break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        const double apq = A[p][q];
        if (apq == 0.0) continue;
        const double theta = (A[q][q] - A[p][p]) / (2.0 * apq);
        const double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        const double c = 1.0 / sqrt(t * t + 1.0), sn = t * c;
        A[p][p] -= t * apq;
        A[q][q] += t * apq;
        A[p][q] = A[q][p] = 0.0;
        const int r = 3 - p - q;
        const double arp = A[r][p], arq = A[r][q];
        A[r][p] = A[p][r] = c * arp - sn * arq;
        A[r][q] = A[q][r] = sn * arp + c * arq;
        for (int k = 0; k < 3; ++k) {
          const double qp = Q[k][p], qq = Q[k][q];
          Q[k][p] = c * qp - sn * qq;
          Q[k][q] = sn * qp + c * qq;
        }
      }
  }
  for (int a = 0; a < 3; ++a) values[a] = A[a][a];
}

// Ogden's function of one eigenvalue v of C - I (a squared stretch minus one) and its two
// derivatives: sum_p mu_p / a_p ((1 + v)^(a_p / 2) - 1), below the floor its second-order Taylor
// expansion in the squared stretch (constitutive._ogden_term).
__device__ __forceinline__ void ogden_term(const double* prm, int terms, double v, double& h, double& h1, double& h2) {
  const double floor_sq = prm[2 * terms];
  const double sq = 1.0 + v;
  h = h1 = h2 = 0.0;
  for (int p = 0; p < terms; ++p) {
    const double half = 0.5 * prm[terms + p], scale = prm[p] / prm[terms + p];
    if (sq >= floor_sq) {
      const double e = expm1(half * log1p(v));
      h += scale * e;
      h1 += scale * half * (e + 1.0) / sq;
      h2 += scale * half * (half - 1.0) * (e + 1.0) / (sq * sq);
    } else {
      const double at = pow(floor_sq, half), ex = sq - floor_sq;
      const double slope = half * at / floor_sq, curve = half * (half - 1.0) * at / (floor_sq * floor_sq);
      h += scale * ((at - 1.0) + slope * ex + 0.5 * curve * ex * ex);
      h1 += scale * (slope + curve * ex);
      h2 += scale * curve;
    }
  }
}

struct LawOut {
  double psi, s_vol, lam;  // energy density, lam' (J - alpha), lam'
  double S[6], D[21];
};

// Energy density of a law at F (columns f[c]), and with ``derivs`` its S and D. The strain measures
// are built from F - I as constitutive.strain_measures builds them, without cancellation near rest.
__device__ __forceinline__ void law_eval(const double* law, const LawDims dims, const double f[3][3], double J,
                                         double mu_raw, double lam_raw, const bool derivs, LawOut& o) {
  const int kind = dims.kind;
  const double s = mu_raw * law[1];
  const double lam = lam_raw + mu_raw * law[2];
  const double alpha = 1.0 + mu_raw * law[3] / lam;
  const double origin = law[4];
  const double* prm = law + LAW_HEAD;
  double G[6];  // C - I
  for (int a = 0; a < 3; ++a)
    for (int b = a; b < 3; ++b) {
      double v = 0.0;
      for (int i = 0; i < 3; ++i) v += (f[a][i] - (a == i ? 1.0 : 0.0)) * (f[b][i] - (b == i ? 1.0 : 0.0));
      G[sym6(a, b)] = v + (f[b][a] - (a == b ? 1.0 : 0.0)) + (f[a][b] - (a == b ? 1.0 : 0.0));
    }
  const double i1 = G[0] + G[1] + G[2];
  const double gg = G[0] * G[0] + G[1] * G[1] + G[2] * G[2] + 2.0 * (G[3] * G[3] + G[4] * G[4] + G[5] * G[5]);
  const double i2 = 2.0 * i1 + 0.5 * i1 * i1 - 0.5 * gg;
  double value = 0.0, T[6], K[21];  // f, df/dC, d2f/dC2
  for (int A = 0; A < 6; ++A) T[A] = 0.0;
  for (int A = 0; A < 21; ++A) K[A] = 0.0;
  if (kind == LAW_OGDEN) {
    const int terms = dims.n0;
    double values[3], Q[3][3], h[3], h1[3], h2[3];
    jacobi3(G, values, Q);
    for (int k = 0; k < 3; ++k) {
      ogden_term(prm, terms, values[k], h[k], h1[k], h2[k]);
      value += h[k];
    }
    if (derivs) {
      // Daleckii-Krein: the divided differences of h', and h'' where two eigenvalues meet
      // (the switch of constitutive._divided_differences).
      const double top = fmax(fabs(values[0]), fmax(fabs(values[1]), fabs(values[2])));
      const double close = 6.0554544523933395e-06 * (1.0 + top);  // eps^(1/3)
      for (int k = 0; k < 3; ++k) {
        double m[6];
        for (int a = 0; a < 3; ++a)
          for (int b = a; b < 3; ++b) m[sym6(a, b)] = Q[a][k] * Q[b][k];
        for (int A = 0; A < 6; ++A) {
          T[A] += h1[k] * m[A];
          for (int B = A; B < 6; ++B) K[tri21(A, B)] += h2[k] * m[A] * m[B];
        }
      }
      for (int k = 0; k < 2; ++k)
        for (int l = k + 1; l < 3; ++l) {
          const double delta = values[k] - values[l];
          double dd;
          if (fabs(delta) <= close) {
            double u0, u1;
            ogden_term(prm, terms, 0.5 * (values[k] + values[l]), u0, u1, dd);
          } else {
            dd = (h1[k] - h1[l]) / delta;
          }
          double m[6];
          for (int a = 0; a < 3; ++a)
            for (int b = a; b < 3; ++b) m[sym6(a, b)] = 0.5 * (Q[a][k] * Q[b][l] + Q[a][l] * Q[b][k]);
          for (int A = 0; A < 6; ++A)
            for (int B = A; B < 6; ++B) K[tri21(A, B)] += 2.0 * dd * m[A] * m[B];
        }
    }
  } else {
    // f = g(i1, i2) and its partial derivatives
    double g = 0.0, g1 = 0.0, g2 = 0.0, g11 = 0.0, g12 = 0.0, g22 = 0.0;
    if (kind == LAW_POLYNOMIAL) {
      const int rows = dims.n0, columns = dims.n1;
      double xp = 1.0, xm1 = 0.0, xm2 = 0.0;  // i1^p, i1^(p-1), i1^(p-2)
      for (int p = 0; p < rows; ++p) {
        const double a0 = xp, a1 = p * xm1, a2 = (double)(p * (p - 1)) * xm2;
        double yq = 1.0, ym1 = 0.0, ym2 = 0.0;
        for (int q = 0; q < columns; ++q) {
          const double c = prm[p * columns + q];
          const double b0 = yq, b1 = q * ym1, b2 = (double)(q * (q - 1)) * ym2;
          g += c * a0 * b0;
          g1 += c * a1 * b0;
          g2 += c * a0 * b1;
          g11 += c * a2 * b0;
          g12 += c * a1 * b1;
          g22 += c * a0 * b2;
          ym2 = ym1; ym1 = yq; yq *= i2;
        }
        xm2 = xm1; xm1 = xp; xp *= i1;
      }
    } else if (kind == LAW_GENT) {
      const double limit = prm[0], fraction = prm[1];
      const double start = fraction * limit;
      if (i1 <= start) {
        const double room = 1.0 - i1 / limit;
        g = -0.5 * limit * log1p(-i1 / limit);
        g1 = 0.5 / room;
        g11 = 0.5 / (limit * room * room);
      } else {
        const double excess = i1 - start, slope = 0.5 / (1.0 - fraction);
        const double curve = 0.5 / (limit * (1.0 - fraction) * (1.0 - fraction));
        g = -0.5 * limit * log1p(-fraction) + slope * excess + 0.5 * curve * excess * excess;
        g1 = slope + curve * excess;
        g11 = curve;
      }
    } else {  // LAW_SVK: tr(E^2) = gg / 4 = i1^2 / 4 + i1 - i2 / 2, the energy from the first form
      g = 0.25 * gg;
      g1 = 1.0 + 0.5 * i1;
      g2 = -0.5;
      g11 = 0.5;
    }
    value = g;
    if (derivs) {
      // dI1/dC = I, dI2/dC = B = I1 I - C = (i1 + 2) I - G, d2I2/dC2 = I x I - Isym
      double B[6];
      for (int A = 0; A < 6; ++A) B[A] = (A < 3 ? i1 + 2.0 : 0.0) - G[A];
      for (int A = 0; A < 6; ++A) {
        const double dA = A < 3 ? 1.0 : 0.0;
        T[A] = g1 * dA + g2 * B[A];
        for (int C = A; C < 6; ++C) {
          const double dC = C < 3 ? 1.0 : 0.0;
          const double isym = A == C ? (A < 3 ? 1.0 : 0.5) : 0.0;
          K[tri21(A, C)] = g11 * dA * dC + g12 * (dA * B[C] + B[A] * dC) + g22 * B[A] * B[C] + g2 * (dA * dC - isym);
        }
      }
    }
  }
  // the origin term, -c log((I1 + 1) / 4)
  value -= origin * log1p(i1 / 4.0);
  o.psi = s * value + 0.5 * lam * (J - 1.0) * (J + 1.0 - 2.0 * alpha);
  o.s_vol = lam * (J - alpha);
  o.lam = lam;
  if (derivs) {
    const double r = 1.0 / (4.0 + i1);
    for (int A = 0; A < 3; ++A) {
      T[A] -= origin * r;
      for (int C = A; C < 3; ++C) K[tri21(A, C)] += origin * r * r;
    }
    for (int A = 0; A < 6; ++A) o.S[A] = 2.0 * s * T[A];
    for (int A = 0; A < 21; ++A) o.D[A] = 4.0 * s * K[A];
  }
}

// A law's energy of one tet.
__device__ __forceinline__ double law_energy(const double* x, const double* rest, const int* t, double mu_raw,
                                             double lam_raw, const double* law, const LawDims dims) {
  TetFrame fr;
  tet_frame(x, rest, t, fr);
  LawOut o;
  law_eval(law, dims, fr.f, fr.J, mu_raw, lam_raw, false, o);
  return fr.vol * o.psi;
}

// A law's per-tet state (LAW_STATE doubles at ``st``); returns the tet's energy.
__device__ __forceinline__ double law_store(const double* x, const double* rest, const int* t, double mu_raw,
                                            double lam_raw, const double* law, const LawDims dims, double* st) {
  TetFrame fr;
  tet_frame(x, rest, t, fr);
  LawOut o;
  law_eval(law, dims, fr.f, fr.J, mu_raw, lam_raw, true, o);
  for (int c = 0; c < 3; ++c)
    for (int i = 0; i < 3; ++i) {
      st[3 * c + i] = fr.f[c][i];
      st[9 + 3 * c + i] = fr.cof[c][i];
    }
  for (int v = 0; v < 4; ++v)
    for (int c = 0; c < 3; ++c) st[18 + 3 * v + c] = fr.w[v][c];
  st[30] = fr.vol; st[31] = o.s_vol; st[32] = o.lam;
  for (int A = 0; A < 6; ++A) st[33 + A] = o.S[A];
  for (int A = 0; A < 21; ++A) st[39 + A] = o.D[A];
  return fr.vol * o.psi;
}

// Row (vertex u, component i) of a tet's gradient and, with ``blocks``, of its Hessian, from the
// stored state: *gradient is the gradient entry over the rest volume, and q[b][j] the row before
// its contraction with the other vertex's weights, block[u][v][i][j] = vol sum_b w[v][b] q[b][j].
__device__ __forceinline__ void law_row(const double* st, int u, int i, const bool blocks, double* gradient, double* q) {
  const double* f = st;
  const double* cof = st + 9;
  const double* W = st + 18 + 3 * u;
  const double* S = st + 33;
  const double* D = st + 39;
  const double s_vol = st[31], lam = st[32];
  const double wc = W[0] * cof[0 + i] + W[1] * cof[3 + i] + W[2] * cof[6 + i];
  double Sw[3];
  for (int d = 0; d < 3; ++d) Sw[d] = S[sym6(d, 0)] * W[0] + S[sym6(d, 1)] * W[1] + S[sym6(d, 2)] * W[2];
  *gradient = f[0 + i] * Sw[0] + f[3 + i] * Sw[1] + f[6 + i] * Sw[2] + s_vol * wc;
  if (!blocks) return;
  // E = sym(F^T dF) for dF = e_i w_u^T, then M = D : E
  double E[6], M[6];
  for (int a = 0; a < 3; ++a)
    for (int b = a; b < 3; ++b) E[sym6(a, b)] = 0.5 * (W[a] * f[3 * b + i] + W[b] * f[3 * a + i]);
  for (int A = 0; A < 6; ++A) {
    double v = 0.0;
    for (int B = 0; B < 6; ++B) v += D[tri21(A, B)] * E[B] * (B < 3 ? 1.0 : 2.0);
    M[A] = v;
  }
  for (int b = 0; b < 3; ++b)
    for (int j = 0; j < 3; ++j) {
      double v = lam * wc * cof[3 * b + j] + M[sym6(b, 0)] * f[0 + j] + M[sym6(b, 1)] * f[3 + j] + M[sym6(b, 2)] * f[6 + j];
      if (i == j) {
        v += Sw[b];
      } else {
        // skew(F_c)[i][j] = -eps_ijk F_c[k], from blocks (a, b), a != b, c = 3 - a - b
        const int k = 3 - i - j;
        const double eps = ((j - i + 3) % 3 == 1) ? 1.0 : -1.0;
        for (int a = 0; a < 3; ++a) {
          if (a == b) continue;
          const int c = 3 - a - b;
          const double sign = ((b - a + 3) % 3 == 1) ? -s_vol : s_vol;
          v += W[a] * sign * (-eps * f[3 * c + k]);
        }
      }
      q[3 * b + j] = v;
    }
}

// Energy, and optionally the gradient, without the blocks: one thread per tet. Stable Neo-Hookean
// only (the megakernel does not use it; it serves stand-alone measurements).
__global__ void elastic_energy_kernel(const double* x, const double* rest, const int* tets, const double* mu_in,
                                      const double* lam_in, int nt, double* grad, double* energy,
                                      int batch = 1, long long xstride = 0) {
  // ``batch`` > 1 (iteration 129, the line search's trial positions in one launch): thread (k, e)
  // reads positions k of ``x`` (K, V, 3) and writes energy[k * nt + e]; no gradient then.
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)batch * nt) return;
  const int e = (int)(idx % nt);
  x += (idx / nt) * xstride;
  energy += (idx / nt) * nt;
  const int* t = tets + 4 * e;
  TetState o;
  tet_state(x, rest, t, mu_in[e], lam_in[e], o);
  energy[e] = o.energy;
  if (!grad) return;
  for (int v = 0; v < 4; ++v)
    for (int i = 0; i < 3; ++i) {
      double gv = 0.0;
      for (int c = 0; c < 3; ++c) gv += o.w[v][c] * (o.s_dev * o.f[c][i] + o.s_vol * o.cof[c][i]);
      gv *= o.vol;
      if (gv != 0.0) atomicAdd(grad + 3 * t[v] + i, gv);
    }
}

// Two phases in blocks of 128 threads and 32 tets. First one thread per tet (the first warp) builds
// the per-tet state into shared memory; then the 384 rows (tet, u, i) of the 12x12 blocks are
// dealt over all 128 threads, three each, a row also scattering its gradient component. A row is
// formed straight from F and cof(F), without the 9x9 dpsi/dF2:
//   q[b][j] = sum_a w[u][a] d2psi[a][b][i][j]
//           = w[u][b] delta_ij s_dev + s_ff (w_u . F_i) F[b][j] + lam' (w_u . cof_i) cof[b][j]
//             + sum_{a != b} w[u][a] sign_ab skew(F_c)[i][j],   c the third column
// History: one thread per tet held 81 + 12 doubles in registers
// and spilled; 16 threads per tet with one busy lane ran the state at a sixteenth of the density
// (2.4 of 3.2 ms on the 64K drop, against 0.13 ms for the same state at one thread per tet).
#define TPB 128
#define PER_BLOCK 32
#define ROWS (12 * PER_BLOCK)

__global__ void elastic_kernel(const double* x, const double* rest, const int* tets, const double* mu_in,
                               const double* lam_in, const double* freem, int nt, double* grad, double* blocks,
                               double* energy, int skip) {
  // per tet: f[c][i] at 3c+i (0..8), cof (9..17), w[v][c] at 18+3v+c, vol, s_dev, s_vol, s_ff, lam'
  __shared__ double sst[PER_BLOCK][35];
  const int base = blockIdx.x * PER_BLOCK;
  if (threadIdx.x < PER_BLOCK && base + (int)threadIdx.x < nt && !(skip & 2)) {
    const int e = base + threadIdx.x;
    TetState o;
    tet_state(x, rest, tets + 4 * e, mu_in[e], lam_in[e], o);
    energy[e] = o.energy;
    double* st = sst[threadIdx.x];
    for (int c = 0; c < 3; ++c)
      for (int i = 0; i < 3; ++i) {
        st[3 * c + i] = o.f[c][i];
        st[9 + 3 * c + i] = o.cof[c][i];
      }
    for (int v = 0; v < 4; ++v)
      for (int c = 0; c < 3; ++c) st[18 + 3 * v + c] = o.w[v][c];
    st[30] = o.vol; st[31] = o.s_dev; st[32] = o.s_vol; st[33] = 2.0 * o.mu / (o.ic1 * o.ic1); st[34] = o.lam;
  }
  __syncthreads();
  if (skip & 1) return;
  for (int r = threadIdx.x; r < ROWS; r += TPB) {
    const int local = r / 12, lane = r % 12;
    const int e = base + local;
    if (e >= nt) break;
    const int* t = tets + 4 * e;
    const double* st = sst[local];
    const double* f = st;
    const double* cof = st + 9;
    const double* W = st + 18;
    const double vol = st[30], s_dev = st[31], s_vol = st[32], s_ff = st[33], lam = st[34];
    const int u = lane / 3, i = lane % 3;
    // w_u . F_i and w_u . cof_i (the row's stress direction and its cofactor twin)
    const double wf = W[3 * u + 0] * f[0 + i] + W[3 * u + 1] * f[3 + i] + W[3 * u + 2] * f[6 + i];
    const double wc = W[3 * u + 0] * cof[0 + i] + W[3 * u + 1] * cof[3 + i] + W[3 * u + 2] * cof[6 + i];
    {
      const double gv = vol * (s_dev * wf + s_vol * wc);
      if (gv != 0.0) atomicAdd(grad + 3 * t[u] + i, gv);
    }
    double q[9];
    for (int b = 0; b < 3; ++b)
      for (int j = 0; j < 3; ++j) {
        double v = s_ff * wf * f[3 * b + j] + lam * wc * cof[3 * b + j];
        if (i == j) {
          v += W[3 * u + b] * s_dev;
        } else {
          // skew(F_c)[i][j] = -eps_ijk F_c[k], from blocks (a, b), a != b, c = 3 - a - b
          const int k = 3 - i - j;
          const double eps = ((j - i + 3) % 3 == 1) ? 1.0 : -1.0;
          for (int a = 0; a < 3; ++a) {
            if (a == b) continue;
            const int c = 3 - a - b;
            const double sign = ((b - a + 3) % 3 == 1) ? -s_vol : s_vol;
            v += W[3 * u + a] * sign * (-eps * f[3 * c + k]);
          }
        }
        q[3 * b + j] = v;
      }
    const double mu_i = freem[3 * t[u] + i] * vol;
    double* out = blocks + 144 * (long long)e;
    double acc = 0.0;
    for (int v = 0; v < 4; ++v)
      for (int j = 0; j < 3; ++j) {
        const double sv = W[3 * v + 0] * q[j] + W[3 * v + 1] * q[3 + j] + W[3 * v + 2] * q[6 + j];
        if (skip & 4) acc += mu_i * freem[3 * t[v] + j] * sv;  // measurement: the products without the writes
        else out[((u * 4 + v) * 3 + i) * 3 + j] = mu_i * freem[3 * t[v] + j] * sv;
      }
    if (skip & 4) out[(u * 4 * 3 + i) * 3] = acc;
  }
}

// The same two phases for the other laws: the state is LAW_STATE doubles and a row comes from law_row.
__global__ void elastic_law_kernel(const double* x, const double* rest, const int* tets, const double* mu_in,
                                   const double* lam_in, const double* law, const LawDims dims, const double* freem,
                                   int nt, double* grad, double* blocks, double* energy) {
  __shared__ double sst[PER_BLOCK][LAW_STATE];
  const int base = blockIdx.x * PER_BLOCK;
  if (threadIdx.x < PER_BLOCK && base + (int)threadIdx.x < nt) {
    const int e = base + threadIdx.x;
    energy[e] = law_store(x, rest, tets + 4 * e, mu_in[e], lam_in[e], law, dims, sst[threadIdx.x]);
  }
  __syncthreads();
  for (int r = threadIdx.x; r < ROWS; r += TPB) {
    const int local = r / 12, lane = r % 12;
    const int e = base + local;
    if (e >= nt) break;
    const int* t = tets + 4 * e;
    const double* st = sst[local];
    const double* W = st + 18;
    const double vol = st[30];
    const int u = lane / 3, i = lane % 3;
    double q[9], gv;
    law_row(st, u, i, true, &gv, q);
    gv *= vol;
    if (gv != 0.0) atomicAdd(grad + 3 * t[u] + i, gv);
    const double mu_i = freem[3 * t[u] + i] * vol;
    double* out = blocks + 144 * (long long)e;
    for (int v = 0; v < 4; ++v)
      for (int j = 0; j < 3; ++j) {
        const double sv = W[3 * v + 0] * q[j] + W[3 * v + 1] * q[3 + j] + W[3 * v + 2] * q[6 + j];
        out[((u * 4 + v) * 3 + i) * 3 + j] = mu_i * freem[3 * t[v] + j] * sv;
      }
  }
}

static ffi::Error ElasticImpl(cudaStream_t stream, int32_t law_kind, int32_t law_n0, int32_t law_n1, ffi::Buffer<ffi::F64> x,
                              ffi::Buffer<ffi::F64> rest, ffi::Buffer<ffi::S32> tets, ffi::Buffer<ffi::F64> mu,
                              ffi::Buffer<ffi::F64> lam, ffi::Buffer<ffi::F64> law, ffi::Buffer<ffi::F64> freem,
                              ffi::ResultBuffer<ffi::F64> grad,
                              ffi::ResultBuffer<ffi::F64> blocks, ffi::ResultBuffer<ffi::F64> energy) {
  int nt = (int)(tets.element_count() / 4);
  if (x.element_count() % 3 || tets.element_count() % 4 || rest.element_count() != x.element_count() ||
      freem.element_count() != x.element_count() || grad->element_count() != x.element_count() ||
      (long long)mu.element_count() != nt || (long long)lam.element_count() != nt ||
      (long long)blocks->element_count() != 144LL * nt || (long long)energy->element_count() != nt)
    return ffi::Error::InvalidArgument("elastic: array sizes do not match");
  const long long record = law_record_size(law_kind, law_n0, law_n1);
  if (record < 0) return ffi::Error::InvalidArgument("elastic: unknown law or term counts");
  if (law_kind != 0 && (long long)law.element_count() != record)
    return ffi::Error::InvalidArgument("elastic: the law record's length does not match the law");
  const LawDims dims = {law_kind, law_n0, law_n1};
  cudaMemsetAsync(grad->typed_data(), 0, sizeof(double) * grad->element_count(), stream);
  // Always 0 (a measurement switch of the research code: 1 no rows and no gradient, 2 no per-tet
  // state, 4 block rows computed but not written).
  static const int skip = 0;
  int grid = (nt + PER_BLOCK - 1) / PER_BLOCK;
  if (grid > 0 && law_kind != 0)
    elastic_law_kernel<<<grid, TPB, 0, stream>>>(x.typed_data(), rest.typed_data(), tets.typed_data(),
                                                 mu.typed_data(), lam.typed_data(), law.typed_data(), dims,
                                                 freem.typed_data(), nt, grad->typed_data(), blocks->typed_data(),
                                                 energy->typed_data());
  else if (grid > 0)
    elastic_kernel<<<grid, TPB, 0, stream>>>(x.typed_data(), rest.typed_data(), tets.typed_data(),
                                                 mu.typed_data(), lam.typed_data(), freem.typed_data(), nt,
                                                 grad->typed_data(), blocks->typed_data(), energy->typed_data(), skip);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(Elastic, ElasticImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<int32_t>("law_kind")      // 0: stable Neo-Hookean; else a LAW_*
                                  .Attr<int32_t>("law_n0")        // the law's term counts (LawDims)
                                  .Attr<int32_t>("law_n1")
                                  .Arg<ffi::Buffer<ffi::F64>>()   // x
                                  .Arg<ffi::Buffer<ffi::F64>>()   // rest
                                  .Arg<ffi::Buffer<ffi::S32>>()   // tets
                                  .Arg<ffi::Buffer<ffi::F64>>()   // mu (T,)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // lam (T,)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // law record
                                  .Arg<ffi::Buffer<ffi::F64>>()   // free mask
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(), NEWTON_MK_TRAITS);

static ffi::Error ElasticEnergyImpl(cudaStream_t stream, bool with_gradient, ffi::Buffer<ffi::F64> x,
                                    ffi::Buffer<ffi::F64> rest, ffi::Buffer<ffi::S32> tets, ffi::Buffer<ffi::F64> mu,
                                    ffi::Buffer<ffi::F64> lam, ffi::ResultBuffer<ffi::F64> grad,
                                    ffi::ResultBuffer<ffi::F64> energy) {
  int nt = (int)(tets.element_count() / 4);
  // Batched over a leading axis of ``x`` (jax.vmap with vmap_method="expand_dims": the other
  // arguments keep one copy); the batch is read off the sizes.
  long long nv3 = (long long)rest.element_count();
  int batch = nv3 > 0 ? (int)(x.element_count() / nv3) : 1;
  if (batch < 1 || (long long)batch * nv3 != (long long)x.element_count() ||
      (nt > 0 && (long long)batch * nt != (long long)energy->element_count()))
    return ffi::Error::InvalidArgument("elastic energy: batch sizes do not match");
  if (tets.element_count() % 4 || (long long)mu.element_count() != nt || (long long)lam.element_count() != nt ||
      (with_gradient && grad->element_count() != x.element_count()))
    return ffi::Error::InvalidArgument("elastic energy: array sizes do not match");
  if (with_gradient && batch != 1) return ffi::Error::InvalidArgument("elastic energy: no batched gradient");
  if (with_gradient) cudaMemsetAsync(grad->typed_data(), 0, sizeof(double) * grad->element_count(), stream);
  const int threads = 128;
  int grid = (int)(((long long)batch * nt + threads - 1) / threads);
  if (grid > 0)
    elastic_energy_kernel<<<grid, threads, 0, stream>>>(x.typed_data(), rest.typed_data(), tets.typed_data(),
                                                        mu.typed_data(), lam.typed_data(), nt,
                                                        with_gradient ? grad->typed_data() : nullptr,
                                                        energy->typed_data(), batch, nv3);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// ``with_gradient`` false leaves the gradient result untouched (a one-element dummy).
XLA_FFI_DEFINE_HANDLER_SYMBOL(ElasticEnergy, ElasticEnergyImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<bool>("with_gradient")
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(), NEWTON_MK_TRAITS);
