// The trilinear SDF basis on the GPU (research programme, stage 1): energy, gradient and the
// assembled 3x3 block-sparse projected Hessian of one implicit-Euler step, its block-Jacobi
// inverse, the masked block-sparse product, and block-Jacobi PCG in one cooperative kernel.
//
// The model is implicit.model.QuadratureModel with its points grouped by element: an element is a
// (cell, material piece) with 8 distinct nodes; every quadrature point and every contact sample
// belongs to one element. The Hessian's pattern is the union of the elements' 8x8 node blocks, fixed
// when the model is built; ``slots[e][8a+b]`` is the block of (node a, node b) of element e. A contact
// sample's 8x8 block has the pattern of its element, so contact adds no pattern (stage 2).
//
// Per point (implicit/newton.py, Problem):
//   G_q = w W(F) - wm g.u_q + wm/(2 dt^2) |u_q - u~_q|^2,   F = I + sum_k u_k (x) dB_k,  u_q = sum_k B_k u_k
//   W = stable Neo-Hookean (materials.stable_neo_hookean_energy_density):
//     mu' = 4/3 mu, lam' = lam + 5/6 mu, alpha = 1 + 3/4 mu'/lam'
//     W = mu'/2 [(Ic - 3) - log1p((Ic - 3)/4)] + lam'/2 (J - 1)(J + 1 - 2 alpha)
//   P = mu' (1 - 1/(Ic+1)) F + lam' (J - alpha) cof F
//   C = d2W/dF2 = mu' [(1 - 1/(Ic+1)) I9 + 2/(Ic+1)^2 vec F vec F^T] + lam' [vec cof vec cof^T + (J - alpha) d2J]
//   d2J[(ij),(kl)] = eps_ikp eps_jlq F_pq;  index 3i+j for dF_ij (row-major F, as jax.hessian of W(F))
// C is clamped to PSD as model.project_psd does (eigh, eigenvalues max(., 0)): a matrix whose LDL^T
// has positive pivots is returned as is (its projection), the others go through cyclic Jacobi.
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace cg = cooperative_groups;

#define CHUNK 32  // points per pass of an element block (one warp)

__device__ __forceinline__ int eps3(int i, int j, int k) {
  if (i == j || j == k || i == k) return 0;
  return ((j - i + 3) % 3 == 1) ? 1 : -1;  // (0,1,2) cyclic -> +1
}

// Clamp the eigenvalues of the symmetric 9x9 ``c`` (row-major) at zero, in place.
// True when the symmetric 9x9 ``c`` has an LDL^T with positive pivots (fully unrolled: registers only).
// The test is on c + shift I with shift = 1e-12 x mean diagonal: a PSD matrix whose smallest eigenvalues are zero up to
// round-off (stable Neo-Hookean at rest has exact zero eigenvalues: its rotation modes) passes, so the projection
// differs from eigh's by at most the shift; truly indefinite matrices go to Jacobi.
__device__ __forceinline__ bool positive_definite9(const double* c) {
  double L[45];  // lower triangle, row i at i(i+1)/2
  double low = 1.0;
  double shift = 0.0;
#pragma unroll
  for (int i = 0; i < 9; ++i) shift += c[10 * i];
  shift *= 1e-12 / 9.0;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
#pragma unroll
    for (int j = 0; j <= i; ++j) {
      double s = c[9 * i + j] + (i == j ? shift : 0.0);
#pragma unroll
      for (int k = 0; k < j; ++k) s -= L[i * (i + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
      if (i == j) {
        low = fmin(low, s);
        L[i * (i + 1) / 2 + i] = sqrt(fmax(s, 1e-300));
      } else {
        L[i * (i + 1) / 2 + j] = s / L[j * (j + 1) / 2 + j];
      }
    }
  }
  return low > 0.0;
}

__device__ __noinline__ void jacobi_psd9(double* c);

__device__ __forceinline__ void project_psd9(double* c) {
  if (!positive_definite9(c)) jacobi_psd9(c);
}

// Cyclic Jacobi: the eigenvalues of ``c`` clamped at zero (the rare indefinite points).
__device__ __noinline__ void jacobi_psd9(double* c) {
  double a[81], v[81];
  for (int i = 0; i < 81; ++i) { a[i] = c[i]; v[i] = (i % 10 == 0) ? 1.0 : 0.0; }
  double norm = 0.0;
  for (int i = 0; i < 81; ++i) norm += a[i] * a[i];
  for (int sweep = 0; sweep < 30; ++sweep) {
    double off = 0.0;
    for (int p = 0; p < 9; ++p)
      for (int q = p + 1; q < 9; ++q) off += a[9 * p + q] * a[9 * p + q];
    if (off <= 1e-30 * norm) break;
    for (int p = 0; p < 9; ++p)
      for (int q = p + 1; q < 9; ++q) {
        double apq = a[9 * p + q];
        if (apq == 0.0) continue;
        double theta = (a[9 * q + q] - a[9 * p + p]) / (2.0 * apq);
        double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        double cs = 1.0 / sqrt(t * t + 1.0), sn = t * cs;
        for (int k = 0; k < 9; ++k) {  // columns p, q
          double akp = a[9 * k + p], akq = a[9 * k + q];
          a[9 * k + p] = cs * akp - sn * akq;
          a[9 * k + q] = sn * akp + cs * akq;
        }
        for (int k = 0; k < 9; ++k) {  // rows p, q
          double apk = a[9 * p + k], aqk = a[9 * q + k];
          a[9 * p + k] = cs * apk - sn * aqk;
          a[9 * q + k] = sn * apk + cs * aqk;
        }
        for (int k = 0; k < 9; ++k) {
          double vkp = v[9 * k + p], vkq = v[9 * k + q];
          v[9 * k + p] = cs * vkp - sn * vkq;
          v[9 * k + q] = sn * vkp + cs * vkq;
        }
      }
  }
  for (int i = 0; i < 9; ++i)
    for (int j = 0; j < 9; ++j) {
      double s = 0.0;
      for (int k = 0; k < 9; ++k) {
        double lk = a[9 * k + k];
        if (lk > 0.0) s += v[9 * i + k] * lk * v[9 * j + k];
      }
      c[9 * i + j] = s;
    }
}

struct Params {
  double mu, lam, inv_dt2, g[3];
};

// Symmetric 3x3 eigen-decomposition by cyclic Jacobi, fully unrolled (registers): a -> diagonal, a = v diag v^T.
__device__ __forceinline__ void eig3(double a[3][3], double v[3][3]) {
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j) v[i][j] = (i == j) ? 1.0 : 0.0;
#pragma unroll
  for (int sweep = 0; sweep < 6; ++sweep) {
#pragma unroll
    for (int pq = 0; pq < 3; ++pq) {
      const int p = pq == 2 ? 1 : 0, q = pq == 0 ? 1 : 2;
      const double apq = a[p][q];
      if (fabs(apq) > 1e-300) {
        const double theta = (a[q][q] - a[p][p]) / (2.0 * apq);
        const double tt = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        const double cs = 1.0 / sqrt(tt * tt + 1.0), sn = tt * cs;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = cs * akp - sn * akq;
          a[k][q] = sn * akp + cs * akq;
        }
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const double apk = a[p][k], aqk = a[q][k];
          a[p][k] = cs * apk - sn * aqk;
          a[q][k] = sn * apk + cs * aqk;
        }
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = cs * vkp - sn * vkq;
          v[k][q] = sn * vkp + cs * vkq;
        }
      }
    }
  }
}

__device__ __forceinline__ double quad9(const double* C, const double* x) {
  double s = 0.0;
#pragma unroll
  for (int a = 0; a < 9; ++a) {
    double r = 0.0;
#pragma unroll
    for (int b = 0; b < 9; ++b) r += C[9 * a + b] * x[b];
    s += x[a] * r;
  }
  return s;
}

__device__ __forceinline__ double bilin9(const double* C, const double* x, const double* y) {
  double s = 0.0;
#pragma unroll
  for (int a = 0; a < 9; ++a) {
    double r = 0.0;
#pragma unroll
    for (int b = 0; b < 9; ++b) r += C[9 * a + b] * y[b];
    s += x[a] * r;
  }
  return s;
}

// Projection of the stable Neo-Hookean Hessian C (row-major vec of F) onto the PSD cone, analytically.
// With F = U diag(s) V^T (U, V orthogonal), C's eigenvectors are known (Smith et al. 2018): in the frame, the twist
// and flip pairs (E_ij -/+ E_ji)/sqrt2, i < j, and the 3-dimensional span of the E_ii, within which C acts as a 3x3
// block. Each eigenvalue is read off as a Rayleigh quotient (no sign conventions), the block is diagonalised, and
// every negative eigenpair is removed: C <- C - lambda q q^T. Exact up to round-off for this law only.
__device__ __forceinline__ void project_snh(double* C, const double F[9]) {
  double A[3][3], V[3][3];
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j) A[i][j] = F[i] * F[j] + F[3 + i] * F[3 + j] + F[6 + i] * F[6 + j];  // F^T F
  eig3(A, V);
  // order the singular directions by decreasing s^2
  double l0 = A[0][0], l1 = A[1][1], l2 = A[2][2];
  int o0 = 0, o1 = 1, o2 = 2;
  if (l0 < l1) { double tl = l0; l0 = l1; l1 = tl; int to = o0; o0 = o1; o1 = to; }
  if (l1 < l2) { double tl = l1; l1 = l2; l2 = tl; int to = o1; o1 = o2; o2 = to; }
  if (l0 < l1) { double tl = l0; l0 = l1; l1 = tl; int to = o0; o0 = o1; o1 = to; }
  double v[3][3];  // v[k][c]: column c
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    v[k][0] = V[k][o0]; v[k][1] = V[k][o1]; v[k][2] = V[k][o2];
  }
  double u[3][3];
  // u0 = F v0 / |F v0|; u1 = Gram-Schmidt of F v1 (or any unit vector orthogonal to u0); u2 = u0 x u1
  double fv[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) fv[i] = F[3 * i] * v[0][0] + F[3 * i + 1] * v[1][0] + F[3 * i + 2] * v[2][0];
  double nrm = sqrt(fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2]);
  if (nrm > 1e-300) {
#pragma unroll
    for (int i = 0; i < 3; ++i) u[i][0] = fv[i] / nrm;
  } else {
#pragma unroll
    for (int i = 0; i < 3; ++i) u[i][0] = v[i][0];
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) fv[i] = F[3 * i] * v[0][1] + F[3 * i + 1] * v[1][1] + F[3 * i + 2] * v[2][1];
  double dot = fv[0] * u[0][0] + fv[1] * u[1][0] + fv[2] * u[2][0];
#pragma unroll
  for (int i = 0; i < 3; ++i) fv[i] -= dot * u[i][0];
  nrm = sqrt(fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2]);
  if (!(nrm > 1e-12 * sqrt(l0))) {  // s1 ~ 0: any unit vector orthogonal to u0
    const int k = (fabs(u[0][0]) < 0.6) ? 0 : 1;
    fv[0] = (k == 0) ? 1.0 : 0.0; fv[1] = (k == 1) ? 1.0 : 0.0; fv[2] = 0.0;
    dot = fv[0] * u[0][0] + fv[1] * u[1][0];
#pragma unroll
    for (int i = 0; i < 3; ++i) fv[i] -= dot * u[i][0];
    nrm = sqrt(fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2]);
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) u[i][1] = fv[i] / nrm;
  u[0][2] = u[1][0] * u[2][1] - u[2][0] * u[1][1];
  u[1][2] = u[2][0] * u[0][1] - u[0][0] * u[2][1];
  u[2][2] = u[0][0] * u[1][1] - u[1][0] * u[0][1];
  // twist and flip pairs
#pragma unroll
  for (int pr = 0; pr < 3; ++pr) {
    const int i = pr == 2 ? 1 : 0, j = pr == 0 ? 1 : 2;
#pragma unroll
    for (int sgn = 0; sgn < 2; ++sgn) {
      const double s = sgn ? -1.0 : 1.0;
      double x[9];
#pragma unroll
      for (int a = 0; a < 3; ++a)
#pragma unroll
        for (int b = 0; b < 3; ++b) x[3 * a + b] = 0.70710678118654752440 * (u[a][i] * v[b][j] + s * u[a][j] * v[b][i]);
      const double lam = quad9(C, x);
      if (lam < 0.0) {
#pragma unroll
        for (int a = 0; a < 9; ++a)
#pragma unroll
          for (int b = 0; b < 9; ++b) C[9 * a + b] -= lam * x[a] * x[b];
      }
    }
  }
  // scaling block
  double D[3][9];
#pragma unroll
  for (int c = 0; c < 3; ++c)
#pragma unroll
    for (int a = 0; a < 3; ++a)
#pragma unroll
      for (int b = 0; b < 3; ++b) D[c][3 * a + b] = u[a][c] * v[b][c];
  double S[3][3], W[3][3];
#pragma unroll
  for (int c = 0; c < 3; ++c)
#pragma unroll
    for (int d = c; d < 3; ++d) {
      S[c][d] = bilin9(C, D[c], D[d]);
      S[d][c] = S[c][d];
    }
  eig3(S, W);
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const double lam = S[k][k];
    if (lam < 0.0) {
      double x[9];
#pragma unroll
      for (int a = 0; a < 9; ++a) x[a] = W[0][k] * D[0][a] + W[1][k] * D[1][a] + W[2][k] * D[2][a];
#pragma unroll
      for (int a = 0; a < 9; ++a)
#pragma unroll
        for (int b = 0; b < 9; ++b) C[9 * a + b] -= lam * x[a] * x[b];
    }
  }
}

__device__ __forceinline__ int tri45(int a, int b) {  // upper-triangle index of (a, b), a <= b
  return a * 9 - a * (a - 1) / 2 + (b - a);
}

// One thread per (sorted) point: the weighted, PSD-projected 9x9 C, upper triangle at Cs[k * Q + q].
__global__ void __launch_bounds__(128) point_kernel(const double* prm, int flags, const double* u, const int* enodes,
                                                    const int* pelem, const double* dB, const double* w, long long nq,
                                                    double* Cs) {
  const long long q = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (q >= nq) return;
  const Params P{prm[0], prm[1], prm[2], {prm[3], prm[4], prm[5]}};
  const int e = pelem[q];
  double F[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) F[i] = (i % 4 == 0) ? 1.0 : 0.0;
  for (int k = 0; k < 8; ++k) {
    const int node = enodes[8 * e + k];
    const double u0 = u[3 * node], u1 = u[3 * node + 1], u2 = u[3 * node + 2];
    const double d0 = dB[24 * q + 3 * k], d1 = dB[24 * q + 3 * k + 1], d2 = dB[24 * q + 3 * k + 2];
    F[0] += u0 * d0; F[1] += u0 * d1; F[2] += u0 * d2;
    F[3] += u1 * d0; F[4] += u1 * d1; F[5] += u1 * d2;
    F[6] += u2 * d0; F[7] += u2 * d1; F[8] += u2 * d2;
  }
  const double mu = (4.0 / 3.0) * P.mu;
  const double lam = P.lam + (5.0 / 6.0) * P.mu;
  const double alpha = 1.0 + 0.75 * mu / lam;
  double ic3 = 0.0;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const double d = (i % 4 == 0) ? 1.0 : 0.0;
    ic3 += (F[i] - d) * (F[i] + d);
  }
  double cof[9];
  cof[0] = F[4] * F[8] - F[5] * F[7];
  cof[1] = F[5] * F[6] - F[3] * F[8];
  cof[2] = F[3] * F[7] - F[4] * F[6];
  cof[3] = F[2] * F[7] - F[1] * F[8];
  cof[4] = F[0] * F[8] - F[2] * F[6];
  cof[5] = F[1] * F[6] - F[0] * F[7];
  cof[6] = F[1] * F[5] - F[2] * F[4];
  cof[7] = F[2] * F[3] - F[0] * F[5];
  cof[8] = F[0] * F[4] - F[1] * F[3];
  const double J = F[0] * cof[0] + F[1] * cof[1] + F[2] * cof[2];
  const double ic1 = ic3 + 4.0;
  const double s_dev = mu * (1.0 - 1.0 / ic1), s_vol = lam * (J - alpha), s_ff = 2.0 * mu / (ic1 * ic1);
  double C[81];
#pragma unroll
  for (int a = 0; a < 9; ++a)
#pragma unroll
    for (int bb = 0; bb < 9; ++bb)
      C[9 * a + bb] = s_ff * F[a] * F[bb] + lam * cof[a] * cof[bb] + (a == bb ? s_dev : 0.0);
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
      for (int k = 0; k < 3; ++k)
#pragma unroll
        for (int l = 0; l < 3; ++l) {
          if (i == k || j == l) continue;
          const int p = 3 - i - k, qq = 3 - j - l;
          C[9 * (3 * i + j) + 3 * k + l] += s_vol * eps3(i, k, p) * eps3(j, l, qq) * F[3 * p + qq];
        }
  if (flags & 16) {  // reference path: generic Jacobi on the 9x9 (test of the analytic projection)
    double tmp[81];
#pragma unroll
    for (int k = 0; k < 81; ++k) tmp[k] = C[k];
    project_psd9(tmp);
#pragma unroll
    for (int k = 0; k < 81; ++k) C[k] = tmp[k];
  } else if (!(flags & 4)) {
    project_snh(C, F);
  }
  const double wq = w[q];
#pragma unroll
  for (int a = 0; a < 9; ++a)
#pragma unroll
    for (int bb = a; bb < 9; ++bb) Cs[(long long)tri45(a, bb) * nq + q] = wq * C[9 * a + bb];
}

// One block of ATHREADS threads per element, CHUNK points per pass.
//   phase A (warp 0): one point per thread -> weighted projected C, w P, B, dB, mass terms in shared memory;
//   phase B: thread t < 324 owns entry (i, m) = (t % 9) / 3, t % 3 of node pair p = t / 9 (a <= b, 36 pairs) and sums
//            the chunk's points; threads 324..347 own the gradient entries (node, component).
// The symmetric partner (b, a) gets the transposed entry.
#define ATHREADS 352
__constant__ int c_pair_a[36] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6, 7};
__constant__ int c_pair_b[36] = {0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 4, 5, 6, 7, 5, 6, 7, 6, 7, 7};

__global__ void __launch_bounds__(ATHREADS) assemble_kernel(const double* prm, int flags, const double* u, const double* ut,
                                const int* enodes, const int* pofs, const double* B, const double* dB, const double* w,
                                const double* wm, const int* slots, int ne, double* energy, double* grad,
                                double* vals, const double* Cs, long long nq) {
  const int e = blockIdx.x;
  if (e >= ne) return;
  const Params P{prm[0], prm[1], prm[2], {prm[3], prm[4], prm[5]}};
  const int t = threadIdx.x;
  __shared__ int sn[8];
  __shared__ double su[24], sut[24];
  __shared__ double sC[CHUNK][81];
  __shared__ double sP[CHUNK][9];
  __shared__ double sdB[CHUNK][24];
  __shared__ double sB[CHUNK][8];
  __shared__ double sdu[CHUNK][3];
  __shared__ double swm[CHUNK];
  if (t < 8) sn[t] = enodes[8 * e + t];
  __syncthreads();
  if (t < 24) {
    su[t] = u[3 * sn[t / 3] + t % 3];
    sut[t] = ut[3 * sn[t / 3] + t % 3];
  }
  __syncthreads();
  const double mu = (4.0 / 3.0) * P.mu;
  const double lam = P.lam + (5.0 / 6.0) * P.mu;
  const double alpha = 1.0 + 0.75 * mu / lam;
  const bool want_grad = flags & 1, want_blocks = flags & 2;
  double en = 0.0;
  double acc = 0.0;  // phase B: the thread's Hessian entry or gradient entry
  const int pi = t / 9, im = t % 9, ii = im / 3, mm = im % 3;
  const int pa = pi < 36 ? c_pair_a[pi] : 0, pb = pi < 36 ? c_pair_b[pi] : 0;
  const int gnode = (t - 324) / 3, gcomp = (t - 324) % 3;
  const int p0 = pofs[e], p1 = pofs[e + 1];
  for (int c0 = p0; c0 < p1; c0 += CHUNK) {
    const int cnt = min(CHUNK, p1 - c0);
    if (t < cnt) {
      const long long q = c0 + t;
      double b[8], db[24];
      for (int k = 0; k < 8; ++k) b[k] = B[8 * q + k];
      for (int k = 0; k < 24; ++k) db[k] = dB[24 * q + k];
      double F[9], uq[3] = {0, 0, 0}, utq[3] = {0, 0, 0};
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          double s = (i == j) ? 1.0 : 0.0;
          for (int k = 0; k < 8; ++k) s += su[3 * k + i] * db[3 * k + j];
          F[3 * i + j] = s;
        }
      for (int k = 0; k < 8; ++k)
        for (int i = 0; i < 3; ++i) {
          uq[i] += b[k] * su[3 * k + i];
          utq[i] += b[k] * sut[3 * k + i];
        }
      double ic3 = 0.0;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          double d = (i == j) ? 1.0 : 0.0;
          ic3 += (F[3 * i + j] - d) * (F[3 * i + j] + d);
        }
      double cof[9];
      cof[0] = F[4] * F[8] - F[5] * F[7];
      cof[1] = F[5] * F[6] - F[3] * F[8];
      cof[2] = F[3] * F[7] - F[4] * F[6];
      cof[3] = F[2] * F[7] - F[1] * F[8];
      cof[4] = F[0] * F[8] - F[2] * F[6];
      cof[5] = F[1] * F[6] - F[0] * F[7];
      cof[6] = F[1] * F[5] - F[2] * F[4];
      cof[7] = F[2] * F[3] - F[0] * F[5];
      cof[8] = F[0] * F[4] - F[1] * F[3];
      const double J = F[0] * cof[0] + F[1] * cof[1] + F[2] * cof[2];
      const double wq = w[q], wmq = wm[q];
      const double psi = 0.5 * mu * (ic3 - log1p(ic3 / 4.0)) + 0.5 * lam * (J - 1.0) * (J + 1.0 - 2.0 * alpha);
      double du[3], gu = 0.0, dd = 0.0;
      for (int i = 0; i < 3; ++i) {
        du[i] = uq[i] - utq[i];
        gu += P.g[i] * uq[i];
        dd += du[i] * du[i];
      }
      en += wq * psi - wmq * gu + 0.5 * P.inv_dt2 * wmq * dd;
      const double ic1 = ic3 + 4.0;
      const double s_dev = mu * (1.0 - 1.0 / ic1), s_vol = lam * (J - alpha);
      for (int i = 0; i < 9; ++i) sP[t][i] = wq * (s_dev * F[i] + s_vol * cof[i]);
      for (int k = 0; k < 24; ++k) sdB[t][k] = db[k];
      for (int k = 0; k < 8; ++k) sB[t][k] = b[k];
      for (int i = 0; i < 3; ++i) sdu[t][i] = wmq * (P.inv_dt2 * du[i] - P.g[i]);
      swm[t] = wmq * P.inv_dt2;
    }
    if (want_blocks)  // the chunk's projected C from point_kernel, expanded to the full 9x9
      for (int idx = t; idx < cnt * 81; idx += ATHREADS) {
        const int r = idx / 81, ab = idx % 81, a = ab / 9, bb = ab % 9;
        sC[r][ab] = Cs[(long long)(a <= bb ? tri45(a, bb) : tri45(bb, a)) * nq + c0 + r];
      }
    __syncthreads();
    if (want_blocks && t < 324 && !(flags & 8)) {
      for (int r = 0; r < cnt; ++r) {
        const double* C = sC[r] + 9 * (3 * ii) + 3 * mm;  // C[(3i+j), (3m+l)] at C + 9*(3i+j) + 3m + l
        const double* da = sdB[r] + 3 * pa;
        const double* db2 = sdB[r] + 3 * pb;
        double v = (ii == mm) ? swm[r] * sB[r][pa] * sB[r][pb] : 0.0;
        for (int j = 0; j < 3; ++j) {
          const double* row = C + 9 * j;
          v += da[j] * (row[0] * db2[0] + row[1] * db2[1] + row[2] * db2[2]);
        }
        acc += v;
      }
    } else if (want_grad && t >= 324 && t < 348) {
      for (int r = 0; r < cnt; ++r) {
        double s = sB[r][gnode] * sdu[r][gcomp];
        for (int j = 0; j < 3; ++j) s += sP[r][3 * gcomp + j] * sdB[r][3 * gnode + j];
        acc += s;
      }
    }
    __syncthreads();
  }
  if (t < 32) {
    for (int o = 16; o > 0; o >>= 1) en += __shfl_down_sync(0xffffffff, en, o);
    if (t == 0) energy[e] = en;
  }
  if (want_blocks && t < 324 && acc != 0.0) {
    atomicAdd(vals + 9LL * slots[64 * e + 8 * pa + pb] + 3 * ii + mm, acc);
    if (pa != pb) atomicAdd(vals + 9LL * slots[64 * e + 8 * pb + pa] + 3 * mm + ii, acc);
  } else if (want_grad && t >= 324 && t < 348 && acc != 0.0) {
    atomicAdd(grad + 3 * sn[gnode] + gcomp, acc);
  }
}

// Masked block-Jacobi inverse: free rows get inv(D), fixed rows the identity (newton.py hessian_data).
__global__ void jacobi_kernel(const double* vals, const int* diag, const double* free, int n, double* jinv) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  double D[9];
  const double f = free[v];
  for (int i = 0; i < 9; ++i) D[i] = f * vals[9LL * diag[v] + i] + ((1.0 - f) * ((i % 4 == 0) ? 1.0 : 0.0));
  const double c0 = D[4] * D[8] - D[5] * D[7], c1 = D[5] * D[6] - D[3] * D[8], c2 = D[3] * D[7] - D[4] * D[6];
  const double det = D[0] * c0 + D[1] * c1 + D[2] * c2;
  const double r = 1.0 / det;
  double* o = jinv + 9LL * v;
  o[0] = c0 * r; o[1] = (D[2] * D[7] - D[1] * D[8]) * r; o[2] = (D[1] * D[5] - D[2] * D[4]) * r;
  o[3] = c1 * r; o[4] = (D[0] * D[8] - D[2] * D[6]) * r; o[5] = (D[2] * D[3] - D[0] * D[5]) * r;
  o[6] = c2 * r; o[7] = (D[1] * D[6] - D[0] * D[7]) * r; o[8] = (D[0] * D[4] - D[1] * D[3]) * r;
}

// Block-Jacobi inverse of a possibly indefinite matrix (the exact Hessian, iteration 197): each free 3x3 diagonal block
// is eigen-decomposed, its eigenvalues raised to at least 1e-6 of the largest magnitude, and inverted, so the
// preconditioner stays SPD without a second, projected assembly.
__global__ void jacobi_psd_kernel(const double* vals, const int* diag, const double* free, int n, double* jinv) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  double* o = jinv + 9LL * v;
  if (free[v] == 0.0) {
    for (int i = 0; i < 9; ++i) o[i] = (i % 4 == 0) ? 1.0 : 0.0;
    return;
  }
  const double* D = vals + 9LL * diag[v];
  double a[3][3], q[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) a[i][j] = 0.5 * (D[3 * i + j] + D[3 * j + i]);
  eig3(a, q);
  double lam[3] = {a[0][0], a[1][1], a[2][2]};
  const double big = fmax(fabs(lam[0]), fmax(fabs(lam[1]), fabs(lam[2])));
  const double floor_ = 1e-6 * (big > 0.0 ? big : 1.0);
  for (int k = 0; k < 3; ++k) lam[k] = 1.0 / fmax(lam[k], floor_);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) o[3 * i + j] = q[i][0] * lam[0] * q[j][0] + q[i][1] * lam[1] * q[j][1] + q[i][2] * lam[2] * q[j][2];
}

template <typename V>
__device__ __forceinline__ void row_product(const V* vals, const int* rowptr, const int* cols,
                                            const double* free, const double* x, int v, double* out) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  for (int k = rowptr[v]; k < rowptr[v + 1]; ++k) {
    const int c = cols[k];
    const double fc = free[c];
    const double x0 = fc * x[3 * c], x1 = fc * x[3 * c + 1], x2 = fc * x[3 * c + 2];
    const V* M = vals + 9LL * k;
    s0 += (double)M[0] * x0 + (double)M[1] * x1 + (double)M[2] * x2;
    s1 += (double)M[3] * x0 + (double)M[4] * x1 + (double)M[5] * x2;
    s2 += (double)M[6] * x0 + (double)M[7] * x1 + (double)M[8] * x2;
  }
  const double f = free[v];
  out[0] = f * s0; out[1] = f * s1; out[2] = f * s2;
}

__global__ void matvec_kernel(const double* vals, const int* rowptr, const int* cols, const double* free,
                              const double* x, int n, double* y) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  row_product(vals, rowptr, cols, free, x, v, y + 3 * v);
}

struct PcgArgs {
  int n, maxiter;
  const double* rtol;
  const double *b, *vals, *jinv, *free;
  const int *rowptr, *cols;
  double *x, *r, *z, *p, *ap, *S;
  int* iters;
};

__device__ __forceinline__ void grid_sum(double v, double* target) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
  if ((threadIdx.x & 31) == 0 && v != 0.0) atomicAdd(target, v);
}

// The JAX pcg of newton.py: x0 = 0, block-Jacobi, stop at |r| <= rtol |b|, maxiter, or a breakdown.
// Scalars S: [0..3] slot set 0 (pap, rz, rr), [4..7] slot set 1, [8] |b|^2, [9] r0.z0.
__global__ void pcg_kernel(PcgArgs a) {
  cg::grid_group grid = cg::this_grid();
  const long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  double bb = 0.0, rz0 = 0.0;
  for (long long v = tid; v < a.n; v += stride) {
    const double f = a.free[v];
    double r[3], z[3];
    for (int i = 0; i < 3; ++i) r[i] = a.b[3 * v + i];
    const double* M = a.jinv + 9 * v;
    for (int i = 0; i < 3; ++i) z[i] = f * (M[3 * i] * r[0] + M[3 * i + 1] * r[1] + M[3 * i + 2] * r[2]);
    for (int i = 0; i < 3; ++i) {
      a.x[3 * v + i] = 0.0;
      a.r[3 * v + i] = r[i];
      a.z[3 * v + i] = z[i];
      a.p[3 * v + i] = z[i];
      bb += r[i] * r[i];
      rz0 += r[i] * z[i];
    }
  }
  grid_sum(bb, a.S + 8);
  grid_sum(rz0, a.S + 9);
  grid.sync();
  const double bnorm = sqrt(a.S[8]);
  const double rtol = a.rtol[0];
  double rz = a.S[9];
  double rnorm = bnorm;
  int k = 0;
  while (rnorm > rtol * bnorm && k < a.maxiter && rz > 0.0) {
    double* s = a.S + 4 * (k & 1);
    if (tid == 0) {
      double* o = a.S + 4 * ((k + 1) & 1);
      o[0] = o[1] = o[2] = 0.0;
    }
    double pap = 0.0;
    for (long long v = tid; v < a.n; v += stride) {
      double y[3];
      row_product(a.vals, a.rowptr, a.cols, a.free, a.p, (int)v, y);
      for (int i = 0; i < 3; ++i) {
        a.ap[3 * v + i] = y[i];
        pap += a.p[3 * v + i] * y[i];
      }
    }
    grid_sum(pap, s);
    grid.sync();
    pap = s[0];
    const double alpha = pap > 0.0 ? rz / pap : 0.0;
    double rzn = 0.0, rr = 0.0;
    for (long long v = tid; v < a.n; v += stride) {
      const double f = a.free[v];
      double r[3];
      for (int i = 0; i < 3; ++i) {
        a.x[3 * v + i] += alpha * a.p[3 * v + i];
        r[i] = a.r[3 * v + i] - alpha * a.ap[3 * v + i];
        a.r[3 * v + i] = r[i];
      }
      const double* M = a.jinv + 9 * v;
      for (int i = 0; i < 3; ++i) {
        const double z = f * (M[3 * i] * r[0] + M[3 * i + 1] * r[1] + M[3 * i + 2] * r[2]);
        a.z[3 * v + i] = z;
        rzn += r[i] * z;
        rr += r[i] * r[i];
      }
    }
    grid_sum(rzn, s + 1);
    grid_sum(rr, s + 2);
    grid.sync();
    const double rz_new = pap > 0.0 ? s[1] : 0.0;
    rnorm = sqrt(s[2]);
    const double beta = rz_new / (rz > 0.0 ? rz : 1.0);
    for (long long v = tid; v < a.n; v += stride)
      for (int i = 0; i < 3; ++i) a.p[3 * v + i] = a.z[3 * v + i] + beta * a.p[3 * v + i];
    rz = rz_new;
    ++k;
    grid.sync();
  }
  if (tid == 0) a.iters[0] = k;
}

// ---- FFI handlers -------------------------------------------------------------------------------

static ffi::Error AssembleImpl(cudaStream_t stream, int32_t flags, ffi::Buffer<ffi::F64> prm,
                               ffi::Buffer<ffi::F64> u, ffi::Buffer<ffi::F64> ut, ffi::Buffer<ffi::S32> enodes,
                               ffi::Buffer<ffi::S32> pofs, ffi::Buffer<ffi::F64> B, ffi::Buffer<ffi::F64> dB,
                               ffi::Buffer<ffi::F64> w, ffi::Buffer<ffi::F64> wm, ffi::Buffer<ffi::S32> slots,
                               ffi::Buffer<ffi::S32> pelem, ffi::ResultBuffer<ffi::F64> energy,
                               ffi::ResultBuffer<ffi::F64> grad, ffi::ResultBuffer<ffi::F64> vals,
                               ffi::ResultBuffer<ffi::F64> cwork) {
  const long long nq = (long long)w.element_count();
  const int ne = (int)energy->element_count();
  cudaMemsetAsync(grad->typed_data(), 0, sizeof(double) * grad->element_count(), stream);
  cudaMemsetAsync(vals->typed_data(), 0, sizeof(double) * vals->element_count(), stream);
  if ((flags & 2) && nq > 0)
    point_kernel<<<(unsigned)((nq + 127) / 128), 128, 0, stream>>>(prm.typed_data(), flags, u.typed_data(), enodes.typed_data(),
                                                                   pelem.typed_data(), dB.typed_data(), w.typed_data(),
                                                                   nq, cwork->typed_data());
  if (ne > 0)
    assemble_kernel<<<ne, ATHREADS, 0, stream>>>(prm.typed_data(), flags, u.typed_data(), ut.typed_data(), enodes.typed_data(),
                                              pofs.typed_data(), B.typed_data(), dB.typed_data(), w.typed_data(),
                                              wm.typed_data(), slots.typed_data(), ne, energy->typed_data(),
                                              grad->typed_data(), vals->typed_data(), cwork->typed_data(), nq);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriAssemble, AssembleImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<int32_t>("flags")
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

static ffi::Error JacobiImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> vals, ffi::Buffer<ffi::S32> diag,
                             ffi::Buffer<ffi::F64> free, ffi::ResultBuffer<ffi::F64> jinv) {
  const int n = (int)diag.element_count();
  if (n > 0) jacobi_kernel<<<(n + 127) / 128, 128, 0, stream>>>(vals.typed_data(), diag.typed_data(),
                                                                 free.typed_data(), n, jinv->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriJacobi, JacobiImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

static ffi::Error JacobiPsdImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> vals, ffi::Buffer<ffi::S32> diag,
                                ffi::Buffer<ffi::F64> free, ffi::ResultBuffer<ffi::F64> jinv) {
  const int n = (int)diag.element_count();
  if (n > 0) jacobi_psd_kernel<<<(n + 127) / 128, 128, 0, stream>>>(vals.typed_data(), diag.typed_data(),
                                                                     free.typed_data(), n, jinv->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriJacobiPsd, JacobiPsdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

static ffi::Error MatvecImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> vals, ffi::Buffer<ffi::S32> rowptr,
                             ffi::Buffer<ffi::S32> cols, ffi::Buffer<ffi::F64> free, ffi::Buffer<ffi::F64> x,
                             ffi::ResultBuffer<ffi::F64> y) {
  const int n = (int)free.element_count();
  if (n > 0) matvec_kernel<<<(n + 127) / 128, 128, 0, stream>>>(vals.typed_data(), rowptr.typed_data(),
                                                                 cols.typed_data(), free.typed_data(),
                                                                 x.typed_data(), n, y->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriMatvec, MatvecImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

static ffi::Error PcgImpl(cudaStream_t stream, int32_t maxiter, ffi::Buffer<ffi::F64> rtol, ffi::Buffer<ffi::F64> b,
                          ffi::Buffer<ffi::F64> vals, ffi::Buffer<ffi::S32> rowptr, ffi::Buffer<ffi::S32> cols,
                          ffi::Buffer<ffi::F64> jinv, ffi::Buffer<ffi::F64> free, ffi::ResultBuffer<ffi::F64> x,
                          ffi::ResultBuffer<ffi::S32> iters, ffi::ResultBuffer<ffi::F64> work) {
  PcgArgs a;
  a.n = (int)free.element_count();
  a.maxiter = maxiter;
  a.rtol = rtol.typed_data();
  a.b = b.typed_data(); a.vals = vals.typed_data(); a.jinv = jinv.typed_data(); a.free = free.typed_data();
  a.rowptr = rowptr.typed_data(); a.cols = cols.typed_data();
  a.x = x->typed_data();
  double* wk = work->typed_data();
  const long long n3 = 3LL * a.n;
  a.r = wk; a.z = wk + n3; a.p = wk + 2 * n3; a.ap = wk + 3 * n3; a.S = wk + 4 * n3;
  a.iters = iters->typed_data();
  cudaMemsetAsync(a.S, 0, 16 * sizeof(double), stream);
  int device, sms, per_sm;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  const int tpb = 256;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, pcg_kernel, tpb, 0);
  int blocks = sms * per_sm;
  const int need = (int)((a.n + tpb - 1) / tpb);
  if (need < blocks) blocks = need > 0 ? need : 1;
  void* params[] = {&a};
  cudaError_t err = cudaLaunchCooperativeKernel((void*)pcg_kernel, blocks, tpb, params, 0, stream);
  if (err == cudaSuccess) err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriPcg, PcgImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<int32_t>("maxiter")
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

// ---- stage 2: contact of surface samples with analytic colliders (implicit/contact.py) ------------
// Collider record (10 doubles): kind (0 plane, 1 sphere), normal (3), offset, center (3), radius, outside.
// Per sample s with area weight w and collider c (gap d at x, d_prev at the step's start x_prev):
//   E = kappa w max(d_hat - d, 0)^3
//     + [d_prev < d_hat] mu F f0(|T^T (x - x_prev)|_eps),  F = 3 kappa w max(d_hat - d_prev, 0)^2,
// with T the tangent basis of the normal at x_prev (friction.tangent_basis), F and T frozen (lagged).
// The sample's 3x3 Hessian (summed over colliders) is clamped to PSD, then scattered as B_a B_b H into its element.

struct CParams {
  double d_hat, kappa, mu, eps_vh;
  int nc, friction;
};

__device__ __forceinline__ double sd_collider(const double* c, const double* x, double* grad, double* hess) {
  // signed distance, its gradient and (optionally) Hessian
  if (c[0] == 0.0) {
    for (int i = 0; i < 3; ++i) grad[i] = c[1 + i];
    if (hess) for (int i = 0; i < 9; ++i) hess[i] = 0.0;
    return c[1] * x[0] + c[2] * x[1] + c[3] * x[2] - c[4];
  }
  double p[3] = {x[0] - c[5], x[1] - c[6], x[2] - c[7]};
  const double r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + 1e-24;
  const double dist = sqrt(r2);
  const double s = (c[9] != 0.0) ? 1.0 : -1.0;
  for (int i = 0; i < 3; ++i) grad[i] = s * p[i] / dist;
  if (hess)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) hess[3 * i + j] = s * (((i == j) ? 1.0 : 0.0) - p[i] * p[j] / r2) / dist;
  return (c[9] != 0.0) ? dist - c[8] : c[8] - dist;
}

__device__ __forceinline__ void tangent_basis3(const double* n, double* t1, double* t2) {
  double ax[3] = {fabs(n[0]) < 0.9 ? 1.0 : 0.0, fabs(n[0]) < 0.9 ? 0.0 : 1.0, 0.0};
  double f[3] = {n[1] * ax[2] - n[2] * ax[1], n[2] * ax[0] - n[0] * ax[2], n[0] * ax[1] - n[1] * ax[0]};
  const double l = sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + 1e-24);
  for (int i = 0; i < 3; ++i) t1[i] = f[i] / l;
  t2[0] = n[1] * t1[2] - n[2] * t1[1];
  t2[1] = n[2] * t1[0] - n[0] * t1[2];
  t2[2] = n[0] * t1[1] - n[1] * t1[0];
}

// Energy, gradient and Hessian (summed over colliders) of one contact sample at x (x_prev: step start); false when
// the sample touches no collider band (iteration 237: shared by contact_kernel and the coarse contact blocks).
__device__ __forceinline__ bool contact_sample(const CParams& P, const double* col, const double* x, const double* xp,
                                               double w, double& e, double* g, double* H) {
  bool any = false;
  for (int c = 0; c < P.nc; ++c) {
    const double* cc = col + 10 * c;
    double n[3], hd[9];
    const double d = sd_collider(cc, x, n, hd);
    const double depth = P.d_hat - d;
    if (depth > 0.0) {
      any = true;
      e += P.kappa * w * depth * depth * depth;
      for (int i = 0; i < 3; ++i) g[i] += -3.0 * P.kappa * w * depth * depth * n[i];
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          H[3 * i + j] += 6.0 * P.kappa * w * depth * n[i] * n[j] - 3.0 * P.kappa * w * depth * depth * hd[3 * i + j];
    }
    if (P.friction) {
      double np_[3];
      const double dp = sd_collider(cc, xp, np_, nullptr);
      if (dp < P.d_hat) {
        any = true;
        const double dep = P.d_hat - dp;
        const double F = 3.0 * P.kappa * w * dep * dep;
        double t1[3], t2[3];
        tangent_basis3(np_, t1, t2);
        double dx[3] = {x[0] - xp[0], x[1] - xp[1], x[2] - xp[2]};
        const double y0 = t1[0] * dx[0] + t1[1] * dx[1] + t1[2] * dx[2];
        const double y1 = t2[0] * dx[0] + t2[1] * dx[1] + t2[2] * dx[2];
        const double sl = sqrt(y0 * y0 + y1 * y1 + 1e-24);
        const double ev = P.eps_vh;
        double f0, f1, f2;
        if (sl < ev) {
          const double z = sl / ev;
          f0 = ev * (-z * z * z / 3.0 + z * z + 1.0 / 3.0);
          f1 = -z * z + 2.0 * z;
          f2 = (-2.0 * z + 2.0) / ev;
        } else {
          f0 = sl; f1 = 1.0; f2 = 0.0;
        }
        const double mf = P.mu * F;
        e += mf * f0;
        const double a = f1 / sl, bq = (f2 - f1 / sl) / (sl * sl);
        // gradient: mf * f1/s * T y ; Hessian: mf * T (a I + bq y y^T) T^T
        double ty[3];
        for (int i = 0; i < 3; ++i) ty[i] = t1[i] * y0 + t2[i] * y1;
        for (int i = 0; i < 3; ++i) g[i] += mf * a * ty[i];
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j)
            H[3 * i + j] += mf * (a * (t1[i] * t1[j] + t2[i] * t2[j]) + bq * ty[i] * ty[j]);
      }
    }
  }
  return any;
}

// The 3x3 PSD projection of a sample Hessian (symmetrised, eigenvalues clamped at zero), as contact.hessians does.
__device__ __forceinline__ void contact_psd(const double* H, double* Hp) {
  double A[3][3], V[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) A[i][j] = 0.5 * (H[3 * i + j] + H[3 * j + i]);
  eig3(A, V);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double v = 0.0;
      for (int k = 0; k < 3; ++k) v += V[i][k] * fmax(A[k][k], 0.0) * V[j][k];
      Hp[3 * i + j] = v;
    }
}

// One thread per sample. flags: 1 gradient, 2 blocks.
__global__ void contact_kernel(const double* prm, int nc, int flags, const double* col, const double* u, const double* uprev,
                               const int* snodes, const double* sbasis, const double* spoints, const double* sweight,
                               const int* selem, const int* slots, int ns, double* energy, double* grad,
                               double* vals) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= ns) return;
  const CParams P{prm[0], prm[1], prm[2], prm[3], nc, prm[4] != 0.0};
  double b[8];
  int nd[8];
  double x[3], xp[3];
  for (int i = 0; i < 3; ++i) { x[i] = spoints[3 * s + i]; xp[i] = x[i]; }
  for (int k = 0; k < 8; ++k) {
    b[k] = sbasis[8 * s + k];
    nd[k] = snodes[8 * s + k];
    for (int i = 0; i < 3; ++i) {
      x[i] += b[k] * u[3 * nd[k] + i];
      xp[i] += b[k] * uprev[3 * nd[k] + i];
    }
  }
  const double w = sweight[s];
  double e = 0.0, g[3] = {0, 0, 0}, H[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  const bool any = contact_sample(P, col, x, xp, w, e, g, H);
  energy[s] = e;
  if (!any) return;
  if (flags & 1)
    for (int k = 0; k < 8; ++k)
      for (int i = 0; i < 3; ++i)
        if (b[k] * g[i] != 0.0) atomicAdd(grad + 3 * nd[k] + i, b[k] * g[i]);
  if (flags & 2) {
    double Hp[9];
    contact_psd(H, Hp);
    const int e8 = 64 * selem[s];
    for (int a = 0; a < 8; ++a)
      for (int c = 0; c < 8; ++c) {
        const double bb = b[a] * b[c];
        if (bb == 0.0) continue;
        double* out = vals + 9LL * slots[e8 + 8 * a + c];
        for (int i = 0; i < 9; ++i)
          if (Hp[i] != 0.0) atomicAdd(out + i, bb * Hp[i]);
      }
  }
}

// The contact Hessians restricted to the 2h operator of the V-cycle (iteration 237): per sample, the PSD Hessian at
// the fine position (as contact_kernel's flag 2), scattered as cb_a cb_b Hp into the coarse blocks cslots[s, a, b];
// only samples within a collider band do any work. multigrid.make_device_vcycle did this with a dense
// (S, kc, kc, 3, 3) array from a vmapped jax.hessian over every sample.
__global__ void ccontact_kernel(const double* prm, int nc, const double* col, const double* u, const double* uprev,
                                const int* snodes, const double* sbasis, const double* spoints, const double* sweight,
                                const double* cb, const int* cslots, int kc, int ns, double* vals2) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= ns) return;
  const CParams P{prm[0], prm[1], prm[2], prm[3], nc, prm[4] != 0.0};
  double x[3], xp[3];
  for (int i = 0; i < 3; ++i) { x[i] = spoints[3 * s + i]; xp[i] = x[i]; }
  for (int k = 0; k < 8; ++k) {
    const double b = sbasis[8 * s + k];
    const int nd = snodes[8 * s + k];
    for (int i = 0; i < 3; ++i) {
      x[i] += b * u[3 * nd + i];
      xp[i] += b * uprev[3 * nd + i];
    }
  }
  double e = 0.0, g[3] = {0, 0, 0}, H[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  if (!contact_sample(P, col, x, xp, sweight[s], e, g, H)) return;
  double Hp[9];
  contact_psd(H, Hp);
  for (int a = 0; a < kc; ++a) {
    const double ba = cb[(long long)s * kc + a];
    if (ba == 0.0) continue;
    for (int c = 0; c < kc; ++c) {
      const double bb = ba * cb[(long long)s * kc + c];
      if (bb == 0.0) continue;
      double* out = vals2 + 9LL * cslots[((long long)s * kc + a) * kc + c];
      for (int i = 0; i < 9; ++i)
        if (Hp[i] != 0.0) atomicAdd(out + i, bb * Hp[i]);
    }
  }
}

static ffi::Error CcontactImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> prm, ffi::Buffer<ffi::F64> col,
                               ffi::Buffer<ffi::F64> u, ffi::Buffer<ffi::F64> uprev, ffi::Buffer<ffi::S32> snodes,
                               ffi::Buffer<ffi::F64> sbasis, ffi::Buffer<ffi::F64> spoints,
                               ffi::Buffer<ffi::F64> sweight, ffi::Buffer<ffi::F64> cb, ffi::Buffer<ffi::S32> cslots,
                               ffi::Buffer<ffi::F64> vals2_in, ffi::ResultBuffer<ffi::F64> vals2) {
  const int nc = (int)(col.element_count() / 10);
  const int ns = (int)sweight.element_count();
  const int kc = ns > 0 ? (int)(cb.element_count() / ns) : 0;
  cudaMemcpyAsync(vals2->typed_data(), vals2_in.typed_data(), sizeof(double) * vals2->element_count(),
                  cudaMemcpyDeviceToDevice, stream);
  if (ns > 0)
    ccontact_kernel<<<(ns + 127) / 128, 128, 0, stream>>>(prm.typed_data(), nc, col.typed_data(), u.typed_data(),
                                                          uprev.typed_data(), snodes.typed_data(), sbasis.typed_data(),
                                                          spoints.typed_data(), sweight.typed_data(), cb.typed_data(),
                                                          cslots.typed_data(), kc, ns, vals2->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriCcontact, CcontactImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

// Largest alpha keeping every constraint point >= sep from every collider along x + alpha dx (contact.max_step),
// as a min over points; ``exclude`` (points x colliders, 0/1) as there. alpha >= 0, so the bit patterns order.
__global__ void max_step_kernel(const double* prm, int nc, const double* col, const double* u, const double* dir,
                                const int* cnodes, const double* cbasis, const double* cpoints, const int* exclude,
                                int np, unsigned long long* out) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  const double sep = prm[0];
  double best = __longlong_as_double(0x7ff0000000000000LL);
  if (s < np) {
    double x[3], dx[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) x[i] = cpoints[3 * s + i];
    for (int k = 0; k < 8; ++k) {
      const double b = cbasis[8 * s + k];
      const int nd = cnodes[8 * s + k];
      for (int i = 0; i < 3; ++i) {
        x[i] += b * u[3 * nd + i];
        dx[i] += b * dir[3 * nd + i];
      }
    }
    for (int c = 0; c < nc; ++c) {
      const double* cc = col + 10 * c;
      const bool ball = cc[0] != 0.0 && cc[9] != 0.0;
      if (exclude[nc * s + c] && !ball) continue;
      double n[3];
      const double d = sd_collider(cc, x, n, nullptr);
      const double room = fmax(d - sep, 0.0);
      double alpha;
      if (cc[0] == 0.0) {
        const double approach = -(dx[0] * cc[1] + dx[1] * cc[2] + dx[2] * cc[3]);
        alpha = approach > 0.0 ? room / approach : __longlong_as_double(0x7ff0000000000000LL);
      } else {
        const double inf = __longlong_as_double(0x7ff0000000000000LL);
        double p[3] = {x[0] - cc[5], x[1] - cc[6], x[2] - cc[7]};
        const double a = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
        const double bq = p[0] * dx[0] + p[1] * dx[1] + p[2] * dx[2];
        const bool outside = cc[9] != 0.0;
        const double rho = outside ? cc[8] + sep : fmax(cc[8] - sep, 0.0);
        const double cq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2] - rho * rho;
        const double disc = bq * bq - a * cq;
        const double safe_a = a > 0.0 ? a : 1.0;
        const double root = sqrt(fmax(disc, 0.0));
        if (!outside) {
          alpha = a > 0.0 ? fmax((-bq + root) / safe_a, 0.0) : inf;
          if (cq >= 0.0 && bq >= 0.0) alpha = 0.0;
        } else {
          alpha = (a > 0.0 && bq < 0.0 && disc >= 0.0) ? (-bq - root) / safe_a : inf;
          if (cq <= 0.0) alpha = bq < 0.0 ? 0.0 : inf;
          else alpha = fmax(alpha, 0.0);
        }
      }
      (void)room;
      best = fmin(best, alpha);
    }
  }
  for (int o = 16; o > 0; o >>= 1) best = fmin(best, __shfl_down_sync(0xffffffff, best, o));
  if ((threadIdx.x & 31) == 0) atomicMin(out, (unsigned long long)__double_as_longlong(best));
}

static ffi::Error ContactImpl(cudaStream_t stream, int32_t flags, ffi::Buffer<ffi::F64> prm, ffi::Buffer<ffi::F64> col,
                              ffi::Buffer<ffi::F64> u, ffi::Buffer<ffi::F64> uprev, ffi::Buffer<ffi::S32> snodes,
                              ffi::Buffer<ffi::F64> sbasis, ffi::Buffer<ffi::F64> spoints,
                              ffi::Buffer<ffi::F64> sweight, ffi::Buffer<ffi::S32> selem, ffi::Buffer<ffi::S32> slots,
                              ffi::ResultBuffer<ffi::F64> energy, ffi::ResultBuffer<ffi::F64> grad,
                              ffi::ResultBuffer<ffi::F64> vals) {
  const int nc = (int)(col.element_count() / 10);
  const int ns = (int)sweight.element_count();
  cudaMemsetAsync(grad->typed_data(), 0, sizeof(double) * grad->element_count(), stream);
  cudaMemsetAsync(vals->typed_data(), 0, sizeof(double) * vals->element_count(), stream);
  if (ns > 0)
    contact_kernel<<<(ns + 127) / 128, 128, 0, stream>>>(prm.typed_data(), nc, flags, col.typed_data(), u.typed_data(), uprev.typed_data(),
                                                         snodes.typed_data(), sbasis.typed_data(), spoints.typed_data(),
                                                         sweight.typed_data(), selem.typed_data(), slots.typed_data(),
                                                         ns, energy->typed_data(), grad->typed_data(),
                                                         vals->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriContact, ContactImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<int32_t>("flags")
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

static ffi::Error MaxStepImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> prm, ffi::Buffer<ffi::F64> col,
                              ffi::Buffer<ffi::F64> u, ffi::Buffer<ffi::F64> dir, ffi::Buffer<ffi::S32> cnodes,
                              ffi::Buffer<ffi::F64> cbasis, ffi::Buffer<ffi::F64> cpoints,
                              ffi::Buffer<ffi::S32> exclude, ffi::ResultBuffer<ffi::F64> alpha) {
  const int nc = (int)(col.element_count() / 10);
  const int np = (int)(cpoints.element_count() / 3);
  unsigned long long* out = reinterpret_cast<unsigned long long*>(alpha->typed_data());
  cudaMemsetAsync(out, 0x7f, sizeof(unsigned long long), stream);  // 0x7f7f...: a huge positive double
  if (np > 0)
    max_step_kernel<<<(np + 255) / 256, 256, 0, stream>>>(prm.typed_data(), nc, col.typed_data(), u.typed_data(), dir.typed_data(),
                                                          cnodes.typed_data(), cbasis.typed_data(), cpoints.typed_data(),
                                                          exclude.typed_data(), np, out);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriMaxStep, MaxStepImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

// The three-level per-piece V(1,1) cycle of implicit/multigrid.py (make_device_vcycle, 3 levels, explicit 4h
// inverse) as data for the fused PCG (iteration 236). Transfers are padded rows (ELL, multigrid._ell): out[i] =
// sum_k w[i, k] x[idx[i, k]], so every level is a gather without atomics. All nodes are free (the JAX cycle raises
// on fixed nodes); the coarse operator has no free mask.
struct MgArgs {
  int n2, n4, wp, wpt, wt, wtt;
  long long ld;  // row stride of the dense inverse (>= 3 n4; float32 rows padded to a multiple of 32, iteration 237)
  double omega;
  const double *vals2, *jinv2, *a4inv;
  const float* a4inv32;  // non-null: A4^-1 in float32 (24 MB at h = 1/32: fits the L2), read into double sums
  const int *rowptr2, *cols2;
  const int *p_i, *pt_i, *t_i, *tt_i;  // P (n x wp: fine <- 2h), P^T (n2), T (n2: 2h <- 4h), T^T (n4)
  const double *p_w, *pt_w, *t_w, *tt_w;
  double *xs, *t, *rc, *y, *y2, *t2, *r4, *z4;  // scratch: 3n, 3n, 3n2 x 4, 3n4 x 2
  unsigned long long* prof;  // DIFF_VBD_PCGP_MG_PROF: ns between grid syncs, by phase (slot 63: last stamp)
};

// phase timer of the fused PCG (opt-in): thread 0 of block 0 adds the time since the previous stamp to slot k
__device__ __forceinline__ void mg_stamp(unsigned long long* prof, int k) {
  if (prof == nullptr || blockIdx.x != 0 || threadIdx.x != 0) return;
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  if (prof[63] != 0ULL) prof[k] += t - prof[63];
  prof[63] = t;
}

// ---- projected PCG (newton.py pcg_projected): H d = b on {d : A^T d = 0} -------------------------------
// q (Tp x Rp, row-major): an orthonormal basis of range(A) on the touched flattened dofs idx (Tp,); only the first
// T rows and R columns are real (counts[0], counts[1]); the rest is padding. project(v) = v - Q (Q^T v[idx]).
struct PcgpArgs {
  int n, maxiter, T, R, Rp;
  int fullproj;  // 1: z = P M P r as newton.pcg_projected; 0: z = P M r (r stays projected: 3 grid syncs fewer)
  int noap;      // 1: r unprojected (H p not projected; r enters only through P r), |P r| as the stop test, and
                 // p.Hp formed in the product loop: 12 -> 9 grid syncs per iteration, same iterates in exact
                 // arithmetic (iteration 208)
  const double* rtol;
  const int* counts;
  const double *b, *vals, *jinv, *free, *q;
  const int *rowptr, *cols, *idx;
  double *x, *r, *z, *p, *ap, *tmp, *w, *S;
  int* iters;
  double *r2, *w2;  // pcgp5: the second residual buffer and the second projection's coefficients
  int* tinv;        // pcgp5: flattened dof -> row of q (or -1)
  const float* vals32;  // non-null: the CG products read these float32 block values (iteration 211)
  int wproj;            // 1: w = Q^T v[idx] warp-per-column (lanes over t, shuffle-reduced) instead of a serial
                        // thread-per-column loop over T (iteration 212)
  int grp;              // DIFF_VBD_PCGP_GRP=4: block-sparse row products by 4 lanes per row (iteration 237)
  MgArgs mg;            // pcgp_kernel<true> (tri_pcgp_mg): the three-level V-cycle as the preconditioner (iteration 236)
};

__device__ __forceinline__ void pcg_product(const PcgpArgs& a, const double* x, int v, double* out) {
  if (a.vals32) row_product(a.vals32, a.rowptr, a.cols, a.free, x, v, out);
  else row_product(a.vals, a.rowptr, a.cols, a.free, x, v, out);
}

__device__ void project_v(const PcgpArgs& a, cg::grid_group& grid, double* v, long long tid, long long stride) {
  if (a.R == 0) return;
  const long long warp = tid >> 5, nwarps = stride >> 5;
  const int lane = threadIdx.x & 31;
  if (a.wproj) {
    for (long long r = warp; r < a.R; r += nwarps) {
      double s = 0.0;
      for (int t = lane; t < a.T; t += 32) s += a.q[(long long)t * a.Rp + r] * v[a.idx[t]];
      for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
      if (lane == 0) a.w[r] = s;
    }
  } else {
    for (long long r = tid; r < a.R; r += stride) {
      double s = 0.0;
      for (int t = 0; t < a.T; ++t) s += a.q[(long long)t * a.Rp + r] * v[a.idx[t]];
      a.w[r] = s;
    }
  }
  grid.sync();
  for (long long t = warp; t < a.T; t += nwarps) {
    double s = 0.0;
    for (int r = lane; r < a.R; r += 32) s += a.q[t * a.Rp + r] * a.w[r];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if (lane == 0) v[a.idx[t]] -= s;
  }
  grid.sync();
}

__device__ __forceinline__ void precond_v(const PcgpArgs& a, long long v, const double* in, double* out) {
  const double f = a.free[v];
  const double* M = a.jinv + 9 * v;
  const double r0 = in[3 * v], r1 = in[3 * v + 1], r2 = in[3 * v + 2];
  for (int i = 0; i < 3; ++i) out[3 * v + i] = f * (M[3 * i] * r0 + M[3 * i + 1] * r1 + M[3 * i + 2] * r2);
}



// 3x3 block times vector, scaled: o = s M x
__device__ __forceinline__ void mv3(const double* M, const double* x, double s, double* o) {
  const double x0 = x[0], x1 = x[1], x2 = x[2];
  o[0] = s * (M[0] * x0 + M[1] * x1 + M[2] * x2);
  o[1] = s * (M[3] * x0 + M[4] * x1 + M[5] * x2);
  o[2] = s * (M[6] * x0 + M[7] * x1 + M[8] * x2);
}

// out[i] = sum_k w[i, k] x[idx[i, k]] for row i (3 components)
__device__ __forceinline__ void ell_row(const int* idx, const double* w, int width, const double* x, long long i,
                                        double* o) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  for (int k = 0; k < width; ++k) {
    const double wk = w[i * width + k];
    const int c = idx[i * width + k];
    s0 += wk * x[3 * c]; s1 += wk * x[3 * c + 1]; s2 += wk * x[3 * c + 2];
  }
  o[0] = s0; o[1] = s1; o[2] = s2;
}

// Rows [0, nrows) with G lanes per row (G divides 32): body(v, ok, sub) runs on every lane with warp-uniform trip counts,
// so the lanes of a row may shuffle. G = 1 is the plain thread-per-row loop.
template <int G, typename F>
__device__ __forceinline__ void for_rows(long long nrows, long long tid, long long stride, F body) {
  const int lane = threadIdx.x & 31;
  const long long per = 32 / G;
  for (long long b = (tid >> 5) * per; b < nrows; b += (stride >> 5) * per) {
    const long long v = b + lane / G;
    body(v, v < nrows, lane % G);
  }
}

// Row v of a block-sparse product by the G lanes of its group (sub = lane in group): each lane sums every G-th block,
// then the group reduces by shuffles; every lane of the group gets the row. free may be null (all free).
template <int G>
__device__ __forceinline__ void row_product_g(const double* vals, const int* rowptr, const int* cols, const double* free,
                                              const double* x, long long v, bool ok, int sub, double* out) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  if (ok) {
    const int k1 = rowptr[v + 1];
    for (int k = rowptr[v] + sub; k < k1; k += G) {
      const int c = cols[k];
      const double fc = free ? free[c] : 1.0;
      const double x0 = fc * x[3 * c], x1 = fc * x[3 * c + 1], x2 = fc * x[3 * c + 2];
      const double* M = vals + 9LL * k;
      s0 += M[0] * x0 + M[1] * x1 + M[2] * x2;
      s1 += M[3] * x0 + M[4] * x1 + M[5] * x2;
      s2 += M[6] * x0 + M[7] * x1 + M[8] * x2;
    }
  }
  for (int o = G / 2; o > 0; o >>= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    s2 += __shfl_xor_sync(0xffffffffu, s2, o);
  }
  const double f = (ok && free) ? free[v] : 1.0;
  out[0] = f * s0; out[1] = f * s1; out[2] = f * s2;
}

// One V(1,1) cycle on ``in`` (fine, 3n) into ``out``: the operations of multigrid.make_device_vcycle's apply (3
// levels, explicit 4h inverse) up to summation order; 11 grid syncs, the last at the end. Row products with G lanes
// per row. (Iteration 236 also tried forming the smoothings and corrections inline in the neighbours' row products,
// 7 syncs: 2-5x slower per phase, from the repeated gathers; removed in iteration 237.)
template <int G>
__device__ void vcycle_t(const PcgpArgs& a, cg::grid_group& grid, const double* in, double* out, long long tid,
                         long long stride) {
  const MgArgs& m = a.mg;
  const double om = m.omega;
  const long long warp = tid >> 5, nwarps = stride >> 5;
  const int lane = threadIdx.x & 31;
  // 1. xs = omega D^-1 in;  t = in - H xs
  for (long long v = tid; v < a.n; v += stride) mv3(a.jinv + 9 * v, in + 3 * v, om, m.xs + 3 * v);
  grid.sync();
  mg_stamp(m.prof, 0);
  for_rows<G>(a.n, tid, stride, [&](long long v, bool ok, int sub) {
    double hx[3];
    row_product_g<G>(a.vals, a.rowptr, a.cols, a.free, m.xs, v, ok, sub, hx);
    if (ok && sub == 0)
      for (int i = 0; i < 3; ++i) m.t[3 * v + i] = in[3 * v + i] - hx[i];
  });
  grid.sync();
  mg_stamp(m.prof, 1);
  // 2. rc = P^T t
  for (long long v = tid; v < m.n2; v += stride) ell_row(m.pt_i, m.pt_w, m.wpt, m.t, v, m.rc + 3 * v);
  grid.sync();
  mg_stamp(m.prof, 2);
  // 3. y = omega D2^-1 rc;  t2 = rc - H2 y
  for (long long v = tid; v < m.n2; v += stride) mv3(m.jinv2 + 9 * v, m.rc + 3 * v, om, m.y + 3 * v);
  grid.sync();
  mg_stamp(m.prof, 3);
  for_rows<G>(m.n2, tid, stride, [&](long long v, bool ok, int sub) {
    double hy[3];
    row_product_g<G>(m.vals2, m.rowptr2, m.cols2, nullptr, m.y, v, ok, sub, hy);
    if (ok && sub == 0)
      for (int i = 0; i < 3; ++i) m.t2[3 * v + i] = m.rc[3 * v + i] - hy[i];
  });
  grid.sync();
  mg_stamp(m.prof, 4);
  // 4. r4 = T^T t2
  for (long long v = tid; v < m.n4; v += stride) ell_row(m.tt_i, m.tt_w, m.wtt, m.t2, v, m.r4 + 3 * v);
  grid.sync();
  mg_stamp(m.prof, 5);
  // 5. z4 = A4^-1 r4 (dense, warp per row, coalesced)
  const long long n43 = 3LL * m.n4;
  for (long long row = warp; row < n43; row += nwarps) {
    double s = 0.0;
    if (m.a4inv32 && (m.ld & 3) == 0) {
      // float4 loads, four independent sums (the scalar loop was latency-bound: 76 dependent loads per lane)
      const float4* arow = reinterpret_cast<const float4*>(m.a4inv32 + row * m.ld);
      const long long q4 = n43 >> 2;
      double s1 = 0.0, s2 = 0.0, s3 = 0.0;
      for (long long j = lane; j < q4; j += 32) {
        const float4 v = arow[j];
        const double* r = m.r4 + 4 * j;
        s += (double)v.x * r[0]; s1 += (double)v.y * r[1]; s2 += (double)v.z * r[2]; s3 += (double)v.w * r[3];
      }
      for (long long j = 4 * q4 + lane; j < n43; j += 32) s += (double)m.a4inv32[row * m.ld + j] * m.r4[j];
      s += s1 + s2 + s3;
    } else if (m.a4inv32) {
      const float* arow = m.a4inv32 + row * m.ld;
      for (long long j = lane; j < n43; j += 32) s += (double)arow[j] * m.r4[j];
    } else {
      const double* arow = m.a4inv + row * m.ld;
      for (long long j = lane; j < n43; j += 32) s += arow[j] * m.r4[j];
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if (lane == 0) m.z4[row] = s;
  }
  grid.sync();
  mg_stamp(m.prof, 6);
  // 6. y += T z4;  y2 = y + omega D2^-1 (rc - H2 y)
  for (long long v = tid; v < m.n2; v += stride) {
    double o[3];
    ell_row(m.t_i, m.t_w, m.wt, m.z4, v, o);
    for (int i = 0; i < 3; ++i) m.y[3 * v + i] += o[i];
  }
  grid.sync();
  mg_stamp(m.prof, 7);
  for_rows<G>(m.n2, tid, stride, [&](long long v, bool ok, int sub) {
    double hy[3];
    row_product_g<G>(m.vals2, m.rowptr2, m.cols2, nullptr, m.y, v, ok, sub, hy);
    if (ok && sub == 0) {
      double e[3], c[3];
      for (int i = 0; i < 3; ++i) e[i] = m.rc[3 * v + i] - hy[i];
      mv3(m.jinv2 + 9 * v, e, om, c);
      for (int i = 0; i < 3; ++i) m.y2[3 * v + i] = m.y[3 * v + i] + c[i];
    }
  });
  grid.sync();
  mg_stamp(m.prof, 8);
  // 7. xs += P y2;  out = xs + omega D^-1 (in - H xs)
  for (long long v = tid; v < a.n; v += stride) {
    double o[3];
    ell_row(m.p_i, m.p_w, m.wp, m.y2, v, o);
    for (int i = 0; i < 3; ++i) m.xs[3 * v + i] += o[i];
  }
  grid.sync();
  mg_stamp(m.prof, 9);
  for_rows<G>(a.n, tid, stride, [&](long long v, bool ok, int sub) {
    double hx[3];
    row_product_g<G>(a.vals, a.rowptr, a.cols, a.free, m.xs, v, ok, sub, hx);
    if (ok && sub == 0) {
      double e[3], c[3];
      for (int i = 0; i < 3; ++i) e[i] = in[3 * v + i] - hx[i];
      mv3(a.jinv + 9 * v, e, om, c);
      for (int i = 0; i < 3; ++i) out[3 * v + i] = m.xs[3 * v + i] + c[i];
    }
  });
  grid.sync();
  mg_stamp(m.prof, 10);
}

__device__ __forceinline__ void vcycle(const PcgpArgs& a, cg::grid_group& grid, const double* in, double* out,
                                       long long tid, long long stride) {
  if (a.grp == 4) vcycle_t<4>(a, grid, in, out, tid, stride);
  else vcycle_t<1>(a, grid, in, out, tid, stride);
}

// the preconditioner of pcgp_kernel: z = M in (block-Jacobi, pointwise) or one V-cycle; ends with a grid sync
template <bool MG>
__device__ __forceinline__ void precondition(const PcgpArgs& a, cg::grid_group& grid, const double* in, double* out,
                                             long long tid, long long stride) {
  if (MG) {
    vcycle(a, grid, in, out, tid, stride);
  } else {
    for (long long v = tid; v < a.n; v += stride) precond_v(a, v, in, out);
    grid.sync();
  }
}

// S: [0..3] set 0, [4..7] set 1, [8] |r0|^2, [9] r0.z0
// MG (tri_pcgp_mg, iteration 236): needs fullproj; the preconditioner is P V P
template <bool MG>
__device__ __forceinline__ void pcgp_kernel_t(PcgpArgs a) {
  cg::grid_group grid = cg::this_grid();
  a.T = a.counts[0];
  a.R = a.counts[1];
  const long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long v = tid; v < a.n; v += stride)
    for (int i = 0; i < 3; ++i) {
      a.x[3 * v + i] = 0.0;
      a.r[3 * v + i] = a.b[3 * v + i];
    }
  grid.sync();
  project_v(a, grid, a.r, tid, stride);  // r0 = P b
  for (long long v = tid; v < a.n; v += stride)
    for (int i = 0; i < 3; ++i) a.tmp[3 * v + i] = a.r[3 * v + i];
  grid.sync();
  project_v(a, grid, a.tmp, tid, stride);
  precondition<MG>(a, grid, a.tmp, a.z, tid, stride);
  project_v(a, grid, a.z, tid, stride);  // z0 = P M P r0
  double bb = 0.0, rz0 = 0.0;
  for (long long v = tid; v < a.n; v += stride)
    for (int i = 0; i < 3; ++i) {
      const double r = a.r[3 * v + i], z = a.z[3 * v + i];
      a.p[3 * v + i] = z;
      bb += r * r;
      rz0 += r * z;
    }
  grid_sum(bb, a.S + 8);
  grid_sum(rz0, a.S + 9);
  grid.sync();
  const double bnorm = sqrt(a.S[8]);
  const double rtol = a.rtol[0];
  double rz = a.S[9];
  double rnorm = bnorm;
  int k = 0;
  while (rnorm > rtol * bnorm && k < a.maxiter && rz > 0.0) {
    double* s = a.S + 4 * (k & 1);
    if (tid == 0) {
      double* o = a.S + 4 * ((k + 1) & 1);
      o[0] = o[1] = o[2] = 0.0;
    }
    double pap = 0.0;
    if (a.noap && a.grp == 4 && !a.vals32) {
      for_rows<4>(a.n, tid, stride, [&](long long v, bool ok, int sub) {
        double hp[3];
        row_product_g<4>(a.vals, a.rowptr, a.cols, a.free, a.p, v, ok, sub, hp);
        if (ok && sub == 0)
          for (int i = 0; i < 3; ++i) {
            a.ap[3 * v + i] = hp[i];
            pap += a.p[3 * v + i] * hp[i];
          }
      });
    } else if (a.noap) {
      for (long long v = tid; v < a.n; v += stride) {
        pcg_product(a, a.p, (int)v, a.ap + 3 * v);
        for (int i = 0; i < 3; ++i) pap += a.p[3 * v + i] * a.ap[3 * v + i];
      }
    } else {
      for (long long v = tid; v < a.n; v += stride) pcg_product(a, a.p, (int)v, a.ap + 3 * v);
      grid.sync();
      if (MG) mg_stamp(a.mg.prof, 20);
      project_v(a, grid, a.ap, tid, stride);
      for (long long v = tid; v < a.n; v += stride)
        for (int i = 0; i < 3; ++i) pap += a.p[3 * v + i] * a.ap[3 * v + i];
    }
    grid_sum(pap, s);
    grid.sync();
    if (MG) mg_stamp(a.mg.prof, 21);
    pap = s[0];
    const double alpha = pap > 0.0 ? rz / pap : 0.0;
    for (long long v = tid; v < a.n; v += stride) {
      for (int i = 0; i < 3; ++i) {
        a.x[3 * v + i] += alpha * a.p[3 * v + i];
        const double r = a.r[3 * v + i] - alpha * a.ap[3 * v + i];
        a.r[3 * v + i] = r;
        a.tmp[3 * v + i] = r;
      }
      // r = r - alpha P(H p) stays in the null space: the projection before the preconditioner is the identity
      // in exact arithmetic, and each one costs two grid syncs (iteration 193)
      if (!MG && !a.fullproj && !a.noap) precond_v(a, v, a.r, a.z);
    }
    grid.sync();
    if (MG) mg_stamp(a.mg.prof, 22);
    if (a.fullproj || a.noap) {
      project_v(a, grid, a.tmp, tid, stride);
      if (MG) mg_stamp(a.mg.prof, 30);
      precondition<MG>(a, grid, a.tmp, a.z, tid, stride);
    }
    project_v(a, grid, a.z, tid, stride);
    if (MG) mg_stamp(a.mg.prof, 31);
    double rzn = 0.0, rr = 0.0;
    for (long long v = tid; v < a.n; v += stride)
      for (int i = 0; i < 3; ++i) {
        const double r = a.r[3 * v + i];
        rzn += r * a.z[3 * v + i];
        const double pr = a.noap ? a.tmp[3 * v + i] : r;  // noap: tmp holds P r
        rr += pr * pr;
      }
    grid_sum(rzn, s + 1);
    grid_sum(rr, s + 2);
    grid.sync();
    if (MG) mg_stamp(a.mg.prof, 23);
    const double rz_new = pap > 0.0 ? s[1] : 0.0;
    rnorm = sqrt(s[2]);
    const double beta = rz_new / (rz > 0.0 ? rz : 1.0);
    for (long long v = tid; v < a.n; v += stride)
      for (int i = 0; i < 3; ++i) a.p[3 * v + i] = a.z[3 * v + i] + beta * a.p[3 * v + i];
    rz = rz_new;
    ++k;
    grid.sync();
    if (MG) mg_stamp(a.mg.prof, 24);
  }
  if (tid == 0) a.iters[0] = k;
}

__global__ void pcgp_kernel(PcgpArgs a) { pcgp_kernel_t<false>(a); }
__global__ void pcgp_mg_kernel(PcgpArgs a) { pcgp_kernel_t<true>(a); }


// ---- projected PCG with 5 grid syncs per iteration (iteration 210, opt-in DIFF_VBD_PCGP_SYNC5) -----------------
// The iterates of pcgp_kernel with noap in exact arithmetic, reorganised:
//  * r is double-buffered, so Q^T (r - alpha Hp)[idx] is formed from the old buffer in the same phase as the update;
//  * the projections' subtractions are done per node through an inverse map (dof -> row of q), fused with the
//    preconditioner, |P r|^2, the final z and r.z;
//  * H p is carried by the recurrence Hp = Hz + beta Hp, so the product of z follows the reductions directly.
// the correction (Q w)[j] for this lane's dof j, computed cooperatively by the warp for each touched dof in it
// (lane-strided, coalesced rows of q, shuffle-reduced); all 32 lanes must call it together
__device__ __forceinline__ double warp_corr(const PcgpArgs& a, int j, bool ok, const double* w) {
  const int lane = threadIdx.x & 31;
  const int t = ok ? a.tinv[j] : -1;
  unsigned m = __ballot_sync(0xffffffffu, t >= 0);
  double mine = 0.0;
  while (m) {
    const int src = __ffs(m) - 1;
    m &= m - 1;
    const int ts = __shfl_sync(0xffffffffu, t, src);
    const double* qt = a.q + (long long)ts * a.Rp;
    double s = 0.0;
    for (int r = lane; r < a.R; r += 32) s += qt[r] * w[r];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == src) mine = s;
  }
  return mine;
}

template <bool MG>
__device__ __forceinline__ void pcgp5_kernel_t(PcgpArgs a) {
  cg::grid_group grid = cg::this_grid();
  a.T = a.counts[0];
  a.R = a.counts[1];
  const long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long v = tid; v < a.n; v += stride)
    for (int i = 0; i < 3; ++i) {
      a.x[3 * v + i] = 0.0;
      a.r[3 * v + i] = a.b[3 * v + i];
      a.tinv[3 * v + i] = -1;
    }
  grid.sync();
  for (long long t = tid; t < a.T; t += stride) a.tinv[a.idx[t]] = (int)t;
  project_v(a, grid, a.r, tid, stride);  // r0 = P b (its first sync also orders the tinv writes)
  precondition<MG>(a, grid, a.r, a.z, tid, stride);
  project_v(a, grid, a.z, tid, stride);  // z0 = P M P r0 (r0 is projected)
  double bb = 0.0, rz0 = 0.0;
  for (long long v = tid; v < a.n; v += stride)
    for (int i = 0; i < 3; ++i) {
      const double r = a.r[3 * v + i], z = a.z[3 * v + i];
      a.p[3 * v + i] = z;
      bb += r * r;
      rz0 += r * z;
    }
  grid_sum(bb, a.S + 12);
  grid_sum(rz0, a.S + 13);
  grid.sync();
  double pap0 = 0.0;
  for (long long v = tid; v < a.n; v += stride) {
    pcg_product(a, a.p, (int)v, a.ap + 3 * v);
    for (int i = 0; i < 3; ++i) pap0 += a.p[3 * v + i] * a.ap[3 * v + i];
  }
  grid_sum(pap0, a.S + 10);  // slot(-1)[2] = S + 4 * 2 + 2, read as sp[2] at k = 0
  grid.sync();
  const double bnorm = sqrt(a.S[12]);
  const double rtol = a.rtol[0];
  double rz = a.S[13];
  double rnorm = bnorm;
  double* rc = a.r;   // current residual buffer
  double* rn = a.r2;  // next
  int k = 0;
  while (rnorm > rtol * bnorm && k < a.maxiter && rz > 0.0) {
    double* sp = a.S + 4 * ((k + 2) % 3);  // slot(k - 1): this iteration's p.Hp
    double* sk = a.S + 4 * (k % 3);        // slot(k): r.z and |P r|^2 of this iteration, p.Hp for the next
    if (tid == 0) {
      double* o = a.S + 4 * ((k + 1) % 3);
      o[0] = o[1] = o[2] = 0.0;
    }
    const double pap = sp[2];
    const double alpha = pap > 0.0 ? rz / pap : 0.0;
    // A: x, the next residual, and w = Q^T rn[idx] from the old buffer (no sync needed in between)
    for (long long v = tid; v < a.n; v += stride)
      for (int i = 0; i < 3; ++i) {
        a.x[3 * v + i] += alpha * a.p[3 * v + i];
        rn[3 * v + i] = rc[3 * v + i] - alpha * a.ap[3 * v + i];
      }
    if (a.wproj) {  // warp per column, lanes over t (iteration 237; serial over t: 128 threads busy at R = 128)
      const int ln = threadIdx.x & 31;
      for (long long r = tid >> 5; r < a.R; r += stride >> 5) {
        double s = 0.0;
        for (int t = ln; t < a.T; t += 32) {
          const int j = a.idx[t];
          s += a.q[(long long)t * a.Rp + r] * (rc[j] - alpha * a.ap[j]);
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (ln == 0) a.w[r] = s;
      }
    } else {
      for (long long r = tid; r < a.R; r += stride) {
        double s = 0.0;
        for (int t = 0; t < a.T; ++t) {
          const int j = a.idx[t];
          s += a.q[(long long)t * a.Rp + r] * (rc[j] - alpha * a.ap[j]);
        }
        a.w[r] = s;
      }
    }
    grid.sync();
    // B: tmp = P rn per node, |P rn|^2, z = M tmp (before its projection)
    double rr = 0.0;
    const long long lane = threadIdx.x & 31;
    for (long long v0 = tid - lane; v0 < a.n; v0 += stride) {  // warp-aligned: all lanes iterate together
      const long long v = v0 + lane;
      const bool ok = v < a.n;
      for (int i = 0; i < 3; ++i) {
        const int j = ok ? 3 * (int)v + i : 0;
        const double c = a.R > 0 ? warp_corr(a, j, ok, a.w) : 0.0;
        if (ok) {
          const double t = rn[j] - c;
          a.tmp[j] = t;
          rr += t * t;
        }
      }
      if (!MG && ok) precond_v(a, v, a.tmp, a.z);
    }
    grid.sync();
    if (MG) vcycle(a, grid, a.tmp, a.z, tid, stride);  // z = V P rn (ends with a sync)
    // C: w2 = Q^T z[idx]
    if (a.wproj) {
      const int ln = threadIdx.x & 31;
      for (long long r = tid >> 5; r < a.R; r += stride >> 5) {
        double s = 0.0;
        for (int t = ln; t < a.T; t += 32) s += a.q[(long long)t * a.Rp + r] * a.z[a.idx[t]];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (ln == 0) a.w2[r] = s;
      }
    } else {
      for (long long r = tid; r < a.R; r += stride) {
        double s = 0.0;
        for (int t = 0; t < a.T; ++t) s += a.q[(long long)t * a.Rp + r] * a.z[a.idx[t]];
        a.w2[r] = s;
      }
    }
    if (a.R > 0) grid.sync();
    // D: z = P z, r.z
    double rzn = 0.0;
    for (long long v0 = tid - lane; v0 < a.n; v0 += stride) {
      const long long v = v0 + lane;
      const bool ok = v < a.n;
      for (int i = 0; i < 3; ++i) {
        const int j = ok ? 3 * (int)v + i : 0;
        const double c = a.R > 0 ? warp_corr(a, j, ok, a.w2) : 0.0;
        if (ok) {
          const double z = a.z[j] - c;
          a.z[j] = z;
          rzn += rn[j] * z;
        }
      }
    }
    grid_sum(rzn, sk + 0);
    grid_sum(rr, sk + 1);
    grid.sync();
    const double rz_new = pap > 0.0 ? sk[0] : 0.0;
    rnorm = sqrt(sk[1]);
    const double beta = rz_new / (rz > 0.0 ? rz : 1.0);
    rz = rz_new;
    ++k;
    double* t_ = rc; rc = rn; rn = t_;
    if (!(rnorm > rtol * bnorm && k < a.maxiter && rz > 0.0)) break;
    // E: Hz, then p = z + beta p, Hp = Hz + beta Hp, p.Hp
    double papn = 0.0;
    auto upd = [&](long long v, const double* hz) {
      for (int i = 0; i < 3; ++i) {
        const double pn = a.z[3 * v + i] + beta * a.p[3 * v + i];
        const double apn = hz[i] + beta * a.ap[3 * v + i];
        a.p[3 * v + i] = pn;
        a.ap[3 * v + i] = apn;
        papn += pn * apn;
      }
    };
    if (a.grp == 4 && !a.vals32) {
      for_rows<4>(a.n, tid, stride, [&](long long v, bool ok, int sub) {
        double hz[3];
        row_product_g<4>(a.vals, a.rowptr, a.cols, a.free, a.z, v, ok, sub, hz);
        if (ok && sub == 0) upd(v, hz);
      });
    } else {
      for (long long v = tid; v < a.n; v += stride) {
        double hz[3];
        pcg_product(a, a.z, (int)v, hz);
        upd(v, hz);
      }
    }
    grid_sum(papn, sk + 2);
    grid.sync();
  }
  if (tid == 0) a.iters[0] = k;
}

__global__ void pcgp5_kernel(PcgpArgs a) { pcgp5_kernel_t<false>(a); }
__global__ void pcgp5_mg_kernel(PcgpArgs a) { pcgp5_kernel_t<true>(a); }

static ffi::Error PcgpImpl(cudaStream_t stream, int32_t maxiter, ffi::Buffer<ffi::F64> rtol, ffi::Buffer<ffi::S32> counts,
                           ffi::Buffer<ffi::F64> b, ffi::Buffer<ffi::F64> vals, ffi::Buffer<ffi::S32> rowptr,
                           ffi::Buffer<ffi::S32> cols, ffi::Buffer<ffi::F64> jinv, ffi::Buffer<ffi::F64> free,
                           ffi::Buffer<ffi::S32> idx, ffi::Buffer<ffi::F64> q, ffi::Buffer<ffi::F32> vals32,
                           ffi::ResultBuffer<ffi::F64> x, ffi::ResultBuffer<ffi::S32> iters,
                           ffi::ResultBuffer<ffi::F64> work) {
  PcgpArgs a;
  a.vals32 = vals32.element_count() == vals.element_count() ? vals32.typed_data() : nullptr;
  // warp-per-column projection phase 1: default since iteration 212 (window -4 to -9 % on tri_build22, linbox01);
  // DIFF_VBD_PCGP_SERIALPROJ=1 restores the thread-per-column loop
  static const bool wproj = getenv("DIFF_VBD_PCGP_SERIALPROJ") == nullptr;
  a.wproj = wproj ? 1 : 0;
  a.n = (int)free.element_count();
  a.maxiter = maxiter;
  static const int grp = getenv("DIFF_VBD_PCGP_GRP") ? atoi(getenv("DIFF_VBD_PCGP_GRP")) : 1;  // opt-in (iteration 237)
  a.grp = grp;
  // opt-in (DIFF_VBD_PCGP_LEAN=1): not faster beyond the run-to-run spread in the window (iteration 193)
  static const bool lean = getenv("DIFF_VBD_PCGP_LEAN") != nullptr;
  a.fullproj = lean ? 0 : 1;
  // default since iteration 208 (66 against 77 us per CG iteration at h = 1/32); DIFF_VBD_PCGP_FULLAP=1 restores the
  // projection of H p and its grid syncs
  static const bool fullap = getenv("DIFF_VBD_PCGP_FULLAP") != nullptr;
  a.noap = fullap ? 0 : 1;
  a.rtol = rtol.typed_data();
  a.counts = counts.typed_data();
  a.T = a.R = 0;
  const long long tp = (long long)idx.element_count();
  a.Rp = tp > 0 ? (int)(q.element_count() / tp) : 0;
  a.b = b.typed_data(); a.vals = vals.typed_data(); a.jinv = jinv.typed_data(); a.free = free.typed_data();
  a.q = q.typed_data(); a.rowptr = rowptr.typed_data(); a.cols = cols.typed_data(); a.idx = idx.typed_data();
  a.x = x->typed_data();
  double* wk = work->typed_data();
  const long long n3 = 3LL * a.n;
  a.r = wk; a.z = wk + n3; a.p = wk + 2 * n3; a.ap = wk + 3 * n3; a.tmp = wk + 4 * n3; a.S = wk + 5 * n3;
  a.w = wk + 5 * n3 + 16;
  // pcgp5 workspace after w: w2 (Rp), r2 (3n), tinv (3n ints in 2n doubles)
  a.w2 = a.w + a.Rp;
  a.r2 = a.w2 + a.Rp;
  a.tinv = reinterpret_cast<int*>(a.r2 + n3);
  a.iters = iters->typed_data();
  static const bool sync5 = getenv("DIFF_VBD_PCGP_SYNC5") != nullptr;  // opt-in until timed (iteration 210)
  cudaMemsetAsync(a.S, 0, 16 * sizeof(double), stream);
  int device, sms, per_sm;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  const int tpb = 256;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, sync5 ? (const void*)pcgp5_kernel : (const void*)pcgp_kernel,
                                                tpb, 0);
  int blocks = sms * per_sm;
  const int need = (int)((a.n + tpb - 1) / tpb);
  const int need_t = (int)((32LL * tp + tpb - 1) / tpb);  // padded count: an upper bound of the real T
  const int want = need > need_t ? need : need_t;
  if (want < blocks) blocks = want > 0 ? want : 1;
  void* params[] = {&a};
  cudaError_t err = cudaLaunchCooperativeKernel(sync5 ? (void*)pcgp5_kernel : (void*)pcgp_kernel, blocks, tpb, params,
                                                0, stream);
  if (err == cudaSuccess) err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriPcgp, PcgpImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<int32_t>("maxiter")
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

// tri_pcgp_mg (iteration 236): tri_pcgp's projected PCG (fullproj, noap as the default) preconditioned by one fused
// V-cycle per iteration (pcgp_mg_kernel). Extra inputs: the 2h operator (vals2, rowptr2, cols2, jinv2), the four
// transfers as padded rows (index, weight) and the dense 4h inverse. ``mgwork``: 6n + 12 n2 + 6 n4 doubles, + 64 for
// the phase timer.
static ffi::Error PcgpMgImpl(cudaStream_t stream, int32_t maxiter, double omega, int32_t n4, ffi::Buffer<ffi::F64> rtol,
                             ffi::Buffer<ffi::S32> counts, ffi::Buffer<ffi::F64> b, ffi::Buffer<ffi::F64> vals,
                             ffi::Buffer<ffi::S32> rowptr, ffi::Buffer<ffi::S32> cols, ffi::Buffer<ffi::F64> jinv,
                             ffi::Buffer<ffi::F64> free, ffi::Buffer<ffi::S32> idx, ffi::Buffer<ffi::F64> q,
                             ffi::Buffer<ffi::F64> vals2, ffi::Buffer<ffi::S32> rowptr2, ffi::Buffer<ffi::S32> cols2,
                             ffi::Buffer<ffi::F64> jinv2, ffi::Buffer<ffi::S32> p_i, ffi::Buffer<ffi::F64> p_w,
                             ffi::Buffer<ffi::S32> pt_i, ffi::Buffer<ffi::F64> pt_w, ffi::Buffer<ffi::S32> t_i,
                             ffi::Buffer<ffi::F64> t_w, ffi::Buffer<ffi::S32> tt_i, ffi::Buffer<ffi::F64> tt_w,
                             ffi::Buffer<ffi::F64> a4inv, ffi::Buffer<ffi::F32> a4inv32, ffi::ResultBuffer<ffi::F64> x,
                             ffi::ResultBuffer<ffi::S32> iters, ffi::ResultBuffer<ffi::F64> work,
                             ffi::ResultBuffer<ffi::F64> mgwork) {
  PcgpArgs a;
  a.vals32 = nullptr;
  a.wproj = 1;
  a.n = (int)free.element_count();
  a.maxiter = maxiter;
  static const int grp = getenv("DIFF_VBD_PCGP_GRP") ? atoi(getenv("DIFF_VBD_PCGP_GRP")) : 1;
  a.grp = grp;
  a.fullproj = 1;
  static const bool fullap = getenv("DIFF_VBD_PCGP_FULLAP") != nullptr;
  a.noap = fullap ? 0 : 1;
  a.rtol = rtol.typed_data();
  a.counts = counts.typed_data();
  a.T = a.R = 0;
  const long long tp = (long long)idx.element_count();
  a.Rp = tp > 0 ? (int)(q.element_count() / tp) : 0;
  a.b = b.typed_data(); a.vals = vals.typed_data(); a.jinv = jinv.typed_data(); a.free = free.typed_data();
  a.q = q.typed_data(); a.rowptr = rowptr.typed_data(); a.cols = cols.typed_data(); a.idx = idx.typed_data();
  a.x = x->typed_data();
  double* wk = work->typed_data();
  const long long n3 = 3LL * a.n;
  a.r = wk; a.z = wk + n3; a.p = wk + 2 * n3; a.ap = wk + 3 * n3; a.tmp = wk + 4 * n3; a.S = wk + 5 * n3;
  a.w = wk + 5 * n3 + 16;
  a.w2 = a.w + a.Rp; a.r2 = a.w2 + a.Rp; a.tinv = reinterpret_cast<int*>(a.r2 + n3);
  a.iters = iters->typed_data();
  MgArgs& m = a.mg;
  m.n2 = (int)(jinv2.element_count() / 9);
  const bool inv32 = a4inv32.element_count() > 0;
  const long long ninv = inv32 ? (long long)a4inv32.element_count() : (long long)a4inv.element_count();
  const long long n43 = 3LL * n4;
  if (n4 <= 0 || ninv % n43 != 0 || ninv / n43 < n43 || m.n2 == 0 || a.n == 0)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "tri_pcgp_mg: bad multigrid shapes");
  m.n4 = n4;
  m.ld = ninv / n43;
  m.wp = (int)(p_i.element_count() / a.n);
  m.wpt = (int)(pt_i.element_count() / m.n2);
  m.wt = (int)(t_i.element_count() / m.n2);
  m.wtt = (int)(tt_i.element_count() / m.n4);
  m.omega = omega;
  m.vals2 = vals2.typed_data(); m.jinv2 = jinv2.typed_data(); m.a4inv = a4inv.typed_data();
  m.a4inv32 = inv32 ? a4inv32.typed_data() : nullptr;
  m.rowptr2 = rowptr2.typed_data(); m.cols2 = cols2.typed_data();
  m.p_i = p_i.typed_data(); m.pt_i = pt_i.typed_data(); m.t_i = t_i.typed_data(); m.tt_i = tt_i.typed_data();
  m.p_w = p_w.typed_data(); m.pt_w = pt_w.typed_data(); m.t_w = t_w.typed_data(); m.tt_w = tt_w.typed_data();
  double* mw = mgwork->typed_data();
  const long long c3 = 3LL * m.n2, f3 = 3LL * m.n4;
  m.xs = mw; m.t = mw + n3; m.rc = mw + 2 * n3; m.y = m.rc + c3; m.y2 = m.y + c3; m.t2 = m.y2 + c3;
  m.r4 = m.t2 + c3; m.z4 = m.r4 + f3;
  static const bool prof = getenv("DIFF_VBD_PCGP_MG_PROF") != nullptr;
  m.prof = nullptr;
  if (prof && (long long)mgwork->element_count() >= 2 * n3 + 4 * c3 + 2 * f3 + 64) {
    m.prof = reinterpret_cast<unsigned long long*>(m.z4 + f3);
    cudaMemsetAsync(m.prof, 0, 64 * sizeof(unsigned long long), stream);
  }
  cudaMemsetAsync(a.S, 0, 16 * sizeof(double), stream);
  int device, sms, per_sm;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  const int tpb = 256;
  // DIFF_VBD_PCGP_MG_SYNC5: the 5-sync skeleton of pcgp5 (projections fused per node; 3 syncs fewer per iteration)
  static const bool sync5 = getenv("DIFF_VBD_PCGP_MG_SYNC5") != nullptr;
  const void* kern = sync5 ? (const void*)pcgp5_mg_kernel : (const void*)pcgp_mg_kernel;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, tpb, 0);
  int blocks = sms * per_sm;
  const long long need = (a.n + tpb - 1) / tpb;
  const long long need_t = (32LL * tp + tpb - 1) / tpb;
  const long long need_4 = (32LL * n43 + tpb - 1) / tpb;  // a warp per row of the dense 4h inverse
  long long want = need > need_t ? need : need_t;
  if (need_4 > want) want = need_4;
  if (want < blocks) blocks = want > 0 ? (int)want : 1;
  void* params[] = {&a};
  // DIFF_VBD_PCGP_MG_L2PIN (opt-in, iteration 237): keep A4^-1 in L2 with an access-policy window on the launch. The
  // dense 4h product read it from DRAM every cycle (26 us at h = 1/32 for 24 MB in float32): the fine and coarse
  // values and vectors evict it between cycles. Launched by cudaLaunchKernelEx so the window and the cooperative
  // attribute are kernel-node attributes (kept by CUDA-graph capture).
  static const bool l2pin = getenv("DIFF_VBD_PCGP_MG_L2PIN") != nullptr;
  cudaError_t err;
  if (l2pin) {
    static size_t persist = 0, maxwin = 0;
    if (persist == 0) {
      int p_ = 0, w_ = 0;
      cudaDeviceGetAttribute(&p_, cudaDevAttrMaxPersistingL2CacheSize, device);
      cudaDeviceGetAttribute(&w_, cudaDevAttrMaxAccessPolicyWindowSize, device);
      persist = (size_t)p_;
      maxwin = (size_t)w_;
      cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist);
    }
    const size_t bytes = (size_t)ninv * (inv32 ? sizeof(float) : sizeof(double));
    const size_t win = bytes < maxwin ? bytes : maxwin;
    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;
    attrs[1].id = cudaLaunchAttributeAccessPolicyWindow;
    attrs[1].val.accessPolicyWindow.base_ptr = inv32 ? (void*)m.a4inv32 : (void*)m.a4inv;
    attrs[1].val.accessPolicyWindow.num_bytes = win;
    attrs[1].val.accessPolicyWindow.hitRatio = win > 0 ? (float)(persist < win ? (double)persist / win : 1.0) : 0.0f;
    attrs[1].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attrs[1].val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(tpb);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    err = cudaLaunchKernelExC(&cfg, kern, params);
  } else {
    err = cudaLaunchCooperativeKernel((void*)kern, blocks, tpb, params, 0, stream);
  }
  if (err == cudaSuccess) err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriPcgpMg, PcgpMgImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<int32_t>("maxiter")
                                  .Attr<double>("omega")
                                  .Attr<int32_t>("n4")
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});


// ---- constraint blocks: sum_m w_m (J_m^T n_m)(n_m^T J_m) for listed constraint points (padded with w = 0) -------
__global__ void cblocks_kernel(const int* pts, const double* nrm, const double* wgt, int m, const int* knodes,
                               const double* kbasis, const int* kelem, const int* slots, double* vals) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  const double w = wgt[i];
  if (w == 0.0) return;
  const int s = pts[i];
  const double n0 = nrm[3 * i], n1 = nrm[3 * i + 1], n2 = nrm[3 * i + 2];
  const double nn[9] = {n0 * n0, n0 * n1, n0 * n2, n1 * n0, n1 * n1, n1 * n2, n2 * n0, n2 * n1, n2 * n2};
  const int e8 = 64 * kelem[s];
  for (int a = 0; a < 8; ++a)
    for (int c = 0; c < 8; ++c) {
      const double bb = w * kbasis[8 * s + a] * kbasis[8 * s + c];
      if (bb == 0.0) continue;
      double* out = vals + 9LL * slots[e8 + 8 * a + c];
      for (int k = 0; k < 9; ++k)
        if (nn[k] != 0.0) atomicAdd(out + k, bb * nn[k]);
    }
}

static ffi::Error CblocksImpl(cudaStream_t stream, ffi::Buffer<ffi::S32> pts, ffi::Buffer<ffi::F64> nrm,
                              ffi::Buffer<ffi::F64> wgt, ffi::Buffer<ffi::S32> knodes, ffi::Buffer<ffi::F64> kbasis,
                              ffi::Buffer<ffi::S32> kelem, ffi::Buffer<ffi::S32> slots,
                              ffi::ResultBuffer<ffi::F64> vals) {
  const int m = (int)pts.element_count();
  cudaMemsetAsync(vals->typed_data(), 0, sizeof(double) * vals->element_count(), stream);
  if (m > 0)
    cblocks_kernel<<<(m + 127) / 128, 128, 0, stream>>>(pts.typed_data(), nrm.typed_data(), wgt.typed_data(), m,
                                                        knodes.typed_data(), kbasis.typed_data(), kelem.typed_data(),
                                                        slots.typed_data(), vals->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriCblocks, CblocksImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

// ---------------------------------------------------------------------------------------------------------------
// Stage 5: the working set's small factorisation (2026-12-17 amendment). For the symmetric PSD Gram matrix
// G = A A^T on the t touched dofs (padded T x T, padding rows zero): pivoted Cholesky G = L L^T with rank r (stop
// when the largest remaining Schur diagonal is <= tol x the largest diagonal of G), then L^T L = R~ R~^T (R~ lower)
// and Q = L R~^{-T} (orthonormal basis of range(G) = range(A) on the touched dofs), W = L (L^T L)^{-1} = Q R~^{-1},
// so that the projector is Q Q^T and G^+ = W W^T. Q and W are T x T row-major with columns >= r zero.
// L^T L has the nonzero eigenvalues of G, so the conditioning is that of the eigendecomposition it replaces.

__device__ __forceinline__ void argmax_merge(double& bv, int& bi, double ov, int oi) {
  if (ov > bv || (ov == bv && oi < bi)) {
    bv = ov;
    bi = oi;
  }
}

// One block; thread t owns rows i = t, t + nt, ... One __syncthreads per pivot: every thread reduces the warp
// winners itself (double-buffered), and reads row p of L from global memory written before the previous sync.
// (Tried 2026-12-17: S lanes per row with a row-major copy of L, S = 2..16; slower at every size, the pivot loop
// is latency-bound.)
__global__ void pchol_kernel(const double* G, int T, double tol, double* Lc, int* rank_out) {
  extern __shared__ double sh[];
  double* d = sh;            // T remaining Schur diagonal (owner-only access)
  int* piv = (int*)(sh + T);  // T pivot flags (owner-only access)
  __shared__ double red_v[2][32];
  __shared__ int red_i[2][32];
  const int tid = threadIdx.x, nt = blockDim.x, nw = (nt + 31) / 32;
  double bv = -1.0;
  int bi = T;
  for (int i = tid; i < T; i += nt) {
    d[i] = G[(long long)i * T + i];
    piv[i] = 0;
    argmax_merge(bv, bi, d[i], i);
  }
  int buf = 0;
  double dmax0 = 0.0;
  int r = 0;
  for (int k = 0; k <= T; ++k) {
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_down_sync(0xffffffffu, bv, o),
                                                  __shfl_down_sync(0xffffffffu, bi, o));
    if ((tid & 31) == 0) {
      red_v[buf][tid >> 5] = bv;
      red_i[buf][tid >> 5] = bi;
    }
    __syncthreads();
    double pv = red_v[buf][0];
    int p = red_i[buf][0];
    for (int w = 1; w < nw; ++w) argmax_merge(pv, p, red_v[buf][w], red_i[buf][w]);
    buf ^= 1;
    if (k == 0) dmax0 = pv;
    if (k == T || p >= T || !(pv > tol * dmax0) || !(pv > 0.0)) break;
    const double sq = sqrt(pv);
    bv = -1.0;
    bi = T;
    for (int i = tid; i < T; i += nt) {
      double l;
      if (i == p) {
        l = sq;
        piv[i] = 1;
      } else if (piv[i]) {
        l = 0.0;
      } else {
        double c = G[(long long)p * T + i];  // G symmetric: row p reads coalesced
        for (int j = 0; j < k; ++j) c -= Lc[(long long)j * T + i] * Lc[(long long)j * T + p];
        l = c / sq;
        d[i] -= l * l;
        argmax_merge(bv, bi, d[i], i);
      }
      Lc[(long long)k * T + i] = l;
    }
    r = k + 1;
  }
  if (tid == 0) *rank_out = r;
}

// Blocked right-looking variant (iteration 183): the single-block kernel above is bound by its left-looking dot
// products of length k per row and pivot (rank^2 T on one SM: ~10.9 ms at T = 1024, 49 s of a 60 s h = 1/32 landing
// step, iteration 182). Here a panel kernel (one block) takes up to PCHOL_NB pivots against the trailing Schur
// complement S (inner products of length < PCHOL_NB), then a tiled kernel over all SMs subtracts the panel's outer
// product from S. Same pivot rule and stop test. State lives in device memory, so the fixed launch sequence (one
// panel and one update per PCHOL_NB columns) needs no host read and stays command-buffer compatible.
#define PCHOL_NB 32
struct PcholState {
  int k0;       // pivots taken so far
  int kp;       // pivots taken by the last panel
  int done;     // stop test met
  int pad;
  double dmax0; // largest diagonal of G
};

__global__ void pchol_init_kernel(const double* G, int T, double* S, double* d, int* piv, PcholState* st,
                                  double* Lzero) {
  const long long n = (long long)T * T;
  for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (long long)gridDim.x * blockDim.x) {
    S[e] = G[e];
    if (Lzero) Lzero[e] = 0.0;  // tri_pchol_l: rows of L beyond the rank stay zero
    if (e % (T + 1) == 0) {
      const int i = (int)(e / T);
      d[i] = G[e];
      piv[i] = 0;
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    st->k0 = 0;
    st->kp = 0;
    st->done = 0;
    st->dmax0 = -1.0;
  }
}

// one block: up to PCHOL_NB pivots from S (the Schur complement after st->k0 pivots); d holds its current diagonal
__global__ void __launch_bounds__(1024) pchol_panel_kernel(const double* S, int T, double tol, double* Lc, double* d, int* piv,
                                   PcholState* st, int* rank_out) {
  if (st->done) return;
  __shared__ double red_v[2][32];
  __shared__ int red_i[2][32];
  const int tid = threadIdx.x, nt = blockDim.x, nw = (nt + 31) / 32;
  const int k0 = st->k0;
  double dmax0 = st->dmax0;
  double bv = -1.0;
  int bi = T;
  for (int i = tid; i < T; i += nt)
    if (!piv[i]) argmax_merge(bv, bi, d[i], i);
  int buf = 0, kp = 0, done = 0;
  for (int jj = 0; jj <= PCHOL_NB; ++jj) {
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_down_sync(0xffffffffu, bv, o),
                                                  __shfl_down_sync(0xffffffffu, bi, o));
    if ((tid & 31) == 0) {
      red_v[buf][tid >> 5] = bv;
      red_i[buf][tid >> 5] = bi;
    }
    __syncthreads();
    double pv = red_v[buf][0];
    int p = red_i[buf][0];
    for (int w = 1; w < nw; ++w) argmax_merge(pv, p, red_v[buf][w], red_i[buf][w]);
    buf ^= 1;
    if (jj == PCHOL_NB) break;  // panel full: the next panel starts from the updated S
    const int k = k0 + jj;
    if (k == 0) dmax0 = pv;
    if (k == T || p >= T || !(pv > tol * dmax0) || !(pv > 0.0)) {
      done = 1;
      break;
    }
    const double sq = sqrt(pv);
    bv = -1.0;
    bi = T;
    for (int i = tid; i < T; i += nt) {
      double l;
      if (i == p) {
        l = sq;
        piv[i] = 1;
      } else if (piv[i]) {
        l = 0.0;
      } else {
        double c = S[(long long)p * T + i];  // S symmetric: row p reads coalesced
        for (int j = k0; j < k; ++j) c -= Lc[(long long)j * T + i] * Lc[(long long)j * T + p];
        l = c / sq;
        d[i] -= l * l;
        argmax_merge(bv, bi, d[i], i);
      }
      Lc[(long long)k * T + i] = l;
    }
    kp = jj + 1;
    // row p of L (Lc[j*T + p]) is written by its owner before the next iteration's __syncthreads
  }
  if (tid == 0) {
    st->kp = kp;
    st->k0 = k0 + kp;
    st->done = done || (k0 + kp >= T);
    st->dmax0 = dmax0;
    *rank_out = k0 + kp;
  }
}

// pchol_panel_kernel for T <= blockDim.x <= 512 (iteration 192): one row per thread, the row's panel entries in registers;
// the pivot row's owner publishes its entries through shared memory, so the per-row update is a register dot
// product instead of jj dependent global loads (~8 us per pivot at T = 512, iteration 190)
__global__ void __launch_bounds__(512) pchol_panel2_kernel(const double* S, int T, double tol, double* Lc, double* d,
                                                            int* piv, PcholState* st, int* rank_out) {
  if (st->done) return;
  __shared__ double red_v[2][32];
  __shared__ int red_i[2][32];
  __shared__ double prow[PCHOL_NB];
  const int tid = threadIdx.x, nt = blockDim.x, nw = (nt + 31) / 32;
  const int k0 = st->k0;
  double dmax0 = st->dmax0;
  const bool own = tid < T;
  const int i = tid;
  bool mine_piv = own && piv[i];
  double di = own ? d[i] : 0.0;
  double lr[PCHOL_NB];
#pragma unroll
  for (int j = 0; j < PCHOL_NB; ++j) lr[j] = 0.0;
  double bv = -1.0;
  int bi = T;
  if (own && !mine_piv) argmax_merge(bv, bi, di, i);
  int buf = 0, kp = 0, done = 0;
  for (int jj = 0; jj <= PCHOL_NB; ++jj) {
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_down_sync(0xffffffffu, bv, o),
                                                  __shfl_down_sync(0xffffffffu, bi, o));
    if ((tid & 31) == 0) {
      red_v[buf][tid >> 5] = bv;
      red_i[buf][tid >> 5] = bi;
    }
    __syncthreads();
    double pv = red_v[buf][0];
    int p = red_i[buf][0];
    for (int w = 1; w < nw; ++w) argmax_merge(pv, p, red_v[buf][w], red_i[buf][w]);
    buf ^= 1;
    if (jj == PCHOL_NB) break;
    const int k = k0 + jj;
    if (k == 0) dmax0 = pv;
    if (k == T || p >= T || !(pv > tol * dmax0) || !(pv > 0.0)) {
      done = 1;
      break;
    }
    if (tid == p) {
#pragma unroll
      for (int j = 0; j < PCHOL_NB; ++j) prow[j] = lr[j];
    }
    __syncthreads();
    const double sq = sqrt(pv);
    bv = -1.0;
    bi = T;
    if (own) {
      double l;
      if (i == p) {
        l = sq;
        mine_piv = true;
        piv[i] = 1;
      } else if (mine_piv) {
        l = 0.0;
      } else {
        double c = S[(long long)p * T + i];
#pragma unroll
        for (int j = 0; j < PCHOL_NB; ++j) c -= lr[j] * prow[j];  // entries beyond jj are zero on both sides
        l = c / sq;
        di -= l * l;
        argmax_merge(bv, bi, di, i);
      }
#pragma unroll
      for (int j = 0; j < PCHOL_NB; ++j)
        if (j == jj) lr[j] = l;
      Lc[(long long)k * T + i] = l;
    }
    kp = jj + 1;
  }
  if (own) d[i] = di;
  if (tid == 0) {
    st->kp = kp;
    st->k0 = k0 + kp;
    st->done = done || (k0 + kp >= T);
    st->dmax0 = dmax0;
    *rank_out = k0 + kp;
  }
}

// pchol_panel_kernel spread over the grid (iteration 213, the default; DIFF_VBD_PCHOL_ONEPANEL=1 for the old one): the one-block panel costs
// ~9.7 us per pivot at T = 2048 (~310 us per 32-pivot panel, ~25 % of the window's kernel time, iteration 213), all on
// one SM. Here one row per thread, GPANEL_TPB rows per block, the row's panel entries in registers (as panel2). Per
// pivot: block argmax -> partials in global memory (double-buffered) -> one grid sync -> every block reduces the
// partials in the same order (same pivot and stop decision everywhere) and reads row p of L (written before the sync)
// into shared memory. Loads of data written in this launch bypass L1 (__ldcg).
#define GPANEL_TPB 64
#define GPANEL_PART 128
__global__ void __launch_bounds__(GPANEL_TPB) pchol_gpanel_kernel(const double* S, int T, double tol, double* Lc,
                                                                   double* d, int* piv, PcholState* st, int* rank_out,
                                                                   double* part_v, int* part_i) {
  if (st->done) return;  // the same value for every block: written by the previous launch
  cg::grid_group grid = cg::this_grid();
  __shared__ double red_v[GPANEL_TPB / 32];
  __shared__ int red_i[GPANEL_TPB / 32];
  __shared__ double prow[PCHOL_NB];
  __shared__ double s_pv;
  __shared__ int s_p;
  const int tid = threadIdx.x, nb = gridDim.x;
  const int i = blockIdx.x * GPANEL_TPB + tid;
  const bool own = i < T;
  const int k0 = st->k0;
  double dmax0 = st->dmax0;
  bool mine_piv = own && piv[i];
  double di = own ? d[i] : 0.0;
  double lr[PCHOL_NB];
#pragma unroll
  for (int j = 0; j < PCHOL_NB; ++j) lr[j] = 0.0;
  double bv = -1.0;
  int bi = T;
  if (own && !mine_piv) argmax_merge(bv, bi, di, i);
  int buf = 0, kp = 0, done = 0;
  for (int jj = 0; jj < PCHOL_NB; ++jj) {
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_down_sync(0xffffffffu, bv, o),
                                                  __shfl_down_sync(0xffffffffu, bi, o));
    if ((tid & 31) == 0) {
      red_v[tid >> 5] = bv;
      red_i[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      double v = red_v[0];
      int ix = red_i[0];
      for (int w = 1; w < GPANEL_TPB / 32; ++w) argmax_merge(v, ix, red_v[w], red_i[w]);
      part_v[buf * GPANEL_PART + blockIdx.x] = v;
      part_i[buf * GPANEL_PART + blockIdx.x] = ix;
    }
    grid.sync();
    if (tid < 32) {
      double v = -1.0;
      int ix = T;
      for (int b = tid; b < nb; b += 32)
        argmax_merge(v, ix, __ldcg(part_v + buf * GPANEL_PART + b), __ldcg(part_i + buf * GPANEL_PART + b));
      for (int o = 16; o > 0; o >>= 1) argmax_merge(v, ix, __shfl_down_sync(0xffffffffu, v, o),
                                                    __shfl_down_sync(0xffffffffu, ix, o));
      v = __shfl_sync(0xffffffffu, v, 0);
      ix = __shfl_sync(0xffffffffu, ix, 0);
      prow[tid] = (tid < jj && ix < T) ? __ldcg(Lc + (long long)(k0 + tid) * T + ix) : 0.0;
      if (tid == 0) {
        s_pv = v;
        s_p = ix;
      }
    }
    __syncthreads();
    buf ^= 1;
    const double pv = s_pv;
    const int p = s_p;
    const int k = k0 + jj;
    if (k == 0) dmax0 = pv;
    if (k == T || p >= T || !(pv > tol * dmax0) || !(pv > 0.0)) {
      done = 1;
      break;
    }
    const double sq = sqrt(pv);
    bv = -1.0;
    bi = T;
    if (own) {
      double l;
      if (i == p) {
        l = sq;
        mine_piv = true;
        piv[i] = 1;
      } else if (mine_piv) {
        l = 0.0;
      } else {
        double c = S[(long long)p * T + i];
#pragma unroll
        for (int j = 0; j < PCHOL_NB; ++j) c -= lr[j] * prow[j];  // prow is zero from jj on
        l = c / sq;
        di -= l * l;
        argmax_merge(bv, bi, di, i);
      }
#pragma unroll
      for (int j = 0; j < PCHOL_NB; ++j)
        if (j == jj) lr[j] = l;
      Lc[(long long)k * T + i] = l;
    }
    kp = jj + 1;
    __syncthreads();  // prow and s_pv are rewritten next pivot
  }
  if (own) d[i] = di;
  if (blockIdx.x == 0 && tid == 0) {
    st->kp = kp;
    st->k0 = k0 + kp;
    st->done = done || (k0 + kp >= T);
    st->dmax0 = dmax0;
    *rank_out = k0 + kp;
  }
}

// S -= L_panel L_panel^T over all T x T entries (rows/columns of pivots are not read again), 16 x 16 tiles
// A fixed grid walks the tiles: the launches after the stop test return at once (a full (T/16)^2 grid per launch
// cost ~6 ms per factorisation at T = 2048 with rank ~134, iteration 183).
#define PCHOL_UPDATE_GRID 512
__global__ void pchol_update_kernel(double* S, int T, const double* Lc, const PcholState* st) {
  if (st->done) return;
  const int kp = st->kp, j0 = st->k0 - kp;
  __shared__ double ta[PCHOL_NB][16], tb[PCHOL_NB][16];
  const int ty = threadIdx.y, tx = threadIdx.x;
  const int nt16 = (T + 15) / 16;
  for (int tile = blockIdx.x; tile < nt16 * nt16; tile += gridDim.x) {
    const int a0 = (tile / nt16) * 16, b0 = (tile % nt16) * 16;
    __syncthreads();
    for (int e = ty * 16 + tx; e < PCHOL_NB * 16; e += 256) {
      const int j = e / 16, c = e % 16;
      ta[j][c] = (j < kp && a0 + c < T) ? Lc[(long long)(j0 + j) * T + a0 + c] : 0.0;
      tb[j][c] = (j < kp && b0 + c < T) ? Lc[(long long)(j0 + j) * T + b0 + c] : 0.0;
    }
    __syncthreads();
    const int a = a0 + ty, b = b0 + tx;
    if (a < T && b < T) {
      double acc = 0.0;
      for (int j = 0; j < kp; ++j) acc += ta[j][ty] * tb[j][tx];
      S[(long long)a * T + b] -= acc;
    }
  }
}

// M = L^T L (r x r, row-major with stride T), 16 x 16 tiles
__global__ void ltl_kernel(const double* Lc, int T, const int* rank, double* M) {
  const int r = *rank;
  const int a0 = blockIdx.y * 16, b0 = blockIdx.x * 16;
  if (a0 >= r || b0 >= r || b0 > a0 + 15) return;
  __shared__ double ta[16][17], tb[16][17];
  const int ty = threadIdx.y, tx = threadIdx.x;
  double acc = 0.0;
  for (int i0 = 0; i0 < T; i0 += 16) {
    ta[ty][tx] = (a0 + ty < r && i0 + tx < T) ? Lc[(long long)(a0 + ty) * T + i0 + tx] : 0.0;
    tb[ty][tx] = (b0 + ty < r && i0 + tx < T) ? Lc[(long long)(b0 + ty) * T + i0 + tx] : 0.0;
    __syncthreads();
    for (int i = 0; i < 16; ++i) acc += ta[ty][i] * tb[tx][i];
    __syncthreads();
  }
  const int a = a0 + ty, b = b0 + tx;
  if (a < r && b < r) {
    M[(long long)a * T + b] = acc;
    M[(long long)b * T + a] = acc;
  }
}

// in-place lower Cholesky of M (r x r, stride T): M = R~ R~^T, left-looking, one __syncthreads per column
__global__ void chol_kernel(double* M, int T, const int* rank) {
  const int r = *rank;
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int k = 0; k < r; ++k) {
    double s = M[(long long)k * T + k];
    for (int j = 0; j < k; ++j) {
      const double v = M[(long long)k * T + j];
      s -= v * v;
    }
    const double piv = sqrt(s > 0.0 ? s : 1e-300);
    for (int i = k + 1 + tid; i < r; i += nt) {
      double c = M[(long long)i * T + k];
      for (int j = 0; j < k; ++j) c -= M[(long long)i * T + j] * M[(long long)k * T + j];
      M[(long long)i * T + k] = c / piv;
    }
    __syncthreads();
    if (tid == 0) M[(long long)k * T + k] = piv;
  }
  __syncthreads();
}

// chol_kernel, right-looking (iteration 191): column k is scaled once into shared memory, then the whole block
// updates the trailing lower triangle; two __syncthreads per column instead of the left-looking kernel's k-long
// dependent dot per row and per diagonal (1.7 ms at rank ~150, 57-84 ms at rank 600-700, iteration 190)
#define CHOL2_MAX 4096
__global__ void chol2_kernel(double* M, int T, const int* rank) {
  __shared__ double col[CHOL2_MAX];
  __shared__ double spiv;
  const int r = *rank;
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int k = 0; k < r; ++k) {
    if (tid == 0) {
      const double s = M[(long long)k * T + k];
      const double piv = sqrt(s > 0.0 ? s : 1e-300);
      M[(long long)k * T + k] = piv;
      spiv = piv;
    }
    __syncthreads();
    const double inv = 1.0 / spiv;
    for (int i = k + 1 + tid; i < r; i += nt) {
      const double c = M[(long long)i * T + k] * inv;
      M[(long long)i * T + k] = c;
      col[i] = c;
    }
    __syncthreads();
    const int n = r - k - 1;
    // rows i = k + 1 + a, columns j = k + 1 + b <= i: a warp walks a row, so the accesses are coalesced
    const int warp = tid >> 5, nw = nt >> 5, lane = tid & 31;
    for (int a = warp; a < n; a += nw) {
      const int i = k + 1 + a;
      const double ci = col[i];
      double* row = M + (long long)i * T;
      for (int b = lane; b <= a; b += 32) row[k + 1 + b] -= ci * col[k + 1 + b];
    }
    __syncthreads();
  }
}

// X = R~^{-1} (lower) by a warp per column (iteration 191): x = R~^{-1} e_j by forward substitution, the dot of
// each row split over the lanes, the column kept in shared memory; entries outside the lower r x r part are zero
__global__ void trinv2_kernel(const double* R, int T, const int* rank, double* X) {
  extern __shared__ double xs_all[];
  const int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int j = blockIdx.x * (blockDim.x >> 5) + wib;
  if (j >= T) return;
  const int r = *rank;
  double* xs = xs_all + (long long)wib * T;
  for (int i = lane; i < T; i += 32)
    if (!(j < r && i < r && i >= j)) X[(long long)i * T + j] = 0.0;
  if (j >= r) return;
  for (int i = j; i < r; ++i) {
    const double* ri = R + (long long)i * T;
    double s = 0.0;
    for (int k = j + lane; k < i; k += 32) s += ri[k] * xs[k];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    const double x = (i == j) ? 1.0 / ri[i] : -s / ri[i];
    if (lane == 0) {
      xs[i] = x;
      X[(long long)i * T + j] = x;
    }
    __syncwarp();
  }
}

// X = R~^{-1} (lower), one thread per column; the upper part is zeroed
__global__ void trinv_kernel(const double* R, int T, const int* rank, double* X) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= T) return;
  const int r = *rank;
  for (int i = 0; i < T; ++i) {
    double x = 0.0;
    if (j < r && i < r && i >= j) {
      if (i == j) {
        x = 1.0 / R[(long long)j * T + j];
      } else {
        double s = 0.0;
        for (int k = j; k < i; ++k) s += R[(long long)i * T + k] * X[(long long)k * T + j];
        x = -s / R[(long long)i * T + i];
      }
    }
    X[(long long)i * T + j] = x;
  }
}

// C (T x T row-major) = A B with A(i,k) = A[i*as0 + k*as1], B(k,j) = B[k*bs0 + j*bs1], k < r; columns j >= r zero
__global__ void gemm_r_kernel(const double* A, long long as0, long long as1, const double* B, long long bs0,
                              long long bs1, int T, const int* rank, double* C) {
  const int r = *rank;
  __shared__ double ta[16][17], tb[16][17];
  const int ty = threadIdx.y, tx = threadIdx.x;
  const int i = blockIdx.y * 16 + ty, j = blockIdx.x * 16 + tx;
  double acc = 0.0;
  if (blockIdx.x * 16 < r) {
    for (int k0 = 0; k0 < r; k0 += 16) {
      ta[ty][tx] = (i < T && k0 + tx < r) ? A[i * as0 + (k0 + tx) * as1] : 0.0;
      tb[ty][tx] = (k0 + ty < r && j < r) ? B[(k0 + ty) * bs0 + j * bs1] : 0.0;
      __syncthreads();
      for (int k = 0; k < 16; ++k) acc += ta[ty][k] * tb[k][tx];
      __syncthreads();
    }
  }
  if (i < T && j < T) C[(long long)i * T + j] = (j < r) ? acc : 0.0;
}

static ffi::Error PcholImpl(cudaStream_t stream, double tol, ffi::Buffer<ffi::F64> G, ffi::ResultBuffer<ffi::F64> Q,
                            ffi::ResultBuffer<ffi::F64> W, ffi::ResultBuffer<ffi::S32> rank,
                            ffi::ResultBuffer<ffi::F64> work) {
  const int T = (int)G.dimensions()[0];
  if ((long long)work->element_count() < 3LL * T * T)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "tri_pchol: work must hold 3 T^2 doubles");
  double* Lc = work->typed_data();
  double* M = Lc + (long long)T * T;
  double* X = Lc + 2LL * T * T;
  const size_t shmem = sizeof(double) * T + sizeof(int) * T;
  // The dynamic limit must leave room for the kernel's static shared arrays (red_v, red_i): raising it only when the
  // dynamic part alone exceeded 48 KB failed the launch at T = 4096 (48 KB dynamic + 768 B static; iteration 181).
  static long long shmem_dyn_max = -1;
  if (shmem_dyn_max < 0) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);  // 99 KB on sm_89
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, pchol_kernel);
    shmem_dyn_max = (long long)optin - (long long)fa.sharedSizeBytes;
    cudaFuncSetAttribute(pchol_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem_dyn_max);
  }
  if ((long long)shmem > shmem_dyn_max)  // the caller caps T (gpu_device.TCAP_MAX); a launch here would fail opaquely
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "tri_pchol: T too large for the pivot arrays in shared memory");
  const int nb = T >= 1024 ? 1024 : (T < 32 ? 32 : T);
  const int* rk = rank->typed_data();
  static const bool prof = getenv("DIFF_VBD_PCHOL_PROFILE") != nullptr;
  cudaEvent_t ev[7];
  if (prof) {
    for (int i = 0; i < 7; ++i) cudaEventCreate(&ev[i]);
    cudaEventRecord(ev[0], stream);
  }
  static const bool single = getenv("DIFF_VBD_PCHOL_SINGLE") != nullptr;  // the single-block kernel, for checks
  if (single) {
    pchol_kernel<<<1, nb, shmem, stream>>>(G.typed_data(), T, tol, Lc, rank->typed_data());
  } else {
    // S in M's storage and the state in X's: both are written only after the factorisation
    double* d = X;
    int* pv = (int*)(X + T);
    PcholState* st = (PcholState*)(X + 2LL * T);
    pchol_init_kernel<<<256, 256, 0, stream>>>(G.typed_data(), T, M, d, pv, st, nullptr);
    // opt-in: not faster beyond the run-to-run spread in the window (iteration 193)
    static const bool use_panel2 = getenv("DIFF_VBD_PCHOL_PANEL2") != nullptr;
    const bool panel2 = use_panel2 && T <= nb && nb <= 512;  // 512 threads: the panel row fits the registers
    // grid-wide panel: default since iteration 213 (window -11 % gyroid 1/32, -7 % gyroid 1/16, bowl unchanged;
    // tri_build24, linbox01); DIFF_VBD_PCHOL_ONEPANEL=1 restores the one-block panel
    static const bool use_gpanel = getenv("DIFF_VBD_PCHOL_ONEPANEL") == nullptr;
    const int gblocks = (T + GPANEL_TPB - 1) / GPANEL_TPB;
    const bool gpanel = use_gpanel && gblocks <= GPANEL_PART && 2LL * T + 8 + 3 * GPANEL_PART <= (long long)T * T;
    double* part_v = X + 2LL * T + 8;  // after the state, before X is used by the inverse
    int* part_i = (int*)(part_v + 2 * GPANEL_PART);
    const double* Mc = M;
    for (int c = 0; c < T; c += PCHOL_NB) {
      if (gpanel) {
        int* rk_w = rank->typed_data();
        void* params[] = {(void*)&Mc, (void*)&T, (void*)&tol, (void*)&Lc, (void*)&d, (void*)&pv, (void*)&st,
                          (void*)&rk_w, (void*)&part_v, (void*)&part_i};
        cudaError_t err = cudaLaunchCooperativeKernel((void*)pchol_gpanel_kernel, gblocks, GPANEL_TPB, params, 0,
                                                      stream);
        if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
      } else if (panel2)
        pchol_panel2_kernel<<<1, nb, 0, stream>>>(M, T, tol, Lc, d, pv, st, rank->typed_data());
      else
        pchol_panel_kernel<<<1, nb, 0, stream>>>(M, T, tol, Lc, d, pv, st, rank->typed_data());
      pchol_update_kernel<<<PCHOL_UPDATE_GRID, dim3(16, 16), 0, stream>>>(M, T, Lc, st);
    }
  }
  if (prof) cudaEventRecord(ev[1], stream);
  dim3 tiles((T + 15) / 16, (T + 15) / 16);
  ltl_kernel<<<tiles, dim3(16, 16), 0, stream>>>(Lc, T, rk, M);
  if (prof) cudaEventRecord(ev[2], stream);
  static const bool oldchol = getenv("DIFF_VBD_PCHOL_OLDCHOL") != nullptr;  // the iteration-190 kernels, for checks
  if (oldchol || T > CHOL2_MAX) {
    chol_kernel<<<1, nb, 0, stream>>>(M, T, rk);
  } else {
    chol2_kernel<<<1, nb < 256 ? 256 : nb, 0, stream>>>(M, T, rk);
  }
  if (prof) cudaEventRecord(ev[3], stream);
  if (oldchol || 8LL * T > 49152) {
    trinv_kernel<<<(T + 63) / 64, 64, 0, stream>>>(M, T, rk, X);
  } else {
    int wpb = (int)(49152 / (8LL * T));  // warps per block: their columns fit 48 KB of shared memory
    wpb = wpb < 1 ? 1 : (wpb > 8 ? 8 : wpb);
    trinv2_kernel<<<(T + wpb - 1) / wpb, 32 * wpb, (size_t)wpb * T * sizeof(double), stream>>>(M, T, rk, X);
  }
  if (prof) cudaEventRecord(ev[4], stream);
  // Q = L X^T: A(i,k) = L[i,k] = Lc[k*T + i], B(k,j) = X[j,k]
  gemm_r_kernel<<<tiles, dim3(16, 16), 0, stream>>>(Lc, 1, T, X, 1, T, T, rk, Q->typed_data());
  if (prof) cudaEventRecord(ev[5], stream);
  // W = Q X: A(i,k) = Q[i*T + k], B(k,j) = X[k*T + j]
  gemm_r_kernel<<<tiles, dim3(16, 16), 0, stream>>>(Q->typed_data(), T, 1, X, T, 1, T, rk, W->typed_data());
  if (prof) {
    cudaEventRecord(ev[6], stream);
    cudaEventSynchronize(ev[6]);
    float ms[6];
    for (int i = 0; i < 6; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
    int rh = 0;
    cudaMemcpy(&rh, rk, sizeof(int), cudaMemcpyDeviceToHost);
    fprintf(stderr, "pchol T %d r %d: pchol %.3f ltl %.3f chol %.3f trinv %.3f gemmQ %.3f gemmW %.3f ms\n", T, rh, ms[0],
            ms[1], ms[2], ms[3], ms[4], ms[5]);
    for (int i = 0; i < 7; ++i) cudaEventDestroy(ev[i]);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriPchol, PcholImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<double>("tol")
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

// tri_pchol_l (iteration 183): only the blocked pivoted factor, L^T as T x T row-major (row k = column k of L; rows
// >= rank zero) and the rank. The r x r Cholesky of L^T L and the triangular solves for Q and W run in JAX
// (cuSOLVER / cuBLAS): the single-block chol_kernel took 15 ms at r = 341 and 68 ms at r = 682 (iteration 183).
static ffi::Error PcholLImpl(cudaStream_t stream, double tol, ffi::Buffer<ffi::F64> G, ffi::ResultBuffer<ffi::F64> Lt,
                             ffi::ResultBuffer<ffi::S32> rank, ffi::ResultBuffer<ffi::F64> work) {
  const int T = (int)G.dimensions()[0];
  if ((long long)work->element_count() < (long long)T * T + 2LL * T + 8)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "tri_pchol_l: work must hold T^2 + 2 T + 8 doubles");
  double* S = work->typed_data();
  double* d = S + (long long)T * T;
  int* pv = (int*)(d + T);
  PcholState* st = (PcholState*)(d + 2LL * T);
  const int nb = T >= 1024 ? 1024 : (T < 32 ? 32 : T);
  pchol_init_kernel<<<256, 256, 0, stream>>>(G.typed_data(), T, S, d, pv, st, Lt->typed_data());
  for (int c = 0; c < T; c += PCHOL_NB) {
    pchol_panel_kernel<<<1, nb, 0, stream>>>(S, T, tol, Lt->typed_data(), d, pv, st, rank->typed_data());
    pchol_update_kernel<<<PCHOL_UPDATE_GRID, dim3(16, 16), 0, stream>>>(S, T, Lt->typed_data(), st);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(TriPcholL, PcholLImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<double>("tol")
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});
