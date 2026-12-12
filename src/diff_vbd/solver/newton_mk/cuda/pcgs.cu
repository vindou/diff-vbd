// pcgb.cu in single precision.
//
// From 5K vertices a CG iteration of pcgb.cu runs at about 100-170 GFLOP/s in FP64 and reads 80 MB
// per iteration on the 64K drop: at the RTX 4090's double-precision throughput and a third of its
// memory bandwidth. The Newton loop needs the inner solve only to its forcing tolerance (1e-3), so
// the forward solve can run in float: the assembled rows, projector, block-Jacobi, weights and all
// CG vectors are float copies made once per call; dot products are summed per thread in float and
// reduced in double; the coarse solve (m x m) stays double. The result is converted back to double.
//
// The recurrences, preconditioner, projection and stop rules are pcgb.cu's. Iterates agree with it
// to single-precision round-off, so iteration counts can differ by a few.
//
// Differentiation: this kernel is used for the forward solve only. The implicit rule of
// pcg.make_solve does not depend on how the forward system was solved, and its adjoint solve
// (forcing 1e-8 in the step gradient) stays in pcgb.cu, in double.
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace cg = cooperative_groups;

struct Args {
  int n, nt, np, k, m, max_cg;
  long long nnz, entries;
  double forcing;
  const double *g, *vblk, *tblk, *pblk, *proj, *jinv, *freem, *values, *linv, *rw;
  const int *tets, *pairs, *nodes, *empty, *rowptr, *cols, *slots, *diag, *limit, *rnode, *rvert;
  double *d, *rc, *S;
  int* info;
  // float work: CG vectors, assembled rows and float copies of the per-vertex data
  float *fd, *r, *z, *p, *hp, *y, *vals, *fproj, *fjinv, *ffree, *fval, *frw, *fpair, *fcoef;
  int interleave, chunk;
};

// -DNEWTON_MK_PCGS_PHASES: thread 0 adds %globaltimer nanoseconds per phase of the CG loop to S[8..15]
// (each phase ends at a grid sync, so its clock spans the whole grid's phase): 8 row product,
// 9 pair product, 10 projection and curvature, 11 d and r updates, 12 restriction, 13 coarse solve,
// 14 prolongation + block-Jacobi + dots, 15 direction update. Off by default.
#ifdef NEWTON_MK_PCGS_PHASES
__device__ __forceinline__ unsigned long long phase_clock_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define MARK(slot)                                 \
  do {                                             \
    if (tid == 0) {                                \
      unsigned long long now = phase_clock_ns();         \
      a.S[slot] += (double)(now - phase_ns);       \
      phase_ns = now;                              \
    }                                              \
  } while (0)
#else
#define MARK(slot)
#endif

__device__ __forceinline__ void block_add(double value, double* target) {
  for (int o = 16; o > 0; o >>= 1) value += __shfl_down_sync(0xffffffff, value, o);
  if ((threadIdx.x & 31) == 0 && value != 0.0) atomicAdd(target, value);
}

__device__ __forceinline__ void mat3(const float* M, const float* v, float* out) {
  for (int i = 0; i < 3; ++i) out[i] = M[3 * i] * v[0] + M[3 * i + 1] * v[1] + M[3 * i + 2] * v[2];
}

__device__ __forceinline__ bool padded(const int* vs) { return vs[0] == vs[1] && vs[1] == vs[2] && vs[2] == vs[3]; }

__device__ void pair_matvec(const Args& a, long long tid, long long stride) {
  for (long long t = tid; t < 12LL * a.np; t += stride) {
    long long e = t / 12;
    int row = (int)(t - 12 * e), aa = row / 3, i = row - 3 * aa;
    const int* vs = a.pairs + 4 * e;
    if (padded(vs)) continue;
    const float* B = a.fpair + 144 * e + (aa * 4) * 9 + i * 3;
    float s = 0.0f;
    for (int b = 0; b < 4; ++b) {
      const float* pb = a.p + 3 * vs[b];
      const float* Bb = B + b * 9;
      s += Bb[0] * pb[0] + Bb[1] * pb[1] + Bb[2] * pb[2];
    }
    if (s != 0.0f) atomicAdd(a.hp + 3 * vs[aa] + i, s);
  }
}

// z = P (J P r + C P r); r.r into S[4], r.z into S[5]. ``y`` holds free * (P r).
__device__ void precondition(const Args& a, cg::grid_group& grid, long long sid, long long tid, long long stride,
                             unsigned long long& phase_ns) {
  // Restriction: entries (node, vertex, weight) sorted by coarse node. Each lane sums a chunk of
  // 1-4 consecutive entries, the warp adds its lanes by shuffles, and the block's first thread
  // merges the warps' sums and writes: one writer per block and node.
  // Measured on the way (iteration 114, us per CG iteration in the restriction, 37K bar / 5K bar):
  // one thread summing up to 64 entries serially (pcgb.cu) 45.6 / 8.8, latency-bound; one writer
  // per warp 6.0 / 28.5, contended on small meshes. A lane or warp writes on its own only when
  // the node changes inside its chunk or differs from its warp's or block's first.
  {
    __shared__ float warp_sum[3 * 32];
    __shared__ int warp_node[32];
    const long long first = (long long)blockIdx.x * blockDim.x;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, warps_here = blockDim.x >> 5;
    for (long long trip = 0; (first + trip * stride) * a.chunk < a.entries; ++trip) {
      long long c = tid + trip * stride;
      bool work = c * a.chunk < a.entries;
      int node = -1;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
      if (work) {
        long long e = c * a.chunk, end = e + a.chunk < a.entries ? e + a.chunk : a.entries;
        node = a.rnode[e];
        for (; e < end; ++e) {
          int next = a.rnode[e];
          if (next != node) {
            if (s0 != 0.0f) atomicAdd(a.rc + 3 * node, (double)s0);
            if (s1 != 0.0f) atomicAdd(a.rc + 3 * node + 1, (double)s1);
            if (s2 != 0.0f) atomicAdd(a.rc + 3 * node + 2, (double)s2);
            s0 = s1 = s2 = 0.0f;
            node = next;
          }
          const float* yv = a.y + 3 * a.rvert[e];
          float wt = a.frw[e];
          s0 += wt * yv[0];
          s1 += wt * yv[1];
          s2 += wt * yv[2];
        }
      }
      unsigned holders = __ballot_sync(0xffffffff, work);
      int lead = holders ? __shfl_sync(0xffffffff, node, __ffs(holders) - 1) : -1;
      if (work && node != lead) {
        if (s0 != 0.0f) atomicAdd(a.rc + 3 * node, (double)s0);
        if (s1 != 0.0f) atomicAdd(a.rc + 3 * node + 1, (double)s1);
        if (s2 != 0.0f) atomicAdd(a.rc + 3 * node + 2, (double)s2);
        s0 = s1 = s2 = 0.0f;
      }
      if (!work) s0 = s1 = s2 = 0.0f;
      for (int o = 16; o > 0; o >>= 1) {
        s0 += __shfl_down_sync(0xffffffff, s0, o);
        s1 += __shfl_down_sync(0xffffffff, s1, o);
        s2 += __shfl_down_sync(0xffffffff, s2, o);
      }
      if (lane == 0) {
        warp_node[w] = lead;
        warp_sum[3 * w] = s0;
        warp_sum[3 * w + 1] = s1;
        warp_sum[3 * w + 2] = s2;
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int current = -1;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (int i = 0; i <= warps_here; ++i) {
          int nd = i < warps_here ? warp_node[i] : -1;
          if (nd != current) {
            if (current >= 0) {
              if (t0 != 0.0f) atomicAdd(a.rc + 3 * current, (double)t0);
              if (t1 != 0.0f) atomicAdd(a.rc + 3 * current + 1, (double)t1);
              if (t2 != 0.0f) atomicAdd(a.rc + 3 * current + 2, (double)t2);
            }
            current = nd;
            t0 = t1 = t2 = 0.0f;
          }
          if (i < warps_here && nd >= 0) {
            t0 += warp_sum[3 * i];
            t1 += warp_sum[3 * i + 1];
            t2 += warp_sum[3 * i + 2];
          }
        }
      }
      __syncthreads();
    }
  }
  grid.sync();
  MARK(12);
  {
    long long warp = a.interleave ? (long long)(threadIdx.x >> 5) * gridDim.x + blockIdx.x : tid >> 5, warps = stride >> 5;
    int lane = threadIdx.x & 31;
    for (long long i = warp; i < a.m; i += warps) {
      double s = 0.0;
      for (int j = lane; j < a.m; j += 32) s += a.empty[j] ? 0.0 : a.linv[i * (long long)a.m + j] * a.rc[j];
      for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
      if (lane == 0) a.fcoef[i] = a.empty[i] ? 0.0f : (float)s;
    }
  }
  grid.sync();
  MARK(13);
  float rr = 0.0f, rz = 0.0f;
  for (long long v = sid; v < a.n; v += stride) {
    float pr[3], jz[3], c[3] = {0.0f, 0.0f, 0.0f}, t[3], zz[3];
    mat3(a.fproj + 9 * v, a.r + 3 * v, pr);
    mat3(a.fjinv + 9 * v, pr, jz);
    for (int q = 0; q < a.k; ++q) {
      float w = a.fval[a.k * v + q];
      int node = a.nodes[a.k * v + q];
      for (int i = 0; i < 3; ++i) c[i] += w * a.fcoef[3 * node + i];
    }
    for (int i = 0; i < 3; ++i) t[i] = jz[i] + a.ffree[3 * v + i] * c[i];
    mat3(a.fproj + 9 * v, t, zz);
    for (int i = 0; i < 3; ++i) {
      a.z[3 * v + i] = zz[i];
      rr += a.r[3 * v + i] * a.r[3 * v + i];
      rz += a.r[3 * v + i] * zz[i];
    }
  }
  block_add((double)rr, a.S + 4);
  block_add((double)rz, a.S + 5);
}

__device__ __forceinline__ void masked_residual(const Args& a, long long v) {
  float pr[3];
  mat3(a.fproj + 9 * v, a.r + 3 * v, pr);
  for (int i = 0; i < 3; ++i) a.y[3 * v + i] = pr[i] * a.ffree[3 * v + i];
}

__global__ void pcgs_kernel(Args a) {
  cg::grid_group grid = cg::this_grid();
  long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long stride = (long long)gridDim.x * blockDim.x;
  const long long sid = a.interleave ? (long long)threadIdx.x * gridDim.x + blockIdx.x : tid;
  const long long n3 = 3LL * a.n;

  const int max_cg = a.limit[0] < a.max_cg ? a.limit[0] : a.max_cg;
  if (max_cg <= 0) {
    for (long long i = tid; i < n3; i += stride) a.d[i] = 0.0;
    if (tid == 0) { a.info[0] = 0; a.info[1] = 0; }
    return;
  }
  // float copies and zeroed accumulators
  if (tid == 0) for (int i = 0; i < 16; ++i) a.S[i] = 0.0;
  for (long long i = tid; i < 2LL * a.m; i += stride) a.rc[i] = 0.0;
  for (long long i = tid; i < 9LL * a.nnz; i += stride) a.vals[i] = 0.0f;
  for (long long i = tid; i < 9LL * a.n; i += stride) {
    a.fproj[i] = (float)a.proj[i];
    a.fjinv[i] = (float)a.jinv[i];
  }
  for (long long i = tid; i < n3; i += stride) a.ffree[i] = (float)a.freem[i];
  for (long long i = tid; i < (long long)a.k * a.n; i += stride) a.fval[i] = (float)a.values[i];
  for (long long i = tid; i < a.entries; i += stride) a.frw[i] = (float)a.rw[i];
  for (long long t = tid; t < 144LL * a.np; t += stride)
    if (!padded(a.pairs + 4 * (t / 144))) a.fpair[t] = (float)a.pblk[t];
  grid.sync();
  for (long long t = tid; t < 16LL * a.nt; t += stride) {  // one thread per (tet, a, b) block
    const double* B = a.tblk + 9 * t;
    float* V = a.vals + 9LL * a.slots[t];
    for (int q = 0; q < 9; ++q)
      if (B[q] != 0.0) atomicAdd(V + q, (float)B[q]);
  }
  for (long long v = sid; v < a.n; v += stride) {
    const double* B = a.vblk + 9 * v;
    float* V = a.vals + 9LL * a.diag[v];
    for (int q = 0; q < 9; ++q)
      if (B[q] != 0.0) atomicAdd(V + q, (float)B[q]);
  }
  // d = 0, r = -g, y = free * (P r); gg into S[0]
  double gg = 0.0;
  for (long long v = sid; v < a.n; v += stride) {
    for (int i = 0; i < 3; ++i) {
      a.fd[3 * v + i] = 0.0f;
      a.r[3 * v + i] = -(float)a.g[3 * v + i];
      gg += a.g[3 * v + i] * a.g[3 * v + i];
    }
    masked_residual(a, v);
  }
  block_add(gg, a.S + 0);
  grid.sync();
  unsigned long long phase_ns = 0;
  precondition(a, grid, sid, tid, stride, phase_ns);
  grid.sync();
  gg = a.S[0];
  const double tolerance = a.forcing * a.forcing * gg;
  double rs = gg, rz = a.S[5];
  for (long long i = sid; i < n3; i += stride) a.p[i] = a.z[i];
  int k = 0;
  bool bad = false;
  grid.sync();
#ifdef NEWTON_MK_PCGS_PHASES
  if (tid == 0) {
    for (int i = 8; i < 16; ++i) a.S[i] = 0.0;
    phase_ns = phase_clock_ns();
  }
#endif

  while (!bad && k < max_cg && rs > tolerance) {
    if (tid == 0) { a.S[2] = 0.0; a.S[3] = 0.0; a.S[4] = 0.0; a.S[5] = 0.0; }
    for (long long i = tid; i < 2LL * a.m; i += stride) a.rc[i] = 0.0;
    for (long long v = sid; v < a.n; v += stride) {
      float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
      for (int j = a.rowptr[v]; j < a.rowptr[v + 1]; ++j) {
        const float* M = a.vals + 9LL * j;
        const float* pb = a.p + 3 * a.cols[j];
        h0 += M[0] * pb[0] + M[1] * pb[1] + M[2] * pb[2];
        h1 += M[3] * pb[0] + M[4] * pb[1] + M[5] * pb[2];
        h2 += M[6] * pb[0] + M[7] * pb[1] + M[8] * pb[2];
      }
      a.hp[3 * v] = h0;
      a.hp[3 * v + 1] = h1;
      a.hp[3 * v + 2] = h2;
    }
    if (a.np) {
      grid.sync();
      MARK(8);
      pair_matvec(a, tid, stride);
      grid.sync();
      MARK(9);
    } else {
      grid.sync();
      MARK(8);
    }
    float cv = 0.0f, pp = 0.0f;
    for (long long v = sid; v < a.n; v += stride) {
      float h[3];
      mat3(a.fproj + 9 * v, a.hp + 3 * v, h);
      for (int i = 0; i < 3; ++i) {
        a.hp[3 * v + i] = h[i];
        cv += a.p[3 * v + i] * h[i];
        pp += a.p[3 * v + i] * a.p[3 * v + i];
      }
    }
    block_add((double)cv, a.S + 2);
    block_add((double)pp, a.S + 3);
    grid.sync();
    MARK(10);
    double curvature = a.S[2], pnorm = a.S[3];
    // Single precision: the curvature of a direction is resolved to about 1e-7 of |H| |p|^2.
    bad = !(curvature > 1.0e-14 * pnorm);
    if (bad) {
      if (k == 0)
        for (long long i = sid; i < n3; i += stride) a.fd[i] = a.p[i];
      ++k;
      break;
    }
    float alpha = (float)(rz / curvature);
    for (long long v = sid; v < a.n; v += stride) {
      for (int i = 0; i < 3; ++i) {
        a.fd[3 * v + i] += alpha * a.p[3 * v + i];
        a.r[3 * v + i] -= alpha * a.hp[3 * v + i];
      }
      masked_residual(a, v);
    }
    grid.sync();
    MARK(11);
    precondition(a, grid, sid, tid, stride, phase_ns);
    grid.sync();
    MARK(14);
    double rs_new = a.S[4], rz_new = a.S[5];
    float beta = (float)(rz_new / rz);
    for (long long i = sid; i < n3; i += stride) a.p[i] = a.z[i] + beta * a.p[i];
    rs = rs_new;
    rz = rz_new;
    ++k;
    grid.sync();
    MARK(15);
  }
  for (long long i = sid; i < n3; i += stride) a.d[i] = (double)a.fd[i];
  if (tid == 0) { a.info[0] = k; a.info[1] = bad ? 1 : 0; }
}

static ffi::Error PcgSingleImpl(cudaStream_t stream, double forcing, int32_t max_cg, ffi::Buffer<ffi::F64> g,
                                ffi::Buffer<ffi::F64> vblk, ffi::Buffer<ffi::S32> tets, ffi::Buffer<ffi::F64> tblk,
                                ffi::Buffer<ffi::S32> pairs, ffi::Buffer<ffi::F64> pblk, ffi::Buffer<ffi::F64> proj,
                                ffi::Buffer<ffi::F64> jinv, ffi::Buffer<ffi::F64> freem, ffi::Buffer<ffi::S32> nodes,
                                ffi::Buffer<ffi::F64> values, ffi::Buffer<ffi::F64> linv, ffi::Buffer<ffi::S32> empty,
                                ffi::Buffer<ffi::S32> rowptr, ffi::Buffer<ffi::S32> cols, ffi::Buffer<ffi::S32> slots,
                                ffi::Buffer<ffi::S32> diag, ffi::Buffer<ffi::S32> limit, ffi::Buffer<ffi::S32> rnode,
                                ffi::Buffer<ffi::S32> rvert, ffi::Buffer<ffi::F64> rw, ffi::ResultBuffer<ffi::F64> d,
                                ffi::ResultBuffer<ffi::S32> info, ffi::ResultBuffer<ffi::F64> work,
                                ffi::ResultBuffer<ffi::F32> fwork) {
  Args a;
  a.n = (int)(g.element_count() / 3);
  a.nt = (int)(tets.element_count() / 4);
  a.np = (int)(pairs.element_count() / 4);
  a.k = a.n ? (int)(nodes.element_count() / a.n) : 0;
  a.m = (int)empty.element_count();
  a.nnz = (long long)cols.element_count();
  a.max_cg = max_cg;
  a.forcing = forcing;
  a.g = g.typed_data(); a.vblk = vblk.typed_data(); a.tblk = tblk.typed_data(); a.pblk = pblk.typed_data();
  a.proj = proj.typed_data(); a.jinv = jinv.typed_data(); a.freem = freem.typed_data();
  a.values = values.typed_data(); a.linv = linv.typed_data(); a.rw = rw.typed_data();
  a.tets = tets.typed_data(); a.pairs = pairs.typed_data(); a.nodes = nodes.typed_data(); a.empty = empty.typed_data();
  a.rowptr = rowptr.typed_data(); a.cols = cols.typed_data(); a.slots = slots.typed_data(); a.diag = diag.typed_data();
  a.limit = limit.typed_data(); a.rnode = rnode.typed_data(); a.rvert = rvert.typed_data();
  a.entries = (long long)rnode.element_count();
  if (limit.element_count() != 1) return ffi::Error::InvalidArgument("pcg_single: limit must hold one int32");
  {
    const size_t n = (size_t)a.n, m = (size_t)a.m;
    if (g.element_count() % 3 || tets.element_count() % 4 || pairs.element_count() % 4)
      return ffi::Error::InvalidArgument("pcg_single: an array's length does not match its row width");
    if (vblk.element_count() != 9 * n || proj.element_count() != 9 * n || jinv.element_count() != 9 * n ||
        freem.element_count() != 3 * n || d->element_count() != 3 * n ||
        tblk.element_count() != 144 * (size_t)a.nt || pblk.element_count() != 144 * (size_t)a.np)
      return ffi::Error::InvalidArgument("pcg_single: block arrays do not match the mesh");
    if ((n > 0 && (a.k < 1 || nodes.element_count() != (size_t)a.k * n)) || values.element_count() != nodes.element_count() ||
        linv.element_count() != m * m)
      return ffi::Error::InvalidArgument("pcg_single: coarse arrays do not match");
    if (info->element_count() < 2) return ffi::Error::InvalidArgument("pcg_single: info must hold 2 values");
  }
  if (rvert.element_count() != rnode.element_count() || rw.element_count() != rnode.element_count())
    return ffi::Error::InvalidArgument("pcg_single: restriction arrays differ in length");
  if ((long long)rowptr.element_count() != a.n + 1 || (long long)slots.element_count() != 16LL * a.nt ||
      (long long)diag.element_count() != a.n)
    return ffi::Error::InvalidArgument("pcg_single: pattern arrays do not match the mesh");
  a.d = d->typed_data(); a.info = info->typed_data();
  size_t m1 = (size_t)(a.m > 0 ? a.m : 1), n3 = 3 * (size_t)a.n;
  // work (double): rc (2 m) | S (16)
  if (work->element_count() < 2 * m1 + 16) return ffi::Error::InvalidArgument("pcg_single: work buffer too small");
  a.rc = work->typed_data();
  a.S = a.rc + 2 * m1;
  // fwork (float): fd r z p hp y (n3 each) | fproj fjinv (9 n each) | ffree (n3) | fval (k n) | frw (entries)
  //                | fcoef (m) | fpair (144 np) | vals (9 nnz)
  size_t need = 6 * n3 + 18 * (size_t)a.n + n3 + (size_t)a.k * a.n + (size_t)a.entries + m1 + 144 * (size_t)a.np +
                9 * (size_t)a.nnz;
  if (fwork->element_count() < need) return ffi::Error::InvalidArgument("pcg_single: float work buffer too small");
  float* f = fwork->typed_data();
  a.fd = f; a.r = f + n3; a.z = f + 2 * n3; a.p = f + 3 * n3; a.hp = f + 4 * n3; a.y = f + 5 * n3;
  f += 6 * n3;
  a.fproj = f; a.fjinv = f + 9 * (size_t)a.n; f += 18 * (size_t)a.n;
  a.ffree = f; f += n3;
  a.fval = f; f += (size_t)a.k * a.n;
  a.frw = f; f += (size_t)a.entries;
  a.fcoef = f; f += m1;
  a.fpair = f; f += 144 * (size_t)a.np;
  a.vals = f;

  int device = 0, sms = 0, per_sm = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  int threads = 256;  // as pcgb.cu
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, (void*)pcgs_kernel, threads, 0);
  int blocks = sms * (per_sm > 0 ? per_sm : 1);
  long long work_items = 16LL * a.n;
  if (12LL * a.np > work_items) work_items = 12LL * a.np;
  if (32LL * a.m > work_items) work_items = 32LL * a.m;
  long long needed = (work_items + threads - 1) / threads;
  if (needed < blocks) blocks = (int)(needed > 0 ? needed : 1);
  a.interleave = (long long)a.n < (long long)blocks * threads ? 1 : 0;
  {
    // Entries per lane: enough for about 256 writing blocks, at most 4 (each serial entry costs
    // about 0.7 us of latency).
    long long per_chunk = a.entries / (256LL * threads);
    a.chunk = per_chunk < 1 ? 1 : per_chunk > 4 ? 4 : (int)per_chunk;
  }
  void* params[] = {&a};
  cudaError_t err = cudaLaunchCooperativeKernel((void*)pcgs_kernel, blocks, threads, params, 0, stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(PcgSingle, PcgSingleImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<double>("forcing")
                                  .Attr<int32_t>("max_cg")
                                  .Arg<ffi::Buffer<ffi::F64>>()   // g (V, 3), already projected
                                  .Arg<ffi::Buffer<ffi::F64>>()   // vertex blocks (V, 9)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // tets (T, 4)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // tet blocks (T, 144)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // pairs (P, 4)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // pair blocks (P, 144)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // projector (V, 9)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // block-Jacobi inverse (V, 9)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // free mask (V, 3)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // coarse nodes (V, K)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // coarse weights (V, K)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // coarse inverse (m, m)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // empty (m,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // BSR row pointers (V + 1,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // BSR column indices (nnz,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // slot of each tet block (T, 16)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // slot of each diagonal block (V,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // CG cap of this call, a device scalar (1,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // restriction: coarse node of each entry (E,), sorted
                                  .Arg<ffi::Buffer<ffi::S32>>()   // restriction: vertex of each entry (E,)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // restriction: weight of each entry (E,)
                                  .Ret<ffi::Buffer<ffi::F64>>()   // d (V, 3)
                                  .Ret<ffi::Buffer<ffi::S32>>()   // [iterations, stopped on curvature]
                                  .Ret<ffi::Buffer<ffi::F64>>()   // work (double)
                                  .Ret<ffi::Buffer<ffi::F32>>()); // work (float)
