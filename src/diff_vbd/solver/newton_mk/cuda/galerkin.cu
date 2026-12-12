// The coarse Galerkin matrix C = W^T H W from element blocks already in hand:
// the CUDA form of ``coarse.galerkin_blocks``.
//
// H is the sum of vertex blocks (V, 3, 3), tet blocks (T, 4, 4, 3, 3) and pair blocks
// (P, 4, 4, 3, 3); W has K coarse nodes per vertex (``nodes``/``values``, (V, K)). The result is
// (3 M, 3 M), row 3 a + i, column 3 b + j for coarse nodes a, b.
//
// The JAX version scatters every (block, node, node) term with one atomic each onto a matrix that,
// for one body-grid cell per body, has 8 x 8 x 9 entries per body: all contention. Here the sum is
// a reduction tree with no contended atomics:
//   - kernel A: a block of 32 K threads takes 32 chunks of consecutive elements; warp p computes
//     row p of each chunk's local K x K matrix (K x 9 numbers a thread), the warp adds them by
//     shuffles and writes its row of one record (K x K x 9 numbers, the K coarse nodes, a flag) to
//     the scratch buffer. This holds while the elements keep one list of K coarse nodes on every
//     vertex, always true inside a body under ``c1``.
//   - kernel B: one thread per record; a warp adds 32 records into one of the next level; the last
//     level (at most 32 records, one warp) writes the matrix.
// Exceptions go straight to the matrix by atomics: an element whose vertices do not share one node
// list (a pair between two bodies, or a finer grid), a thread whose list changes inside its chunk,
// and a lane or record whose list differs from its warp's first.
// (Two earlier layouts, private K x K x 9 sums per thread flushed by atomics, per thread or per
// warp, were slower than JAX: 342 and 145 ms against 170 ms on the 64K drop. Loop log iteration 113.)
//
// Not on a differentiated path: the matrix only builds the preconditioner, and the implicit step
// gradient does not depend on the preconditioner. The summation order differs from JAX's, so
// agreement is to round-off, not bitwise.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

#define KMAX 8

struct Args {
  int n, nt, np, k, m;  // m = 3 M
  const int *nodes, *tets, *pairs, *valid;
  const double *values, *vblk, *tblk, *pblk;
  double *out, *work;
  int stride;  // doubles per record: K K 9 entries, K nodes, 1 flag
  // assembled rows (GalerkinBsr only)
  const int *rowptr, *cols, *slots, *diag;
  double* vals;
  long long nnz;
  int skip;  // always 0 (a measurement switch of the research code; bits skip a kind's rows or the reduction)
};

__device__ __forceinline__ bool same_nodes(const int* a, const int* b, int k) {
  for (int i = 0; i < k; ++i)
    if (a[i] != b[i]) return false;
  return true;
}

// Row p of a local matrix with node list ``cur`` straight to the output; zeroes the row.
__device__ __forceinline__ void flush_row(const Args& a, const int* cur, int p, double* row) {
  for (int q = 0; q < KMAX; ++q)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        double v = row[q * 9 + 3 * i + j];
        if (q < a.k && v != 0.0) atomicAdd(a.out + (size_t)(3 * cur[p] + i) * a.m + (3 * cur[q] + j), v);
        row[q * 9 + 3 * i + j] = 0.0;
      }
}

// NV = 1: vertex blocks (kind 0); NV = 4: tets (kind 1) and pairs (kind 2). Block = 32 K threads;
// record ``base + blockIdx``. Every loop bound is a compile-time constant (weights past K are zero)
// so the row and the intermediate stay in registers: with run-time bounds they lived in local
// memory and one tet row cost 2.5 ms of latency (iteration 113).
template <int NV>
__global__ void galerkin_rows(Args a, int kind, int chunk, long long base) {
  long long count = kind == 0 ? a.n : kind == 1 ? a.nt : a.np;
  int k = a.k;
  int lane = threadIdx.x & 31, p = threadIdx.x >> 5;
  long long slot = (long long)blockIdx.x * 32 + lane;
  long long begin = slot * chunk, end = begin + chunk;
  if (begin > count) begin = count;  // no early return: every lane takes part in the warp reduction
  if (end > count) end = count;
  double row[KMAX * 9];
  for (int i = 0; i < KMAX * 9; ++i) row[i] = 0.0;
  int cur[KMAX];
  for (int i = 0; i < KMAX; ++i) cur[i] = 0;
  bool have = false;
  for (long long e = begin; e < end; ++e) {
    int vs[NV];
    if (NV == 1) vs[0] = (int)e;
    else
      for (int v = 0; v < NV; ++v) vs[v] = (kind == 1 ? a.tets : a.pairs)[4 * e + v];
    if (kind == 2) {
      if (!a.valid[e]) continue;
      if (vs[0] == vs[NV - 1] && vs[0] == vs[NV / 2] && vs[0] == vs[NV / 4]) continue;  // padded row
    }
    const double* B = kind == 0 ? a.vblk + 9 * e : (kind == 1 ? a.tblk : a.pblk) + 144 * e;
    int nd[NV][KMAX];
    double wq[NV][KMAX];
    for (int v = 0; v < NV; ++v)
      for (int q = 0; q < KMAX; ++q) {
        nd[v][q] = q < k ? a.nodes[(size_t)vs[v] * k + q] : 0;
        wq[v][q] = q < k ? a.values[(size_t)vs[v] * k + q] : 0.0;
      }
    bool uniform = true;
    for (int v = 1; v < NV; ++v)
      for (int q = 0; q < KMAX; ++q) uniform = uniform && nd[v][q] == nd[0][q];
    double wp[NV];
    for (int r = 0; r < NV; ++r) wp[r] = a.values[(size_t)vs[r] * k + p];
    if (uniform) {
      bool same = have;
      for (int q = 0; q < KMAX; ++q) same = same && cur[q] == nd[0][q];
      if (!same) {
        if (have) flush_row(a, cur, p, row);
        for (int q = 0; q < KMAX; ++q) cur[q] = nd[0][q];
        have = true;
      }
      // G[c] = sum_r w_p(r) B[r][c], then row[q] += sum_c G[c] w_q(c).
      double G[NV][9];
      for (int c = 0; c < NV; ++c)
        for (int x = 0; x < 9; ++x) {
          double s = 0.0;
          for (int r = 0; r < NV; ++r) s += wp[r] * B[(r * NV + c) * 9 + x];
          G[c][x] = s;
        }
      for (int q = 0; q < KMAX; ++q)
        for (int x = 0; x < 9; ++x) {
          double s = 0.0;
          for (int c = 0; c < NV; ++c) s += G[c][x] * wq[c][q];
          row[q * 9 + x] += s;
        }
    } else {
      for (int r = 0; r < NV; ++r) {
        if (wp[r] == 0.0) continue;
        int np_ = a.nodes[(size_t)vs[r] * k + p];
        for (int c = 0; c < NV; ++c) {
          const double* Brc = B + (r * NV + c) * 9;
          for (int q = 0; q < k; ++q) {
            double w = wp[r] * wq[c][q];
            if (w == 0.0) continue;
            for (int i = 0; i < 3; ++i)
              for (int j = 0; j < 3; ++j)
                atomicAdd(a.out + (size_t)(3 * np_ + i) * a.m + (3 * nd[c][q] + j), w * Brc[3 * i + j]);
          }
        }
      }
    }
  }
  double* rec = a.work + (size_t)(base + blockIdx.x) * a.stride;
  int entries = k * k * 9;
  unsigned holders = __ballot_sync(0xffffffff, have);
  if (holders == 0) {
    if (lane == 0 && p == 0) rec[entries + k] = 0.0;
    return;
  }
  int leader = __ffs(holders) - 1;
  int lead[KMAX];
  for (int i = 0; i < k; ++i) lead[i] = __shfl_sync(0xffffffff, have ? cur[i] : 0, leader);
  if (have && !same_nodes(cur, lead, k)) flush_row(a, cur, p, row);  // zeroes the row
  for (int t = 0; t < KMAX * 9; ++t) {
    double v = row[t];
    for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    if (lane == 0 && t < k * 9) rec[p * k * 9 + t] = v;
  }
  if (lane == 0 && p == 0) {
    for (int i = 0; i < k; ++i) rec[entries + i] = (double)lead[i];
    rec[entries + k] = 1.0;
  }
}

// ---- Assembled rows (``GalerkinBsr``) -------------------------------------------------------
// The element form above is bound by FP64 throughput (about 7,500 flops a tet; its time does not
// depend on the thread count: 90 ms on the 64K drop). With the vertex and tet blocks summed into
// block-sparse rows first (the pattern ``:ba`` already carries), C = sum_i w(i)^T (sum_j H_ij w(j))
// needs one row product per vertex: about 13 times fewer flops. Pairs keep the element form.

// vals = vertex blocks + tet blocks in their slots (vals zeroed before).
__global__ void galerkin_assemble(Args a) {
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < 16LL * a.nt) {
    const double* B = a.tblk + 9 * t;
    double* V = a.vals + 9LL * a.slots[t];
    for (int q = 0; q < 9; ++q)
      if (B[q] != 0.0) atomicAdd(V + q, B[q]);
  } else if (t < 16LL * a.nt + a.n) {
    long long v = t - 16LL * a.nt;
    const double* B = a.vblk + 9 * v;
    double* V = a.vals + 9LL * a.diag[v];
    for (int q = 0; q < 9; ++q)
      if (B[q] != 0.0) atomicAdd(V + q, B[q]);
  }
}

// Block = 32 K threads over 32 chunks of consecutive vertices; warp q computes column q of each
// chunk's local matrix: col[p] = sum_i w_p(i) (sum_j H_ij w_q(j)). Record ``base + blockIdx``.
__global__ void galerkin_bsr_rows(Args a, int chunk, long long base) {
  int k = a.k;
  int lane = threadIdx.x & 31, q = threadIdx.x >> 5;
  long long slot = (long long)blockIdx.x * 32 + lane;
  long long begin = slot * chunk, end = begin + chunk;
  if (begin > a.n) begin = a.n;
  if (end > a.n) end = a.n;
  double col[KMAX * 9];
  for (int i = 0; i < KMAX * 9; ++i) col[i] = 0.0;
  int cur[KMAX];
  for (int i = 0; i < KMAX; ++i) cur[i] = 0;
  bool have = false;
  for (long long v = begin; v < end; ++v) {
    int nd[KMAX];
    double wv[KMAX];
    for (int p = 0; p < KMAX; ++p) {
      nd[p] = p < k ? a.nodes[(size_t)v * k + p] : 0;
      wv[p] = p < k ? a.values[(size_t)v * k + p] : 0.0;
    }
    double y[9];
    for (int x = 0; x < 9; ++x) y[x] = 0.0;
    bool uniform = true;
    for (int e = a.rowptr[v]; e < a.rowptr[v + 1] && !(a.skip & 16); ++e) {
      int j = a.cols[e];
      const int* nj = a.nodes + (size_t)j * k;
      if (!(a.skip & 32))
        for (int p = 0; p < k; ++p) uniform = uniform && nj[p] == nd[p];
      double wj = a.values[(size_t)j * k + q];
      const double* V = a.vals + 9LL * e;
      for (int x = 0; x < 9; ++x) y[x] += V[x] * wj;
    }
    if (uniform) {
      bool same = have;
      for (int p = 0; p < KMAX; ++p) same = same && cur[p] == nd[p];
      if (!same) {
        if (have)
          for (int p = 0; p < k; ++p)
            for (int x = 0; x < 9; ++x) {
              if (col[p * 9 + x] != 0.0)
                atomicAdd(a.out + (size_t)(3 * cur[p] + x / 3) * a.m + (3 * cur[q] + x % 3), col[p * 9 + x]);
              col[p * 9 + x] = 0.0;
            }
        for (int p = 0; p < KMAX; ++p) cur[p] = nd[p];
        have = true;
      }
      for (int p = 0; p < KMAX; ++p)
        for (int x = 0; x < 9; ++x) col[p * 9 + x] += wv[p] * y[x];
    } else {
      // A neighbour with another node list (a finer grid): this row goes straight to the matrix.
      for (int e = a.rowptr[v]; e < a.rowptr[v + 1]; ++e) {
        int j = a.cols[e];
        double wj = a.values[(size_t)j * k + q];
        if (wj == 0.0) continue;
        int nq = a.nodes[(size_t)j * k + q];
        const double* V = a.vals + 9LL * e;
        for (int p = 0; p < k; ++p) {
          if (wv[p] == 0.0) continue;
          for (int x = 0; x < 9; ++x)
            atomicAdd(a.out + (size_t)(3 * nd[p] + x / 3) * a.m + (3 * nq + x % 3), wv[p] * wj * V[x]);
        }
      }
    }
  }
  double* rec = a.work + (size_t)(base + blockIdx.x) * a.stride;
  int entries = k * k * 9;
  unsigned holders = __ballot_sync(0xffffffff, have);
  if (holders == 0) {
    if (lane == 0 && q == 0) rec[entries + k] = 0.0;
    return;
  }
  int leader = __ffs(holders) - 1;
  int lead[KMAX];
  for (int i = 0; i < k; ++i) lead[i] = __shfl_sync(0xffffffff, have ? cur[i] : 0, leader);
  bool agree = have && same_nodes(cur, lead, k);
  if (have && !agree)
    for (int p = 0; p < k; ++p)
      for (int x = 0; x < 9; ++x)
        if (col[p * 9 + x] != 0.0)
          atomicAdd(a.out + (size_t)(3 * cur[p] + x / 3) * a.m + (3 * cur[q] + x % 3), col[p * 9 + x]);
  for (int t = 0; t < KMAX * 9; ++t) {
    double v = agree ? col[t] : 0.0;
    if (!(a.skip & 64))
      for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    int p = t / 9, x = t - 9 * p;
    if (lane == 0 && p < k) rec[(p * k + q) * 9 + x] = v;
  }
  if (lane == 0 && q == 0) {
    for (int i = 0; i < k; ++i) rec[entries + i] = (double)lead[i];
    rec[entries + k] = 1.0;
  }
}

// One thread per record ``src + tid`` (tid < count); a warp adds its records into ``dst + tid / 32``,
// or into the matrix when ``last``.
__global__ void galerkin_reduce(Args a, long long src, long long count, long long dst, int last) {
  long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  int k = a.k, entries = k * k * 9, lane = threadIdx.x & 31;
  const double* rec = a.work + (size_t)(src + (tid < count ? tid : 0)) * a.stride;
  bool have = tid < count && rec[entries + k] != 0.0;
  double* out = a.work + (size_t)(dst + (tid >> 5)) * a.stride;
  unsigned holders = __ballot_sync(0xffffffff, have);
  if (holders == 0) {
    // Warps past the last record of the next level write nothing.
    if (!last && lane == 0 && (tid >> 5) < (count + 31) / 32) out[entries + k] = 0.0;
    return;
  }
  int leader = __ffs(holders) - 1;
  int cur[KMAX], lead[KMAX];
  for (int i = 0; i < k; ++i) cur[i] = have ? (int)rec[entries + i] : 0;
  for (int i = 0; i < k; ++i) lead[i] = __shfl_sync(0xffffffff, cur[i], leader);
  bool agree = have && same_nodes(cur, lead, k);
  if (have && !agree)
    for (int o = 0; o < entries; ++o) {
      int pq = o / 9, x = o - 9 * pq, p = pq / k, q = pq - p * k;
      if (rec[o] != 0.0) atomicAdd(a.out + (size_t)(3 * cur[p] + x / 3) * a.m + (3 * cur[q] + x % 3), rec[o]);
    }
  for (int o = 0; o < entries; ++o) {
    double v = agree ? rec[o] : 0.0;
    for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    if (lane != 0) continue;
    if (last) {
      int pq = o / 9, x = o - 9 * pq, p = pq / k, q = pq - p * k;
      if (v != 0.0) atomicAdd(a.out + (size_t)(3 * lead[p] + x / 3) * a.m + (3 * lead[q] + x % 3), v);
    } else {
      out[o] = v;
    }
  }
  if (!last && lane == 0) {
    for (int i = 0; i < k; ++i) out[entries + i] = (double)lead[i];
    out[entries + k] = 1.0;
  }
}

// Records of the first level for ``count`` elements in chunks of ``chunk``: one per 32 chunks.
static long long first_records(long long count, int chunk) {
  long long slots = (count + chunk - 1) / chunk;
  return (slots + 31) / 32;
}

static ffi::Error GalerkinImpl(cudaStream_t stream, int32_t chunk_vertex, int32_t chunk_tet, int32_t chunk_pair,
                               ffi::Buffer<ffi::S32> nodes, ffi::Buffer<ffi::F64> values,
                               ffi::Buffer<ffi::F64> vblk, ffi::Buffer<ffi::S32> tets, ffi::Buffer<ffi::F64> tblk,
                               ffi::Buffer<ffi::S32> pairs, ffi::Buffer<ffi::F64> pblk, ffi::Buffer<ffi::S32> valid,
                               ffi::ResultBuffer<ffi::F64> out, ffi::ResultBuffer<ffi::F64> work) {
  Args a;
  a.n = (int)(vblk.element_count() / 9);
  a.nt = (int)(tets.element_count() / 4);
  a.np = (int)(pairs.element_count() / 4);
  a.k = a.n ? (int)(nodes.element_count() / a.n) : 0;
  size_t total = out->element_count();
  a.m = 0;
  while ((size_t)a.m * a.m < total) ++a.m;
  if ((size_t)a.m * a.m != total) return ffi::Error::InvalidArgument("galerkin: output is not square");
  if (a.k < 1 || a.k > KMAX) return ffi::Error::InvalidArgument("galerkin: 1 to 8 coarse nodes per vertex");
  if (values.element_count() != nodes.element_count() || (long long)tblk.element_count() != 144LL * a.nt ||
      (long long)pblk.element_count() != 144LL * a.np || (long long)valid.element_count() != a.np)
    return ffi::Error::InvalidArgument("galerkin: array sizes do not match");
  if (chunk_vertex < 1 || chunk_tet < 1 || chunk_pair < 1) return ffi::Error::InvalidArgument("galerkin: chunks must be positive");
  a.nodes = nodes.typed_data(); a.values = values.typed_data(); a.vblk = vblk.typed_data();
  a.tets = tets.typed_data(); a.tblk = tblk.typed_data(); a.pairs = pairs.typed_data(); a.pblk = pblk.typed_data();
  a.valid = valid.typed_data(); a.out = out->typed_data(); a.work = work->typed_data();
  a.stride = a.k * a.k * 9 + a.k + 1;
  const long long counts[3] = {a.n, a.nt, a.np};
  const int chunks[3] = {chunk_vertex, chunk_tet, chunk_pair};
  long long records = 0, needed = 0;
  for (int kind = 0; kind < 3; ++kind) records += first_records(counts[kind], chunks[kind]);
  for (long long level = records; ; level = (level + 31) / 32) {
    needed += level;
    if (level <= 32) break;
  }
  if ((long long)work->element_count() < needed * a.stride) return ffi::Error::InvalidArgument("galerkin: work buffer too small");
  cudaError_t err = cudaMemsetAsync(a.out, 0, total * sizeof(double), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  int skip = 0;
  long long base = 0;
  for (int kind = 0; kind < 3; ++kind) {
    long long blocks = first_records(counts[kind], chunks[kind]);
    if (blocks == 0) continue;
    if (skip & (1 << kind)) { base += blocks; continue; }
    if (kind == 0) galerkin_rows<1><<<(unsigned)blocks, 32 * a.k, 0, stream>>>(a, kind, chunks[kind], base);
    else galerkin_rows<4><<<(unsigned)blocks, 32 * a.k, 0, stream>>>(a, kind, chunks[kind], base);
    base += blocks;
  }
  long long src = 0, count = records;
  while (count > 0 && !(skip & 8)) {
    int last = count <= 32;
    galerkin_reduce<<<(unsigned)((count + 127) / 128), 128, 0, stream>>>(a, src, count, src + count, last);
    if (last) break;
    src += count;
    count = (count + 31) / 32;
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error GalerkinBsrImpl(cudaStream_t stream, int32_t chunk_vertex, int32_t chunk_pair,
                                  ffi::Buffer<ffi::S32> nodes, ffi::Buffer<ffi::F64> values,
                                  ffi::Buffer<ffi::F64> vblk, ffi::Buffer<ffi::S32> tets, ffi::Buffer<ffi::F64> tblk,
                                  ffi::Buffer<ffi::S32> pairs, ffi::Buffer<ffi::F64> pblk, ffi::Buffer<ffi::S32> valid,
                                  ffi::Buffer<ffi::S32> rowptr, ffi::Buffer<ffi::S32> cols, ffi::Buffer<ffi::S32> slots,
                                  ffi::Buffer<ffi::S32> diag, ffi::ResultBuffer<ffi::F64> out,
                                  ffi::ResultBuffer<ffi::F64> work) {
  Args a;
  a.n = (int)(vblk.element_count() / 9);
  a.nt = (int)(tets.element_count() / 4);
  a.np = (int)(pairs.element_count() / 4);
  a.k = a.n ? (int)(nodes.element_count() / a.n) : 0;
  a.nnz = (long long)cols.element_count();
  size_t total = out->element_count();
  a.m = 0;
  while ((size_t)a.m * a.m < total) ++a.m;
  if ((size_t)a.m * a.m != total) return ffi::Error::InvalidArgument("galerkin_bsr: output is not square");
  if (a.k < 1 || a.k > KMAX) return ffi::Error::InvalidArgument("galerkin_bsr: 1 to 8 coarse nodes per vertex");
  if (values.element_count() != nodes.element_count() || (long long)tblk.element_count() != 144LL * a.nt ||
      (long long)pblk.element_count() != 144LL * a.np || (long long)valid.element_count() != a.np ||
      (long long)rowptr.element_count() != a.n + 1 || (long long)slots.element_count() != 16LL * a.nt ||
      (long long)diag.element_count() != a.n)
    return ffi::Error::InvalidArgument("galerkin_bsr: array sizes do not match");
  if (chunk_vertex < 1 || chunk_pair < 1) return ffi::Error::InvalidArgument("galerkin_bsr: chunks must be positive");
  a.nodes = nodes.typed_data(); a.values = values.typed_data(); a.vblk = vblk.typed_data();
  a.tets = tets.typed_data(); a.tblk = tblk.typed_data(); a.pairs = pairs.typed_data(); a.pblk = pblk.typed_data();
  a.valid = valid.typed_data(); a.out = out->typed_data(); a.work = work->typed_data();
  a.rowptr = rowptr.typed_data(); a.cols = cols.typed_data(); a.slots = slots.typed_data(); a.diag = diag.typed_data();
  a.stride = a.k * a.k * 9 + a.k + 1;
  a.skip = 0;  // bits 16, 32, 64, 128: see galerkin_bsr_rows
  long long vertex_records = first_records(a.n, chunk_vertex), pair_records = first_records(a.np, chunk_pair);
  long long records = vertex_records + pair_records, needed = 0;
  for (long long level = records; ; level = (level + 31) / 32) {
    needed += level;
    if (level <= 32) break;
  }
  if ((long long)work->element_count() < needed * a.stride + 9 * a.nnz)
    return ffi::Error::InvalidArgument("galerkin_bsr: work buffer too small");
  a.vals = a.work + needed * a.stride;
  cudaError_t err = cudaMemsetAsync(a.out, 0, total * sizeof(double), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  err = cudaMemsetAsync(a.vals, 0, 9 * (size_t)a.nnz * sizeof(double), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  long long items = 16LL * a.nt + a.n;
  if (items > 0) galerkin_assemble<<<(unsigned)((items + 255) / 256), 256, 0, stream>>>(a);
  if (vertex_records > 0 && !(a.skip & 128)) galerkin_bsr_rows<<<(unsigned)vertex_records, 32 * a.k, 0, stream>>>(a, chunk_vertex, 0);
  if (pair_records > 0) galerkin_rows<4><<<(unsigned)pair_records, 32 * a.k, 0, stream>>>(a, 2, chunk_pair, vertex_records);
  long long src = 0, count = records;
  while (count > 0) {
    int last = count <= 32;
    galerkin_reduce<<<(unsigned)((count + 127) / 128), 128, 0, stream>>>(a, src, count, src + count, last);
    if (last) break;
    src += count;
    count = (count + 31) / 32;
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(GalerkinBsr, GalerkinBsrImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<int32_t>("chunk_vertex")
                                  .Attr<int32_t>("chunk_pair")
                                  .Arg<ffi::Buffer<ffi::S32>>()   // coarse nodes (V, K)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // coarse weights (V, K)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // vertex blocks (V, 9)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // tets (T, 4)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // tet blocks (T, 144)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // pairs (P, 4)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // pair blocks (P, 144)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // pair valid (P,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // BSR row pointers (V + 1,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // BSR column indices (nnz,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // slot of each tet block (T, 16)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // slot of each diagonal block (V,)
                                  .Ret<ffi::Buffer<ffi::F64>>()   // C (3 M, 3 M)
                                  .Ret<ffi::Buffer<ffi::F64>>()); // work: reduction records, then the row values

XLA_FFI_DEFINE_HANDLER_SYMBOL(Galerkin, GalerkinImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<int32_t>("chunk_vertex")
                                  .Attr<int32_t>("chunk_tet")
                                  .Attr<int32_t>("chunk_pair")
                                  .Arg<ffi::Buffer<ffi::S32>>()   // coarse nodes (V, K)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // coarse weights (V, K)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // vertex blocks (V, 9)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // tets (T, 4)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // tet blocks (T, 144)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // pairs (P, 4)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // pair blocks (P, 144)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // pair valid (P,)
                                  .Ret<ffi::Buffer<ffi::F64>>()   // C (3 M, 3 M)
                                  .Ret<ffi::Buffer<ffi::F64>>()); // work: reduction records
