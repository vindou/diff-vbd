// Mesh-mesh contact detection on the GPU: broad and narrow phase in one
// FFI call, replacing the host detector in diff_vbd.solver.contact.detection.detect_contact_pairs.
//
// Broad phase: a hashed uniform grid built from linked lists (head[bucket], next[primitive]).
// Each primitive also stores its integer cell, so a bucket shared by two cells (hash collision)
// never yields a candidate twice. Cell sizes come from the caller, computed exactly as the host
// does (band + max triangle radius; band + 2 max edge radius), so the 27-cell neighbourhood
// covers every pair within the band.
// Narrow phase: the classify-then-measure distances of distances.py, ported line by line; a pair is
// kept when its squared distance is <= band^2, the host's test. Adjacent primitives are skipped.
//
// Outputs are integer: the pair set is not differentiated. Distances, energies and their
// derivatives are evaluated in JAX on the returned pairs, as before.
// Pairs are written in atomic order, so the set equals the host's but the order does not.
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

struct V3 { double x, y, z; };
__device__ __forceinline__ V3 ld(const double* p, int i) { return {p[3 * i], p[3 * i + 1], p[3 * i + 2]}; }
__device__ __forceinline__ V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ V3 cross(V3 a, V3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ double safe(double d) { return d > 0.0 ? d : 1.0; }

__device__ double pp(V3 a, V3 b) { V3 d = sub(a, b); return dot(d, d); }
__device__ double pe(V3 p, V3 e0, V3 e1) {
  V3 e = sub(e1, e0), o = sub(p, e0), c = cross(e, o);
  return dot(c, c) / safe(dot(e, e));
}
__device__ double pplane(V3 p, V3 t0, V3 t1, V3 t2) {
  V3 n = cross(sub(t1, t0), sub(t2, t0));
  double s = dot(sub(p, t0), n);
  return s * s / safe(dot(n, n));
}
__device__ double ll(V3 a0, V3 a1, V3 b0, V3 b1) {
  V3 n = cross(sub(a1, a0), sub(b1, b0));
  double s = dot(sub(b0, a0), n);
  return s * s / safe(dot(n, n));
}

// classify_point_triangle + point_triangle_distance_sq
__device__ double point_triangle(V3 p, V3 t0, V3 t1, V3 t2) {
  V3 ab = sub(t1, t0), ac = sub(t2, t0), ap = sub(p, t0);
  double d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) return pp(p, t0);
  V3 bp = sub(p, t1);
  double d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) return pp(p, t1);
  V3 cp = sub(p, t2);
  double d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) return pp(p, t2);
  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return pe(p, t0, t1);
  double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) return pe(p, t1, t2);
  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return pe(p, t2, t0);
  return pplane(p, t0, t1, t2);
}

__device__ double param(V3 p, V3 e0, V3 e1) {
  V3 e = sub(e1, e0);
  double l = dot(e, e);
  return dot(sub(p, e0), e) / (l > 0.0 ? l : 1.0);
}

// classify_edge_edge + edge_edge_distance_sq: the smallest valid sub-feature distance (first wins ties).
__device__ double edge_edge(V3 a0, V3 a1, V3 b0, V3 b1) {
  V3 u = sub(a1, a0), v = sub(b1, b0), w = sub(a0, b0);
  double a = dot(u, u), b = dot(u, v), c = dot(v, v), d = dot(u, w), e = dot(v, w);
  double den = a * c - b * b;
  bool parallel = den <= 1.0e-12 * a * c;
  double sd = parallel ? 1.0 : den;
  double s = (b * e - c * d) / sd, t = (a * e - b * d) / sd;
  bool interior = !parallel && s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0;
  double tb0 = param(b0, a0, a1), tb1 = param(b1, a0, a1), ta0 = param(a0, b0, b1), ta1 = param(a1, b0, b1);
  auto in = [](double q) { return q >= 0.0 && q <= 1.0; };
  double best = pp(a0, b0), x;
  if ((x = pp(a0, b1)) < best) best = x;
  if ((x = pp(a1, b0)) < best) best = x;
  if ((x = pp(a1, b1)) < best) best = x;
  if (in(tb0) && (x = pe(b0, a0, a1)) < best) best = x;
  if (in(tb1) && (x = pe(b1, a0, a1)) < best) best = x;
  if (in(ta0) && (x = pe(a0, b0, b1)) < best) best = x;
  if (in(ta1) && (x = pe(a1, b0, b1)) < best) best = x;
  if (interior && (x = ll(a0, a1, b0, b1)) < best) best = x;
  return best;
}

__device__ __forceinline__ void cell_of(V3 p, double h, long long* c) {
  c[0] = (long long)floor(p.x / h); c[1] = (long long)floor(p.y / h); c[2] = (long long)floor(p.z / h);
}
__device__ __forceinline__ int hash3(long long x, long long y, long long z, int mask) {
  unsigned long long k = (unsigned long long)x * 73856093ull ^ (unsigned long long)y * 19349663ull ^
                         (unsigned long long)z * 83492791ull;
  k ^= k >> 29;
  return (int)(k & (unsigned long long)mask);
}

// Insert every primitive (triangle centroid or edge midpoint) into its bucket.
__global__ void insert_kernel(const double* pos, const int* prims, int arity, int n, const double* hp, int mask,
                              int* head, int* next, long long* cells, double* spheres) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double h = *hp;
  V3 m = {0, 0, 0};
  for (int k = 0; k < arity; ++k) {
    V3 q = ld(pos, prims[arity * i + k]);
    m.x += q.x; m.y += q.y; m.z += q.z;
  }
  m.x /= arity; m.y /= arity; m.z /= arity;
  double r2 = 0.0;  // bounding sphere about the centroid, as the host's broad-phase cull
  for (int k = 0; k < arity; ++k) {
    V3 d = sub(ld(pos, prims[arity * i + k]), m);
    r2 = fmax(r2, dot(d, d));
  }
  spheres[4 * i] = m.x; spheres[4 * i + 1] = m.y; spheres[4 * i + 2] = m.z; spheres[4 * i + 3] = sqrt(r2);
  long long* c = cells + 3 * i;
  cell_of(m, h, c);
  int b = hash3(c[0], c[1], c[2], mask);
  next[i] = atomicExch(head + b, i);
}

// Conservative cull: a pair within the band has its centres within band + r_a + r_b (triangle
// inequality). The 1e-9 relative slack keeps round-off from ever dropping a true pair; the exact
// test below decides.
__device__ __forceinline__ bool sphere_near(V3 p, const double* sphere, double ra, double band) {
  V3 d = {p.x - sphere[0], p.y - sphere[1], p.z - sphere[2]};
  double reach = band + ra + sphere[3];
  return dot(d, d) <= reach * reach * (1.0 + 1.0e-9);
}

// Segment boxes inflated by the band must overlap on every axis for the segments to be within the
// band (the closest points lie in the boxes). Exact and conservative, with the same 1e-9 slack; it
// removes the many same-surface neighbours the sphere test admits (reach ~ one edge length), each
// of which otherwise costs an FP64 segment-segment distance. Loop log iteration 62.
__device__ __forceinline__ bool boxes_near(V3 a0, V3 a1, V3 b0, V3 b1, double band) {
  double reach = band * (1.0 + 1.0e-9);
  if (fmin(a0.x, a1.x) - fmax(b0.x, b1.x) > reach || fmin(b0.x, b1.x) - fmax(a0.x, a1.x) > reach) return false;
  if (fmin(a0.y, a1.y) - fmax(b0.y, b1.y) > reach || fmin(b0.y, b1.y) - fmax(a0.y, a1.y) > reach) return false;
  if (fmin(a0.z, a1.z) - fmax(b0.z, b1.z) > reach || fmin(b0.z, b1.z) - fmax(a0.z, a1.z) > reach) return false;
  return true;
}

__device__ __forceinline__ void emit(int* counter, int capacity, int* out_v, int* out_t, int type, int a, int b,
                                     int c, int d, double sq, unsigned long long* min_sq) {
  int slot = atomicAdd(counter, 1);
  if (slot < capacity) {
    out_v[4 * slot] = a; out_v[4 * slot + 1] = b; out_v[4 * slot + 2] = c; out_v[4 * slot + 3] = d;
    out_t[slot] = type;
  }
  atomicMin(min_sq, (unsigned long long)__double_as_longlong(sq));  // non-negative doubles order as bits
}

__global__ void vertex_triangle_kernel(const double* pos, const int* verts, int nv, const int* tris,
                                       const double* params, int mask, const int* head, const int* next,
                                       const long long* cells, const double* spheres, int* counter, int capacity,
                                       int* out_v, int* out_t, unsigned long long* min_sq) {
  long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;  // one thread per (vertex, neighbour cell)
  if (gid >= 27LL * nv) return;
  int s = (int)(gid / 27), o = (int)(gid % 27);
  int dx = o / 9 - 1, dy = (o / 3) % 3 - 1, dz = o % 3 - 1;
  double band_sq = params[0] * params[0], h = params[1];
  int v = verts[s];
  V3 p = ld(pos, v);
  long long c[3];
  cell_of(p, h, c);
      {
        long long x = c[0] + dx, y = c[1] + dy, z = c[2] + dz;
        for (int t = head[hash3(x, y, z, mask)]; t >= 0; t = next[t]) {
          const long long* tc = cells + 3 * t;
          if (tc[0] != x || tc[1] != y || tc[2] != z) continue;
          if (!sphere_near(p, spheres + 4 * t, 0.0, params[0])) continue;
          int i0 = tris[3 * t], i1 = tris[3 * t + 1], i2 = tris[3 * t + 2];
          if (i0 == v || i1 == v || i2 == v) continue;
          double sq = point_triangle(p, ld(pos, i0), ld(pos, i1), ld(pos, i2));
          if (sq <= band_sq) emit(counter, capacity, out_v, out_t, 0, v, i0, i1, i2, sq, min_sq);
        }
      }
}

__global__ void edge_edge_kernel(const double* pos, const int* edges, int ne, const double* params, int mask,
                                 const int* head, const int* next, const long long* cells, const double* spheres,
                                 int* counter, int capacity, int* out_v, int* out_t, unsigned long long* min_sq) {
  long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;  // one thread per (edge, neighbour cell)
  if (gid >= 27LL * ne) return;
  int a = (int)(gid / 27), o = (int)(gid % 27);
  int dx = o / 9 - 1, dy = (o / 3) % 3 - 1, dz = o % 3 - 1;
  double band_sq = params[0] * params[0];
  int a0 = edges[2 * a], a1 = edges[2 * a + 1];
  V3 p0 = ld(pos, a0), p1 = ld(pos, a1);
  const long long* c = cells + 3 * a;
  V3 mid = {spheres[4 * a], spheres[4 * a + 1], spheres[4 * a + 2]};
  double ra = spheres[4 * a + 3];
      {
        long long x = c[0] + dx, y = c[1] + dy, z = c[2] + dz;
        for (int b = head[hash3(x, y, z, mask)]; b >= 0; b = next[b]) {
          if (b <= a) continue;  // each unordered pair once, never a self-pair
          const long long* bc = cells + 3 * b;
          if (bc[0] != x || bc[1] != y || bc[2] != z) continue;
          if (!sphere_near(mid, spheres + 4 * b, ra, params[0])) continue;
          int b0 = edges[2 * b], b1 = edges[2 * b + 1];
          if (b0 == a0 || b0 == a1 || b1 == a0 || b1 == a1) continue;
          V3 q0 = ld(pos, b0), q1 = ld(pos, b1);
          if (!boxes_near(p0, p1, q0, q1, params[0])) continue;
          double sq = edge_edge(p0, p1, q0, q1);
          if (sq <= band_sq) emit(counter, capacity, out_v, out_t, 1, a0, a1, b0, b1, sq, min_sq);
        }
      }
}

// Padding as on the host: vertex 0 four times, type 0, invalid.
__global__ void finalize_kernel(const int* counter, int capacity, int* out_v, int* out_t, bool* valid,
                                const unsigned long long* min_sq, int* count_out, double* min_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int found = *counter;
  if (i == 0) {
    *count_out = found;
    *min_out = __longlong_as_double((long long)*min_sq);
  }
  if (i >= capacity) return;
  bool live = i < found;
  valid[i] = live;
  if (!live) {
    out_v[4 * i] = out_v[4 * i + 1] = out_v[4 * i + 2] = out_v[4 * i + 3] = 0;
    out_t[i] = 0;
  }
}

__global__ void reset_kernel(int* counter, unsigned long long* min_sq) {
  *counter = 0;
  *min_sq = (unsigned long long)__double_as_longlong(__longlong_as_double(0x7ff0000000000000LL));  // +inf
}

static inline int blocks(long long n, int t) { return (int)((n + t - 1) / t); }

static ffi::Error DetectImpl(cudaStream_t stream, int64_t table, ffi::Buffer<ffi::F64> positions,
                             ffi::Buffer<ffi::S32> vertices, ffi::Buffer<ffi::S32> triangles,
                             ffi::Buffer<ffi::S32> edges, ffi::Buffer<ffi::F64> params,
                             ffi::ResultBuffer<ffi::S32> pair_vertices, ffi::ResultBuffer<ffi::S32> pair_type,
                             ffi::ResultBuffer<ffi::PRED> pair_valid, ffi::ResultBuffer<ffi::S32> count,
                             ffi::ResultBuffer<ffi::F64> min_sq_out, ffi::ResultBuffer<ffi::S32> work_int,
                             ffi::ResultBuffer<ffi::S64> work_cells, ffi::ResultBuffer<ffi::F64> work_spheres) {
  if (table <= 0 || (table & (table - 1))) return ffi::Error::InvalidArgument("detect: table must be a power of two");
  int nv = (int)vertices.element_count();
  int nt = (int)(triangles.element_count() / 3);
  int ne = (int)(edges.element_count() / 2);
  int capacity = (int)pair_type->element_count();
  if (positions.element_count() % 3 || triangles.element_count() % 3 || edges.element_count() % 2)
    return ffi::Error::InvalidArgument("detect: an array's length does not match its row width");
  if (params.element_count() != 3 || pair_vertices->element_count() != 4 * (size_t)capacity ||
      pair_valid->element_count() != (size_t)capacity || count->element_count() != 1 || min_sq_out->element_count() != 1)
    return ffi::Error::InvalidArgument("detect: parameter or result sizes do not match");
  if (work_int->element_count() < 4 + 2 * (size_t)table + (size_t)nt + (size_t)ne ||
      work_cells->element_count() < 3 * ((size_t)nt + (size_t)ne) ||
      work_spheres->element_count() < 4 * ((size_t)nt + (size_t)ne))
    return ffi::Error::InvalidArgument("detect: work buffer too small");
  int mask = (int)table - 1;
  // Work layout (ints): min_sq (u64, first so it is 8-byte aligned) | counter | pad | tri head [table] |
  // edge head [table] | tri next [nt] | edge next [ne]. kernels.py sizes it as 4 + 2 table + nt + ne.
  int* w = work_int->typed_data();
  unsigned long long* min_sq = reinterpret_cast<unsigned long long*>(w);
  int* counter = w + 2;
  int* tri_head = w + 4;
  int* edge_head = tri_head + table;
  int* tri_next = edge_head + table;
  int* edge_next = tri_next + nt;
  long long* tri_cells = reinterpret_cast<long long*>(work_cells->typed_data());
  long long* edge_cells = tri_cells + 3 * (size_t)nt;
  double* tri_spheres = work_spheres->typed_data();
  double* edge_spheres = tri_spheres + 4 * (size_t)nt;

  // params = [band, triangle cell, edge cell] stay on the device (no host sync); kernels read them.
  const double* prm = params.typed_data();
  cudaMemsetAsync(tri_head, 0xff, sizeof(int) * 2 * table, stream);
  reset_kernel<<<1, 1, 0, stream>>>(counter, min_sq);
  const int T = 128;
  if (nt) insert_kernel<<<blocks(nt, T), T, 0, stream>>>(positions.typed_data(), triangles.typed_data(), 3, nt, prm + 1,
                                                        mask, tri_head, tri_next, tri_cells, tri_spheres);
  if (ne) insert_kernel<<<blocks(ne, T), T, 0, stream>>>(positions.typed_data(), edges.typed_data(), 2, ne, prm + 2,
                                                        mask, edge_head, edge_next, edge_cells, edge_spheres);
  if (nv && nt)
    vertex_triangle_kernel<<<blocks(27LL * nv, T), T, 0, stream>>>(positions.typed_data(), vertices.typed_data(), nv,
                                                            triangles.typed_data(), prm, mask, tri_head, tri_next,
                                                            tri_cells, tri_spheres, counter, capacity,
                                                            pair_vertices->typed_data(), pair_type->typed_data(), min_sq);
  if (ne)
    edge_edge_kernel<<<blocks(27LL * ne, T), T, 0, stream>>>(positions.typed_data(), edges.typed_data(), ne, prm, mask,
                                                      edge_head, edge_next, edge_cells, edge_spheres, counter, capacity,
                                                      pair_vertices->typed_data(), pair_type->typed_data(), min_sq);
  finalize_kernel<<<blocks(capacity > 0 ? capacity : 1, T), T, 0, stream>>>(
      counter, capacity, pair_vertices->typed_data(), pair_type->typed_data(), pair_valid->typed_data(), min_sq,
      count->typed_data(), min_sq_out->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(Detect, DetectImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<int64_t>("table")
                                  .Arg<ffi::Buffer<ffi::F64>>()   // positions (N, 3)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // surface vertices (S,)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // surface triangles (T, 3)
                                  .Arg<ffi::Buffer<ffi::S32>>()   // surface edges (E, 2)
                                  .Arg<ffi::Buffer<ffi::F64>>()   // [band, triangle cell, edge cell]
                                  .Ret<ffi::Buffer<ffi::S32>>()   // pair vertices (capacity, 4)
                                  .Ret<ffi::Buffer<ffi::S32>>()   // pair type (capacity,)
                                  .Ret<ffi::Buffer<ffi::PRED>>()  // pair valid (capacity,)
                                  .Ret<ffi::Buffer<ffi::S32>>()   // pairs found, before capping (1,)
                                  .Ret<ffi::Buffer<ffi::F64>>()   // smallest squared distance found (1,)
                                  .Ret<ffi::Buffer<ffi::S32>>()   // work: heads, nexts, counter
                                  .Ret<ffi::Buffer<ffi::S64>>()   // work: primitive cells
                                  .Ret<ffi::Buffer<ffi::F64>>(), NEWTON_MK_TRAITS); // work: primitive bounding spheres
