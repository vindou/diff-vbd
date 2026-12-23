"""CUDA kernels of the trilinear SDF basis (research programme, (b) of the 2026-12-15 amendment): stage 1.

``cuda/tri.cu`` holds the energy, gradient and assembled projected Hessian of one implicit-Euler step on a
``QuadratureModel``, the block-Jacobi inverse, the masked block-sparse product and block-Jacobi PCG. This module
builds it (``python -m diff_vbd.solver.implicit.gpu --nvcc PATH``), loads it, and prepares the model's device layout:
points grouped by element (a cell piece with 8 distinct nodes) and the 3x3 block-sparse pattern of the elements'
node blocks.

Build directory: ``$DIFF_VBD_IMPLICIT_CUDA_BUILD`` or ``~/.cache/diff_vbd/implicit/<source hash>``. The loader
refuses a directory whose manifest does not match the source.
"""

import argparse
import ctypes
import dataclasses
import functools
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

from diff_vbd.solver.implicit.model import QuadratureModel

SOURCE = pathlib.Path(__file__).resolve().parent / "cuda" / "tri.cu"
FLAGS = ("-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC", "-fmad=true")
_registered = False


def source_hash(arch: str) -> str:
    digest = hashlib.sha256(SOURCE.read_bytes())
    digest.update(repr((FLAGS, arch)).encode())
    return digest.hexdigest()[:16]


def build_dir(arch: str = "sm_89") -> pathlib.Path:
    override = os.environ.get("DIFF_VBD_IMPLICIT_CUDA_BUILD")
    if override:
        return pathlib.Path(override).expanduser()
    return pathlib.Path("~/.cache/diff_vbd/implicit").expanduser() / source_hash(arch)


def build(nvcc: str, out: str | None = None, arch: str = "sm_89") -> pathlib.Path:
    from jax import ffi

    directory = pathlib.Path(out).expanduser() if out else build_dir(arch)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").unlink(missing_ok=True)
    command = [nvcc, *FLAGS, f"-arch={arch}", f"-I{ffi.include_dir()}", str(SOURCE), "-o", str(directory / "libtri.so")]
    subprocess.run(command, check=True)
    (directory / "manifest.json").write_text(json.dumps(dict(source_hash=source_hash(arch), arch=arch,
                                                             command=" ".join(command))))
    return directory


def register(arch: str = "sm_89") -> None:
    global _registered
    if _registered:
        return
    import jax

    directory = build_dir(arch)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("source_hash") != source_hash(manifest.get("arch", arch)):
        raise RuntimeError(f"{directory}: built from other sources; rebuild with python -m diff_vbd.solver.implicit.gpu")
    handle = ctypes.cdll.LoadLibrary(str(directory / "libtri.so"))
    for symbol, target in (("TriAssemble", "tri_assemble"), ("TriJacobi", "tri_jacobi"),
                           ("TriJacobiPsd", "tri_jacobi_psd"), ("TriMatvec", "tri_matvec"),
                           ("TriPcg", "tri_pcg"), ("TriContact", "tri_contact"), ("TriMaxStep", "tri_max_step"),
                           ("TriPcgp", "tri_pcgp"), ("TriPcgpMg", "tri_pcgp_mg"), ("TriCblocks", "tri_cblocks"),
                           ("TriPchol", "tri_pchol"), ("TriPcholL", "tri_pchol_l"), ("TriCcontact", "tri_ccontact")):
        jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(handle, symbol)), platform="CUDA")
    _registered = True


@dataclasses.dataclass(frozen=True)
class DeviceLayout:
    """Host arrays of the device layout (moved to the device by ``GpuOperator``)."""

    order: np.ndarray  #: (Q,) the model's point index of each sorted point
    enodes: np.ndarray  #: (E, 8) int32
    pofs: np.ndarray  #: (E + 1,) int32 point offsets
    rowptr: np.ndarray  #: (N + 1,) int32
    cols: np.ndarray  #: (nnz,) int32
    diag: np.ndarray  #: (N,) int32 slot of each row's diagonal block
    slots: np.ndarray  #: (E, 64) int32 slot of (node a, node b) of each element
    point_element: np.ndarray  #: (Q,) element of each point, in the model's order


def layout(model: QuadratureModel) -> DeviceLayout:
    enodes, inverse = np.unique(np.asarray(model.point_nodes), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=enodes.shape[0])
    pofs = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    n = model.num_nodes
    rows = np.repeat(enodes, 8, axis=1).astype(np.int64)  # (E, 64): a = k // 8
    cols = np.tile(enodes, (1, 8)).astype(np.int64)  # b = k % 8
    keys = rows * n + cols
    unique = np.unique(keys)
    slots = np.searchsorted(unique, keys).astype(np.int32)
    urow, ucol = unique // n, unique % n
    rowptr = np.concatenate([[0], np.cumsum(np.bincount(urow, minlength=n))]).astype(np.int32)
    diag = np.searchsorted(unique, np.arange(n, dtype=np.int64) * (n + 1)).astype(np.int32)
    assert np.all(unique[diag] == np.arange(n) * (n + 1)), "a node in no element"
    return DeviceLayout(order=order, enodes=enodes.astype(np.int32), pofs=pofs, rowptr=rowptr,
                        cols=ucol.astype(np.int32), diag=diag, slots=slots, point_element=inverse)


class GpuOperator:
    """The stage-1 kernels on one model, material and load (no contact)."""

    def __init__(self, model: QuadratureModel, material, gravity, *, fixed: np.ndarray, dt: float | None,
                 density: float | None = None, contact=None):
        import jax
        import jax.numpy as jnp

        register()
        self.layout = lay = layout(model)
        o = lay.order
        rho = float(material.density) if density is None else density
        self.n = model.num_nodes
        self.ne = lay.enodes.shape[0]
        self.nnz = lay.cols.size
        dev = lambda a, t=jnp.float64: jnp.asarray(np.ascontiguousarray(a), dtype=t)
        self.B = dev(np.asarray(model.basis)[o])
        self.dB = dev(np.asarray(model.grad_basis)[o])
        self.w = dev(np.asarray(model.weight)[o])
        self.wm = dev(np.asarray(model.mass_weight)[o] * rho)
        self.enodes, self.pofs = dev(lay.enodes, jnp.int32), dev(lay.pofs, jnp.int32)
        self.slots = dev(lay.slots, jnp.int32)
        self.pelem = dev(np.repeat(np.arange(self.ne), np.diff(lay.pofs)), jnp.int32)
        self.rowptr, self.cols, self.diag = dev(lay.rowptr, jnp.int32), dev(lay.cols, jnp.int32), dev(lay.diag, jnp.int32)
        self.free = dev((~np.asarray(fixed, dtype=bool)).astype(np.float64))
        inv_dt2 = 0.0 if dt is None else 1.0 / dt**2
        g = np.asarray(gravity, dtype=np.float64)
        self.prm = dev(np.array([float(material.mu), float(material.lam), inv_dt2, *g]))
        n, ne, nnz = self.n, self.ne, self.nnz

        nq = int(self.w.shape[0])

        def assemble(u, ut, flags):
            shapes = (jax.ShapeDtypeStruct((ne,), jnp.float64), jax.ShapeDtypeStruct((n, 3), jnp.float64),
                      jax.ShapeDtypeStruct((nnz, 9), jnp.float64),
                      jax.ShapeDtypeStruct((45 * nq if flags & 2 else 1,), jnp.float64))
            return jax.ffi.ffi_call("tri_assemble", shapes)(self.prm, u, ut, self.enodes, self.pofs, self.B, self.dB,
                                                            self.w, self.wm, self.slots, self.pelem,
                                                            flags=np.int32(flags))[:3]

        def energy(u, ut):
            return jnp.sum(assemble(u, ut, 0)[0])

        def gradient(u, ut):
            e, g, _ = assemble(u, ut, 1)
            return jnp.sum(e), g * self.free[:, None]

        def hessian(u, ut):
            e, g, vals = assemble(u, ut, 3)
            jinv = jax.ffi.ffi_call("tri_jacobi", jax.ShapeDtypeStruct((n, 9), jnp.float64))(vals, self.diag, self.free)
            return jnp.sum(e), g * self.free[:, None], vals, jinv

        def matvec(vals, x):
            return jax.ffi.ffi_call("tri_matvec", jax.ShapeDtypeStruct((n, 3), jnp.float64))(
                vals, self.rowptr, self.cols, self.free, x)

        def pcg(vals, jinv, b, rtol, maxiter):
            shapes = (jax.ShapeDtypeStruct((n, 3), jnp.float64), jax.ShapeDtypeStruct((1,), jnp.int32),
                      jax.ShapeDtypeStruct((12 * n + 16,), jnp.float64))
            x, k, _ = jax.ffi.ffi_call("tri_pcg", shapes)(jnp.reshape(rtol, (1,)).astype(jnp.float64), b, vals,
                                                          self.rowptr, self.cols, jinv, self.free,
                                                          maxiter=np.int32(maxiter))
            return x, k[0]

        if contact is not None:
            self._setup_contact(contact, dt)
        self.assemble_raw = assemble
        self.energy = jax.jit(energy)
        self.gradient = jax.jit(gradient)
        self.hessian = jax.jit(hessian)
        self.matvec = jax.jit(matvec)
        self.pcg = jax.jit(pcg, static_argnums=(4,))


def element_of_rows(enodes: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Index into ``enodes`` of each row of ``rows`` (both (., 8)); every row must be an element."""
    lookup = {tuple(r): i for i, r in enumerate(np.asarray(enodes).tolist())}
    out = np.array([lookup.get(tuple(r), -1) for r in np.asarray(rows).tolist()], dtype=np.int32)
    if (out < 0).any():
        raise ValueError(f"{int((out < 0).sum())} contact points do not sit in an element of the model")
    return out


def collider_records(colliders) -> np.ndarray:
    """(C, 10) records: kind, normal (3), offset, center (3), radius, outside."""
    c = colliders
    return np.concatenate([c.kind[:, None].astype(np.float64), c.normal, c.offset[:, None], c.center,
                           c.radius[:, None], c.outside[:, None].astype(np.float64)], axis=1)


def _setup_contact(self, contact, dt):
    import jax
    import jax.numpy as jnp

    s = contact.samples
    dev = lambda a, t=jnp.float64: jnp.asarray(np.ascontiguousarray(a), dtype=t)
    self.contact = contact
    self.col = dev(collider_records(contact.colliders))
    self.nc = int(contact.colliders.kind.shape[0])
    self.snodes, self.sbasis = dev(s.nodes, jnp.int32), dev(s.basis)
    self.spoints, self.sweight = dev(s.points), dev(s.weight)
    self.selem = dev(element_of_rows(self.layout.enodes, s.nodes), jnp.int32)
    kp, kn, kb = contact.constraint_points()
    self.kpoints, self.knodes, self.kbasis = dev(kp), dev(kn, jnp.int32), dev(kb)
    self.num_constraint_points = int(kp.shape[0])
    use_friction = contact.friction > 0.0 and dt is not None
    eps_vh = contact.eps_v * (1.0 if dt is None else dt)
    self.cprm = dev(np.array([contact.d_hat, contact.kappa_area, contact.friction, eps_vh, float(use_friction)]))
    self.sprm = dev(np.array([contact.separation, contact.gap_fraction]))
    n, nnz, ns = self.n, self.nnz, s.count

    def contact_terms(u, uprev, flags):
        shapes = (jax.ShapeDtypeStruct((ns,), jnp.float64), jax.ShapeDtypeStruct((n, 3), jnp.float64),
                  jax.ShapeDtypeStruct((nnz, 9), jnp.float64))
        return jax.ffi.ffi_call("tri_contact", shapes)(self.cprm, self.col, u, uprev, self.snodes, self.sbasis,
                                                       self.spoints, self.sweight, self.selem, self.slots,
                                                       flags=np.int32(flags))

    def max_step(u, d, exclude):
        a = jax.ffi.ffi_call("tri_max_step", jax.ShapeDtypeStruct((1,), jnp.float64))(
            self.sprm, self.col, u, d * self.free[:, None], self.knodes, self.kbasis, self.kpoints,
            exclude.astype(jnp.int32))
        return jnp.minimum(1.0, contact.gap_fraction * a[0])

    self.kelem = dev(element_of_rows(self.layout.enodes, kn), jnp.int32)

    def constraint_blocks(pts, normals, weights):
        """sum_m w_m a_m a_m^T in the block pattern (pts index the constraint points; pad with w = 0)."""
        return jax.ffi.ffi_call("tri_cblocks", jax.ShapeDtypeStruct((nnz, 9), jnp.float64))(
            pts.astype(jnp.int32), normals, weights, self.knodes, self.kbasis, self.kelem, self.slots)

    self.constraint_blocks = jax.jit(constraint_blocks)
    self.contact_terms_raw = contact_terms
    self.contact_terms = jax.jit(contact_terms, static_argnums=(2,))
    self.max_step = jax.jit(max_step)
    self.exclude_none = jnp.zeros((self.num_constraint_points, self.nc), dtype=jnp.int32)


GpuOperator._setup_contact = _setup_contact


#: exact elastic Hessian in the Newton products (iteration 196): the point Hessians are not projected onto the PSD
#: cone, so post-landing steps converge superlinearly (bowl 32 -17 % time, -22 % Newton; gyroid neutral); CG stops at
#: non-positive curvature. DIFF_VBD_IMPLICIT_EXACT_HESS=0 restores the projected Hessian.
EXACT_HESS = os.environ.get("DIFF_VBD_IMPLICIT_EXACT_HESS", "1") != "0"
#: with the exact Hessian, one assembly and an eigenvalue-clamped block-Jacobi (iteration 197) instead of a second,
#: projected assembly for the preconditioner: gyroid 1/32 -9 %, bowl 32 -15 %, gyroid 1/16 -12 % (linbox01). On by default;
#: DIFF_VBD_IMPLICIT_ONE_ASSEMBLY=0 restores the two assemblies.
ONE_ASSEMBLY = os.environ.get("DIFF_VBD_IMPLICIT_ONE_ASSEMBLY", "1") != "0"
#: the projected PCG's products read a float32 copy of the block values, with double vectors and accumulation
#: (iteration 211): a CG iteration is the matrix read (~31 MB of doubles at h = 1/32, iteration 210)
PCGP_F32 = os.environ.get("DIFF_VBD_IMPLICIT_PCGP_F32", "0") != "0"


def make_gpu_problem():
    """``GpuProblem``: ``newton.Problem`` with its device work on the CUDA kernels (stage 2/3 hybrid).

    The Newton loop, line search, working-set rounds, multipliers and projector are ``Problem``'s own (host); energy,
    gradient, assembled Hessian and Jacobi, products, both PCGs and the feasible step run in ``tri.cu``. Same
    mathematics, so trajectories agree with the JAX reference to round-off amplified by the iterations.
    """
    import jax
    import jax.numpy as jnp

    from diff_vbd.solver.implicit.newton import Problem

    import time

    import scipy.sparse

    from diff_vbd.solver.implicit import newton

    from diff_vbd.solver.implicit import contact as contact_lib

    DEVICE_WS = os.environ.get("DIFF_VBD_IMPLICIT_DEVICE_WS", "1") != "0"
    ADD_MAX = 8192  #: capacity of a device round's add list
    HOST_EIG_MAX = int(os.environ.get("DIFF_VBD_IMPLICIT_HOST_EIG_MAX", "256"))  #: t_pad up to which numpy factors
    BLEND = os.environ.get("DIFF_VBD_IMPLICIT_BLEND", "0") != "0"  #: blend targeted and homogeneous directions (iteration 185)
    BLEND_THETA = float(os.environ.get("DIFF_VBD_IMPLICIT_BLEND_THETA", "0.5"))
    #: release rule of the working set: "minnorm" (Problem's min-norm multipliers, the reference) or "nnls" (research,
    #: iteration 179: keep the support of the nonnegative least-squares multipliers, which is linearly independent; the
    #: min-norm multipliers of a strongly rank-deficient set released points the next round re-added, h = 1/64 stall;
    #: it stalled gyroid h = 1/16 step 13) or "noreturn" (research: min-norm, but a point released and then re-added
    #: within one direction is not released again)
    RELEASE = os.environ.get("DIFF_VBD_IMPLICIT_RELEASE", "minnorm")

    def _gram(rows_l, vals, weight, t_pad):
        wv = vals * weight[:, None]
        outer = wv[:, :, None] * vals[:, None, :]
        return jnp.zeros((t_pad, t_pad)).at[rows_l[:, :, None], rows_l[:, None, :]].add(outer, mode="drop")

    def _factors_raw(rows_l, vals, weight, t_pad):
        """Eigenvectors of G = A diag(weight) A^T, largest first, with 1/w for w > 1e-12 w_max (else 0), and the rank."""
        w, v = jnp.linalg.eigh(_gram(rows_l, vals, weight, t_pad))
        w, v = w[::-1], v[:, ::-1]
        keep = w > 1e-12 * jnp.maximum(w[0], 1e-300)
        return v, jnp.where(keep, 1.0 / jnp.where(keep, w, 1.0), 0.0), jnp.sum(keep)

    _factors = jax.jit(_factors_raw, static_argnums=(3,))

    def _host_factors(rows_l, vals, weight, t_pad):
        """``_factors_raw`` in numpy, for small t (a device eigh costs 2-5 ms at n <= 256 on linbox03, numpy on one
        thread 0.4-1.1 ms below 128; iteration 175). Also returns the dense A (t_pad x m_pad)."""
        m_pad = rows_l.shape[0]
        a = np.zeros((t_pad + 1, m_pad))
        np.add.at(a, (rows_l, np.broadcast_to(np.arange(m_pad)[:, None], rows_l.shape)), vals)
        a = a[:t_pad]
        w, v = np.linalg.eigh((a * weight) @ a.T)
        w, v = w[::-1], v[:, ::-1]
        keep = w > 1e-12 * max(w[0], 1e-300)
        return v, np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0), int(keep.sum()), a

    def _at(rows_l, vals, y):  # A^T y, y on the touched rows
        return jnp.sum(vals * jnp.append(y, 0.0)[rows_l], axis=1)

    def _a(rows_l, vals, r, t_pad):  # A r
        return jnp.zeros(t_pad).at[rows_l].add(vals * r[:, None], mode="drop")

    @functools.partial(jax.jit, static_argnums=(5,))
    def _dofs_for(rows_l, vals, v, winv, r, t_pad):
        x = _a(rows_l, vals, r, t_pad)
        return v @ (winv * (v.T @ x))

    @jax.jit
    def _mult_for(rows_l, vals, v, winv, g_t):
        return _at(rows_l, vals, v @ (winv * (v.T @ g_t)))

    @functools.partial(jax.jit, static_argnums=(6, 7))
    def _prune(rows_l, vals, g_t, column, valid, gscale, t_pad, max_rounds):
        """The pruned least-squares multipliers of ``Problem._active_set``, with LSQR replaced by its limit."""

        def body(state):
            alive, _, rounds, _ = state
            v, winv, _ = _factors_raw(rows_l, vals, alive.astype(jnp.float64), t_pad)
            lam = _at(rows_l, vals, v @ (winv * (v.T @ g_t))) * alive
            neg = (lam * column < -1e-8 * gscale) & alive
            alive_new = alive & ~neg
            settled = ~jnp.any(neg) | ~jnp.any(alive_new)
            return alive_new, lam, rounds + 1, settled

        def cond(state):
            return (~state[3]) & (state[2] < max_rounds)

        state = (valid, jnp.zeros(valid.shape), jnp.int32(0), jnp.bool_(False))
        _, lam, rounds, settled = jax.lax.while_loop(cond, body, state)
        return lam, rounds, settled

    @functools.partial(jax.jit, static_argnums=(5,))
    def _keep_resid(rows_l, vals, keep, g_t, rest, t_pad):
        v, winv, _ = _factors_raw(rows_l, vals, keep, t_pad)
        q = v * (winv > 0.0)[None, :]
        r_t = g_t - q @ (q.T @ g_t)
        return jnp.sqrt(jnp.sum(r_t * r_t) + rest)

    @jax.jit
    def _proj_resid(q, sub, g, mask, nt):
        r_t = sub - q @ (q.T @ sub)
        r_t = jnp.where(jnp.arange(sub.shape[0]) < nt, r_t, 0.0)
        rest = jnp.sum(jnp.where(mask, 0.0, g * g))
        return jnp.sqrt(jnp.sum(r_t * r_t) + rest)

    class GpuProblem(Problem):
        def __init__(self, model, material, gravity, *, fixed, dt=None, contact=None):
            super().__init__(model, material, gravity, fixed=fixed, dt=dt, contact=contact)
            op = self.gpu = GpuOperator(model, material, gravity, fixed=fixed, dt=dt, contact=contact)
            self._free_host = (~np.asarray(fixed, dtype=bool)).astype(np.float64)
            n = op.n
            has_contact = contact is not None

            def energy(u, ut, up):
                e = jnp.sum(op_assemble(u, ut, 0)[0])
                if has_contact:
                    e = e + jnp.sum(op.contact_terms_raw(u, up, 0)[0])
                return e

            def gradient(u, ut, up):
                g = op_assemble(u, ut, 1)[1]
                if has_contact:
                    g = g + op.contact_terms_raw(u, up, 1)[1]
                return g * op.free[:, None]

            def hessian_data(u, up):
                if EXACT_HESS and ONE_ASSEMBLY:
                    # one exact assembly; the preconditioner from its eigenvalue-clamped diagonal blocks (iteration 197)
                    _, _, vals = op_assemble(u, u, 2 | 4)
                    if has_contact:
                        vals = vals + op.contact_terms_raw(u, up, 2)[2]
                    jinv = jax.ffi.ffi_call("tri_jacobi_psd", jax.ShapeDtypeStruct((n, 9), jnp.float64))(
                        vals, op.diag, op.free)
                    return vals, jinv
                _, _, vals = op_assemble(u, u, 2)
                if has_contact:
                    cvals = op.contact_terms_raw(u, up, 2)[2]
                    vals = vals + cvals
                jinv = jax.ffi.ffi_call("tri_jacobi", jax.ShapeDtypeStruct((n, 9), jnp.float64))(vals, op.diag, op.free)
                if EXACT_HESS:
                    # the elastic point Hessians unprojected (tri_assemble flag 4) for the products, as newton_mk's
                    # exact Hessian-vector products; the preconditioner stays the projected (SPD) block-Jacobi
                    _, _, vals = op_assemble(u, u, 2 | 4)
                    if has_contact:
                        vals = vals + cvals
                return vals, jinv

            def pcgp(vals, jinv, b, rtol, idx, q, counts, maxiter):
                shapes = (jax.ShapeDtypeStruct((n, 3), jnp.float64), jax.ShapeDtypeStruct((1,), jnp.int32),
                          jax.ShapeDtypeStruct((20 * n + 16 + 2 * q.shape[1],), jnp.float64))
                # float32 block values for the CG products (iteration 211, opt-in): the products are bandwidth-bound
                vals32 = vals.astype(jnp.float32) if PCGP_F32 else jnp.zeros((0,), jnp.float32)
                x, k, _ = jax.ffi.ffi_call("tri_pcgp", shapes)(jnp.reshape(rtol, (1,)).astype(jnp.float64), counts, b,
                                                              vals, op.rowptr, op.cols, jinv, op.free, idx, q, vals32,
                                                              maxiter=np.int32(maxiter))
                return x, k[0]

            op_assemble = op.assemble_raw
            self._energy = jax.jit(energy)
            self._gradient = jax.jit(gradient)
            self._hessian_data = jax.jit(hessian_data)
            self.hvp = op.matvec
            self.pcg = op.pcg
            self._pcgp = jax.jit(pcgp, static_argnums=(7,))
            if has_contact:
                self._max_step = lambda u, d, ex: op.max_step(u, d, ex)
                self.pcg_projected = self._pcg_projected
                sep = contact.separation
                kdev = self._kdev
                free3 = self.free

                @functools.partial(jax.jit, static_argnums=(6, 7, 8, 9, 12))
                def ws_round(c, dinv, g, packed, gaps, normals, m_pad, t_pad, maxiter, add_max, rtol, targets,
                             host_eig):
                    """One working-set round of ``Problem._direction`` in one call: projector, particular solution,
                    projected PCG, crossing test with its ratio band, release multipliers. One int vector out."""
                    o = 0
                    rows_l = packed[o:o + 24 * m_pad].reshape(m_pad, 24).astype(jnp.int32); o += 24 * m_pad
                    vals = packed[o:o + 24 * m_pad].reshape(m_pad, 24); o += 24 * m_pad
                    rhs = packed[o:o + m_pad]; o += m_pad
                    pair = packed[o:o + m_pad].astype(jnp.int32); o += m_pad
                    idx = packed[o:o + t_pad].astype(jnp.int32); o += t_pad
                    nt = packed[o].astype(jnp.int32)
                    count = packed[o + 1].astype(jnp.int32)
                    o += 2
                    if host_eig:
                        v = packed[o:o + t_pad * t_pad].reshape(t_pad, t_pad); o += t_pad * t_pad
                        winv = packed[o:o + t_pad]; o += t_pad
                        rank = packed[o].astype(jnp.int32)
                    else:
                        weight = (jnp.arange(m_pad) < count).astype(jnp.float64)
                        v, winv, rank = _factors_raw(rows_l, vals, weight, t_pad)
                    q = v * (winv > 0.0)[None, :]
                    tmask = jnp.arange(t_pad) < nt
                    y = v @ (winv * (v.T @ _a(rows_l, vals, rhs, t_pad)))
                    d_p = jnp.zeros(n * 3).at[idx].add(jnp.where(tmask, y, 0.0)).reshape(n, 3) * free3
                    b = -(g + op.matvec(c, d_p) * free3)
                    counts = jnp.stack([nt, rank.astype(jnp.int32)])
                    dd, k = pcgp(c, dinv, b, rtol, idx, q, counts, maxiter)
                    d = dd + d_p
                    # crossing test (Problem._direction.crossing), in the same order as np.argwhere
                    ds = contact_lib.sample_values(kdev, d * free3)
                    after = gaps + jnp.einsum("si,sci->sc", ds, normals)
                    cand = (after < sep) & (targets | (gaps < newton.NEAR_MULT * sep))
                    far = cand & (gaps >= newton.NEAR_MULT * sep)
                    tc = (gaps - sep) / jnp.maximum(gaps - after, 1e-300)
                    tmin = jnp.min(jnp.where(far, tc, jnp.inf))
                    cand = cand & (~far | (tc <= newton.ADD_BAND * tmin))
                    inset = jnp.zeros(gaps.size, bool).at[jnp.where(jnp.arange(m_pad) < count, pair, gaps.size)].set(
                        True, mode="drop").reshape(gaps.shape)
                    cand = (cand & ~inset).reshape(-1)
                    n_add = jnp.sum(cand)
                    add_idx = jnp.nonzero(cand, size=add_max, fill_value=-1)[0]
                    # release multipliers mu = A^T G^+ (H d + g) on the touched rows
                    r = (op.matvec(c, d) * free3 + g).reshape(-1)[idx]
                    mu = _at(rows_l, vals, v @ (winv * (v.T @ jnp.where(tmask, r, 0.0))))
                    col = jnp.sqrt(jnp.sum(vals * vals, axis=1))
                    gnorm = jnp.maximum(jnp.linalg.norm(g), 1e-300)
                    keep = ~(mu * col < -1e-8 * gnorm)
                    out = jnp.concatenate([jnp.stack([k.astype(jnp.int32), n_add.astype(jnp.int32), rank.astype(jnp.int32)]),
                                           add_idx.astype(jnp.int32), keep.astype(jnp.int32)])
                    return d, out

                self._ws_round = ws_round
                energy_j = self._energy

                constraints_j = self._constraints
                # opt-in (iteration 235, gpu_device.HELD_GUARD): held pairs with a^T d < 0 also cap the step at half
                # their gap; the host path excludes held pairs from max_step the same way as the device path
                held_guard = os.environ.get("DIFF_VBD_IMPLICIT_HELD_GUARD", "0") != "0"

                @jax.jit
                def post_direction(u, d, g, exclude, ut, up):
                    slope = jnp.sum(g * d)
                    step = op.max_step(u, d, exclude)
                    if held_guard:
                        gaps_h, normals_h = constraints_j(u)
                        rate = jnp.einsum("si,sci->sc", contact_lib.sample_values(kdev, d * free3), normals_h)
                        leak = exclude.astype(bool) & (rate < 0.0)
                        step = jnp.minimum(step, jnp.min(jnp.where(
                            leak, 0.5 * jnp.maximum(gaps_h, 0.0) / jnp.where(leak, -rate, 1.0), jnp.inf)))
                    return jnp.stack([slope, step, energy_j(u + step * d, ut, up)])

                @jax.jit
                def norm_energy(g, u, ut, up):
                    return jnp.stack([jnp.linalg.norm(g), energy_j(u, ut, up)])

                self._post_direction = post_direction
                self._norm_energy = norm_energy

        # ---- stage 3(a): the working set's linear algebra on the device -------------------------------------
        # Every Gram matrix lives on the t touched degrees of freedom, G = A diag(w) A^T (t x t; t <= 2048 padded at
        # the gyroid h = 1/32 landing, against up to ~31k constraint points). Its eigendecomposition gives the
        # min-norm least-squares multipliers lam = A^T G^+ g (LSQR's limit from zero), the projector's orthonormal
        # basis (the eigenvectors with w > 1e-12 w_max, largest first) and the min-norm solutions of A^T d = r.
        # Shapes are padded to powers of two; padding columns carry zero values and the row index t_pad (dropped).

        def _device_a(self, pairs, normals, threshold):
            nodes = self._knodes[pairs[:, 0]]
            basis = self._kbasis[pairs[:, 0]]
            free = self._free_host  # a host copy: reading self.free waits for the queued device work (iteration 175)
            rows = (nodes[:, :, None] * 3 + np.arange(3)).reshape(len(pairs), 24)
            vals = (basis[:, :, None] * normals[:, None, :] * free[nodes][:, :, None]).reshape(len(pairs), 24)
            if threshold:
                vals = np.where(np.abs(vals) > 1e-14 * max(np.abs(vals).max(), 1e-300), vals, 0.0)
            touched = np.unique(rows[vals != 0.0])
            t_pad = max(8, 1 << (max(len(touched), 1) - 1).bit_length())
            m_pad = max(8, 1 << (len(pairs) - 1).bit_length())
            rows_l = np.full((m_pad, 24), t_pad, np.int32)
            vals_p = np.zeros((m_pad, 24))
            rows_l[:len(pairs)] = np.where(vals != 0.0, np.searchsorted(touched, rows), t_pad)
            vals_p[:len(pairs)] = vals
            return touched, t_pad, rows_l, vals_p, rows, vals

        def _projector(self, pairs, normals):
            if not DEVICE_WS:
                idx, q, a = super()._projector(pairs, normals)
                qh = np.asarray(q)
                self._counts = jnp.asarray(np.array([len(self._pinv[0]), int(np.any(qh != 0.0, axis=0).sum())], np.int32))
                return idx, q, a
            t_start = time.perf_counter()
            count = len(pairs)
            touched, t_pad, rows_l, vals_p, rows, vals = self._device_a(pairs, normals, True)
            rows_l, vals_p = jnp.asarray(rows_l), jnp.asarray(vals_p)
            weight = jnp.asarray((np.arange(vals_p.shape[0]) < count).astype(np.float64))
            v, winv, rank = _factors(rows_l, vals_p, weight, t_pad)
            rank = int(rank)
            r_pad = max(8, 1 << (max(rank, 1) - 1).bit_length())
            q = v[:, :r_pad] * (winv[:r_pad] > 0.0)
            nt = len(touched)

            def dofs_for(r):  # (A A^T)^+ A r on the touched rows
                rp = np.zeros(vals_p.shape[0]); rp[:count] = r
                return np.asarray(_dofs_for(rows_l, vals_p, v, winv, jnp.asarray(rp), t_pad))[:nt]

            def mult_for(g_t):  # A^T (A A^T)^+ g
                gp = np.zeros(t_pad); gp[:nt] = g_t
                return np.asarray(_mult_for(rows_l, vals_p, v, winv, jnp.asarray(gp)))[:count]

            self._pinv = (touched, dofs_for, mult_for)
            idx = np.zeros(t_pad, np.int32)
            idx[:nt] = touched
            self._counts = jnp.asarray(np.array([nt, rank], np.int32))
            cols = np.repeat(np.arange(count), 24)
            a = scipy.sparse.csc_matrix((vals.ravel(), (rows.ravel(), cols)), shape=(self._free_host.size * 3, count))
            a.eliminate_zeros()
            self._t_projector = time.perf_counter() - t_start
            return jnp.asarray(idx), q, a

        def solve(self, u0, u_tilde=None, options=None, *, warm_up=True, u_prev=None):
            """``Problem.solve`` with fewer host reads per Newton iteration (iteration 176): the slope, the feasible
            step and the first trial energy come back in one read, and ||g|| is not read before the active set."""
            if not DEVICE_WS or self.contact is None:
                return super().solve(u0, u_tilde, options if options is not None else newton.NewtonOptions(),
                                     warm_up=warm_up, u_prev=u_prev)
            options = options if options is not None else newton.NewtonOptions()
            u0 = jnp.asarray(u0, dtype=jnp.float64)
            u_tilde = jnp.zeros_like(u0) if u_tilde is None else jnp.asarray(u_tilde, dtype=jnp.float64)
            u_prev = u0 if u_prev is None else jnp.asarray(u_prev, dtype=jnp.float64)
            if warm_up:
                c, dinv = self._hessian_data(u0, u_prev)
                g = self._gradient(u0, u_tilde, u_prev)
                self.pcg(c, dinv, -g, 0.5, options.cg_max)[0].block_until_ready()
                self._energy(u0, u_tilde, u_prev).block_until_ready()
                self.max_step(u0, g).block_until_ready()
            start = time.perf_counter()
            u = u0
            g = self._gradient(u, u_tilde, u_prev)
            g0, e = (float(x) for x in jax.device_get(self._norm_energy(g, u, u_tilde, u_prev)))
            g0 = max(g0, self.weight_norm)
            pairs, normals, residual, near, near_normals = self._active_set(u, g)
            ratio = residual / g0 if g0 > 0 else 0.0
            n_newton = cg_total = truncations = 0
            converged = ratio <= options.tol
            stalled = False
            best, since_best = ratio, 0
            lowest = ratio
            robust = False  # newton.ROBUST switch (iteration 180), as in Problem.solve
            trace = bool(os.environ.get("DIFF_VBD_IMPLICIT_TRACE"))
            while not converged and n_newton < options.max_newton:
                t_iter = time.perf_counter()
                c, dinv = self._hessian_data(u, u_prev)
                rtol = min(options.forcing_max, ratio ** newton.FORCING_POW)
                exclude = self._exclude_none
                direction = self._direction_dual if robust else self._direction
                d, k, held = direction(c, dinv, g, rtol, options.cg_max, pairs, normals, near, near_normals)
                if len(held):
                    ex = np.zeros(self._exclude_none.shape, bool)
                    ex[held[:, 0], held[:, 1]] = True
                    exclude = jnp.asarray(ex)
                slope, step, e_trial = (float(x) for x in jax.device_get(
                    self._post_direction(u, d, g, exclude, u_tilde, u_prev)))
                if slope >= 0.0 and not robust:  # targets made it non-descent: fall back to truncation
                    d, k2, held = self._direction(c, dinv, g, rtol, options.cg_max, pairs, normals, near, near_normals,
                                                  targets=False)
                    k = int(k) + int(k2)
                    exclude = self._exclude_none
                    if len(held):
                        ex = np.zeros(self._exclude_none.shape, bool)
                        ex[held[:, 0], held[:, 1]] = True
                        exclude = jnp.asarray(ex)
                    slope, step, e_trial = (float(x) for x in jax.device_get(
                        self._post_direction(u, d, g, exclude, u_tilde, u_prev)))
                cg_total += int(k)
                t_dir = time.perf_counter()
                truncations += int(step < 1.0)
                if os.environ.get("DIFF_VBD_IMPLICIT_TRACE_BLOCK") and step < 1.0 and hasattr(self, "_gaps_all"):
                    # research diagnostic (iteration 185): which samples limit the feasible step
                    sep = self.contact.separation
                    ga, na = np.asarray(self._gaps_all), np.asarray(self._normals_all)
                    ds = np.asarray(contact_lib.sample_values(self._kdev, d * self.free))
                    appr = -np.einsum("si,sci->sc", ds, na)
                    room = np.maximum(ga - sep, 0.0)
                    alpha = np.where(appr > 0, room / np.where(appr > 0, appr, 1.0), np.inf)
                    hm = np.zeros(ga.shape, bool)
                    if len(held):
                        hm[held[:, 0], held[:, 1]] = True
                    pm = np.zeros(ga.shape, bool)
                    pp = np.asarray(pairs).reshape(-1, 2)
                    if len(pp):
                        pm[pp[:, 0], pp[:, 1]] = True
                    alpha_f = np.where(hm, np.inf, alpha)
                    amin = float(alpha_f.min())
                    s0, c0 = np.unravel_index(int(np.argmin(alpha_f)), ga.shape)
                    blk = alpha_f <= 2.0 * amin
                    print(f"    block amin {amin:.3e} gap-sep {ga[s0, c0] - sep:.3e} approach {appr[s0, c0]:.3e} "
                          f"active {bool(pm[s0, c0])} near {bool(ga[s0, c0] < 2 * sep)} n_within2 {int(blk.sum())} "
                          f"of_them_active {int((blk & pm).sum())} near {int((blk & (ga < 2 * sep)).sum())} "
                          f"gap_med {float(np.median(ga[blk]) - sep):.3e} held_alpha_min {float(alpha[hm].min()) if hm.any() else np.inf:.3e}",
                          file=sys.stderr, flush=True)
                g_trial = None
                for i in range(options.max_backtracks):
                    trial = u + step * d
                    if i > 0:
                        e_trial = float(self._energy(trial, u_tilde, u_prev))
                    if e_trial <= e + options.armijo * step * slope:
                        break
                    if abs(e_trial - e) <= options.rounding * max(abs(e), 1.0):
                        g_trial = self._gradient(trial, u_tilde, u_prev)
                        if float(jnp.linalg.norm(g_trial)) < float(jnp.linalg.norm(g)):
                            break
                        g_trial = None
                    step *= 0.5
                u, e = trial, e_trial
                g = self._gradient(u, u_tilde, u_prev) if g_trial is None else g_trial
                active_set = self._active_set_robust if robust else self._active_set
                pairs, normals, residual, near, near_normals = active_set(u, g)
                ratio = residual / g0
                if trace:
                    print(f"  it {n_newton} ratio {ratio:.2e} step {step:.2e} slope {slope:.3e} e {e:.6e} held "
                          f"{len(held)} cg {int(k)} active {len(pairs)} near {len(near)} dir {t_dir - t_iter:.2f}s "
                          f"rest {time.perf_counter() - t_dir:.2f}s", file=sys.stderr, flush=True)
                n_newton += 1
                converged = ratio <= options.tol
                if ratio < 0.5 * best:
                    best, since_best = ratio, 0
                else:
                    since_best += 1
                lowest = min(lowest, ratio)
                if not converged and lowest <= options.stall_ratio and since_best >= options.stall_passes:
                    converged = stalled = True
                if (newton.ROBUST and not robust and not converged and since_best >= newton.ROBUST_AFTER
                        and ratio > options.stall_ratio and abs(slope) < newton.ROBUST_SLOPE * max(abs(e), 1.0)):
                    robust = True
                    best, since_best = ratio, 0
                    if trace:
                        print(f"  switching to the degenerate-safe direction at it {n_newton} (ratio {ratio:.2e})",
                              file=sys.stderr, flush=True)
            u.block_until_ready()
            seconds = time.perf_counter() - start
            return newton.SolveReport(np.asarray(u), bool(converged), n_newton, cg_total, ratio, e, float(self.elastic(u)),
                                      seconds, truncations, stalled, len(pairs))

        def _direction(self, c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals, targets=True):
            if not DEVICE_WS or not hasattr(self, "_gaps_dev"):
                return super()._direction(c, dinv, g, rtol, cg_max, pairs, normals, near, near_normals, targets)
            # Problem._direction's rounds with each round one device call and one host read (iteration 174).
            sep = self.contact.separation
            gaps_all, normals_all = self._gaps_all, self._normals_all
            ncol = gaps_all.shape[1]
            add_max = int(min(gaps_all.size, ADD_MAX))
            seen = set()
            pairs = pairs.reshape(-1, 2)
            normals = normals.reshape(-1, 3)
            rhs = np.zeros(len(pairs))
            cg, rounds = 0, 0
            trace = os.environ.get("DIFF_VBD_IMPLICIT_TRACE")
            released, bounced = set(), set()  # RELEASE == "noreturn": a point released and re-added stays held
            def ws_round(pairs, normals, rhs):
                touched, t_pad, _, _, rows, vals = self._device_a(pairs, normals, True)
                m = len(pairs)
                m_pad = max(8, 1 << (m - 1).bit_length())
                rows_l = np.full((m_pad, 24), t_pad, np.float64)
                rows_l[:m] = np.where(vals != 0.0, np.searchsorted(touched, rows), t_pad)
                vals_p = np.zeros((m_pad, 24)); vals_p[:m] = vals
                rhs_p = np.zeros(m_pad); rhs_p[:m] = rhs
                pair_p = np.zeros(m_pad); pair_p[:m] = pairs[:, 0] * ncol + pairs[:, 1]
                idx_p = np.zeros(t_pad); idx_p[:len(touched)] = touched
                parts = [rows_l.ravel(), vals_p.ravel(), rhs_p, pair_p, idx_p, [len(touched), m]]
                host_eig = t_pad <= HOST_EIG_MAX
                if host_eig:
                    weight = (np.arange(m_pad) < m).astype(np.float64)
                    v, winv, rank, _ = _host_factors(rows_l.astype(np.int64), vals_p, weight, t_pad)
                    parts += [v.ravel(), winv, [rank]]
                packed = np.concatenate(parts)
                t_prep = time.perf_counter()
                d, out = self._ws_round(c, dinv, g, jnp.asarray(packed), self._gaps_dev, self._normals_dev,
                                        m_pad, t_pad, int(cg_max), add_max, jnp.float64(rtol), bool(targets),
                                        host_eig)
                out = np.asarray(out)
                return d, out, int(out[0]), touched, rows, vals, t_prep, time.perf_counter()

            while True:
                seen.add(frozenset(map(tuple, pairs.tolist())))
                t_round = time.perf_counter()
                if not len(pairs):
                    d, k = self.pcg(c, dinv, -g, rtol, cg_max)
                    cg += int(k)
                    rounds += 1
                    ds = np.asarray(contact_lib.sample_values(self._kdev, d * self.free))
                    after = gaps_all + np.einsum("si,sci->sc", ds, normals_all)
                    cand = np.argwhere((after < sep) & (targets | (gaps_all < newton.NEAR_MULT * sep)))
                    if len(cand):
                        gc = gaps_all[cand[:, 0], cand[:, 1]]
                        far = gc >= newton.NEAR_MULT * sep
                        if far.any():
                            tt = (gc - sep) / np.maximum(gc - after[cand[:, 0], cand[:, 1]], 1e-300)
                            cand = cand[~far | (tt <= newton.ADD_BAND * tt[far].min())]
                    add, keep = cand, np.ones(0, bool)
                else:
                    d, out, k, touched, rows, vals, t_prep, t_call = ws_round(pairs, normals, rhs)
                    m = len(pairs)
                    cg += k
                    rounds += 1
                    n_add = int(out[1])
                    if n_add > add_max:  # overflow: recompute the full list on the host from d
                        raise RuntimeError(f"working-set add list overflow ({n_add} > {add_max})")
                    flat = out[3:3 + n_add].astype(np.int64)
                    add = np.stack([flat // ncol, flat % ncol], axis=1)
                    keep = out[3 + add_max:3 + add_max + m].astype(bool)
                if trace:
                    print(f"    round {rounds} set {len(pairs)} targets {int(np.count_nonzero(rhs))} add {len(add)} cg {k} "
                          f"solve {time.perf_counter() - t_round:.3f}s (device round)"
                          + (f" prep {t_prep - t_round:.4f} call {t_call - t_prep:.4f}" if len(pairs) else ""),
                          file=sys.stderr, flush=True)
                if len(add) and rounds < newton.ADD_ROUNDS:
                    gap_add = gaps_all[add[:, 0], add[:, 1]]
                    if RELEASE == "noreturn":
                        bounced |= released & set(map(tuple, add.tolist()))
                    pairs = np.concatenate([pairs, add])
                    normals = np.concatenate([normals, normals_all[add[:, 0], add[:, 1]]])
                    rhs = np.concatenate([rhs, np.where(gap_add < newton.NEAR_MULT * sep, 0.0, newton.TARGET_FRAC * (sep - gap_add))])
                    continue
                if rounds >= newton.ACTIVE_ROUNDS or not len(pairs):
                    break
                if RELEASE == "nnls":
                    keep = self._nnls_keep(c, d, g, touched, rows, vals)
                elif RELEASE == "noreturn" and bounced:
                    keep = keep | np.array([tuple(p) in bounced for p in pairs.tolist()], bool)
                if RELEASE == "noreturn":
                    released |= set(map(tuple, pairs[~keep].tolist()))
                if keep.all() or frozenset(map(tuple, pairs[keep].tolist())) in seen:
                    break
                pairs, normals, rhs = pairs[keep], normals[keep], rhs[keep]
            if BLEND and targets and len(pairs) and np.any(rhs != 0.0):
                # iteration 185: equality targets can make the direction non-descent; blend with the same set's
                # homogeneous solution d0 (a projected Newton direction) so the slope stays <= theta * g.d0
                d0, _, k0, *_ = ws_round(pairs, normals, np.zeros(len(rhs)))
                cg += k0
                s0, s1 = float(jnp.vdot(g, d0)), float(jnp.vdot(g, d))
                t = 1.0
                if s0 < 0.0 and s1 > BLEND_THETA * s0:
                    t = (1.0 - BLEND_THETA) * s0 / (s0 - s1)
                elif s0 >= 0.0:
                    t = 0.0
                d = d0 + t * (d - d0)
                if trace:
                    print(f"    blend g.d0 {s0:.3e} g.d1 {s1:.3e} t {t:.3e} targets {int(np.count_nonzero(rhs))}",
                          file=sys.stderr, flush=True)
            return d, cg, pairs[rhs == 0.0]

        def _nnls_keep(self, c, d, g, touched, rows, vals):
            """Support of lam >= 0 minimising |A lam - (H d + g)| on the touched dofs (Lawson-Hanson)."""
            import scipy.optimize
            r = np.asarray(jax.device_get((self.hvp(c, d) * self.free + g))).reshape(-1)
            m = len(rows)
            a = np.zeros((len(touched), m))
            loc = np.searchsorted(touched, rows)
            for j in range(m):
                nz = vals[j] != 0.0  # padded entries carry no row
                np.add.at(a[:, j], loc[j][nz], vals[j][nz])
            column = np.sqrt((a ** 2).sum(axis=0))
            scale = np.where(column > 0.0, column, 1.0)
            lam, _ = scipy.optimize.nnls(a / scale, r[touched], maxiter=50 * max(m, 1))
            gnorm = max(float(np.linalg.norm(np.asarray(jax.device_get(g)))), 1e-300)
            return lam > 1e-8 * gnorm

        def _active_set(self, u, g):
            if not DEVICE_WS:
                return super()._active_set(u, g)
            self._gaps_dev, self._normals_dev = self._constraints(u)
            gaps, normals, g_flat = jax.device_get((self._gaps_dev, self._normals_dev, g))
            g_flat = g_flat.reshape(-1)
            self._gaps_all, self._normals_all = gaps, normals
            near = np.argwhere(gaps < newton.NEAR_MULT * self.contact.separation)
            if len(near) == 0:
                return near, np.zeros((0, 3)), float(np.linalg.norm(g_flat)), near, np.zeros((0, 3))
            n = normals[near[:, 0], near[:, 1]]
            m = len(near)
            touched, t_pad, rows_l, vals_p, rows, vals = self._device_a(near, n, False)
            nt = len(touched)
            m_pad = vals_p.shape[0]
            column = np.sqrt((vals ** 2).sum(axis=1))
            gscale = max(float(np.linalg.norm(g_flat)), 1e-300)
            g_t = np.zeros(t_pad); g_t[:nt] = g_flat[touched]
            col_p = np.zeros(m_pad); col_p[:m] = column
            valid = np.arange(m_pad) < m
            mask_rest = np.ones(g_flat.size, bool); mask_rest[touched] = False
            rest = float(np.sum(g_flat[mask_rest] ** 2))
            host = t_pad <= HOST_EIG_MAX
            t0 = time.perf_counter()
            if host:
                alive = valid.copy()
                lam_p = np.zeros(m_pad)
                settled, rounds = False, 0
                for rounds in range(1, newton.PRUNE_ROUNDS + 1):
                    v, winv, _, a_d = _host_factors(rows_l, vals_p, alive.astype(np.float64), t_pad)
                    lam_p = (a_d.T @ (v @ (winv * (v.T @ g_t)))) * alive
                    neg = (lam_p * col_p < -1e-8 * gscale) & alive
                    alive &= ~neg
                    if not neg.any() or not alive.any():
                        settled = True
                        break
                lam = lam_p[:m]
            else:
                lam, rounds, settled = jax.device_get(_prune(jnp.asarray(rows_l), jnp.asarray(vals_p), jnp.asarray(g_t),
                                                             jnp.asarray(col_p), jnp.asarray(valid), gscale, t_pad,
                                                             newton.PRUNE_ROUNDS))
                lam = lam[:m]
                settled = bool(settled)
            t1 = time.perf_counter()
            fallback = "none" if settled else ("bounded" if m <= newton.BOUNDED_MAX else "clipped")
            a = None
            if fallback != "none":
                cols = np.repeat(np.arange(m), 24)
                a = scipy.sparse.csc_matrix((vals.ravel(), (rows.ravel(), cols)), shape=(g_flat.size, m))
            if fallback == "bounded":
                lam = newton.lsq_linear(a, g_flat, bounds=(0.0, np.inf), lsmr_tol="auto").x
            elif fallback == "clipped":
                lam = np.maximum(lam, 0.0)
            keep = lam * column > 1e-8 * gscale
            trace = os.environ.get("DIFF_VBD_IMPLICIT_TRACE")
            if not keep.any():
                return near[keep], n[keep], float(np.linalg.norm(g_flat)), near, n
            if fallback == "clipped":
                return near[keep], n[keep], float(np.linalg.norm(g_flat - a @ lam)), near, n
            # KKT residual: g minus its projection onto range(A_keep) (the eigenvectors of A diag(keep) A^T)
            keep_p = np.zeros(m_pad); keep_p[:m] = keep
            if host:
                v, winv, _, _ = _host_factors(rows_l, vals_p, keep_p, t_pad)
                q = v[:, winv > 0.0]
                r_t = g_t - q @ (q.T @ g_t)
                resid = float(np.sqrt(np.sum(r_t ** 2) + rest))
            else:
                resid = float(_keep_resid(jnp.asarray(rows_l), jnp.asarray(vals_p), jnp.asarray(keep_p),
                                          jnp.asarray(g_t), rest, t_pad))
            if trace:
                print(f"    active set ({'host' if host else 'device'} eig): near {m} kept {int(keep.sum())} prune "
                      f"{t1 - t0:.3f}s ({int(rounds)} rounds) fallback {fallback} total {time.perf_counter() - t0:.3f}s "
                      f"t {nt}", file=sys.stderr, flush=True)
            return near[keep], n[keep], resid, near, n

        def _pcg_projected(self, c, dinv, b, rtol, maxiter, idx, q):
            return self._pcgp(c, dinv, b, jnp.asarray(rtol, jnp.float64), idx, q, self._counts, maxiter)

    return GpuProblem


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the implicit (trilinear) CUDA kernels.")
    parser.add_argument("--nvcc", required=True)
    parser.add_argument("--out")
    parser.add_argument("--arch", default="sm_89")
    a = parser.parse_args(argv)
    print(build(a.nvcc, a.out, a.arch))
    return 0


if __name__ == "__main__":
    sys.exit(main())
