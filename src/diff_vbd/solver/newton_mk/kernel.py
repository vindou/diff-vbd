"""The megakernel binding: one time step's Newton loop as one persistent CUDA kernel (cuda/step.cu).

Inside the kernel, per Newton pass: mesh-pair detection, gradient, contact frame, element and pair
Hessian blocks (Gauss-Newton barrier blocks on the first pass, raw after it by default), block-Jacobi plus the
coarse correction, projected PCG (single precision with ``single``), the line search on the
DAT-realised step, truncation and the stop test. No host round trip inside a step.

Nothing inside the kernel carries a derivative: every input is cut from the tape. The step's one
derivative rule is the implicit one at the converged state (``gradient.py``).
"""

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.newton_mk import laws
from diff_vbd.solver.newton_mk.kernels import next_power_of_two
from diff_vbd.solver.newton_mk.library import register

#: Columns of the kernel's per-pass rows.
#: ``truncated_fraction`` is the share of vertices whose update was shortened; it is the sum of
#: ``contact_truncated_fraction`` (DAT at a collider or a pair decided the vertex's move) and
#: ``radius_truncated_fraction`` (the travel cap of half the detection radius decided it, whether
#: or not DAT had shortened the move before).
#: ``advances``: extra moves the pass made along the rest of its update (``advance_moves``).
ROW_WIDTH = 13
ROW_COLUMNS = ("free_rms", "grad_rms", "cg_iterations", "step_length", "line_search_evaluations", "truncated_fraction",
               "min_ratio", "blocked_fraction", "pairs", "direction_flags", "contact_truncated_fraction",
               "radius_truncated_fraction", "advances")


#: Constants of the line search and the stall exit. The kernel receives them as parameters and the
#: plain-JAX reference (``reference.py``) imports them, so the two cannot drift apart.
LINE_SEARCH_ARMIJO = 1.0e-4  #: sufficient-decrease fraction of the backtracking line search
LINE_SEARCH_ROUNDING_ULP = 64.0  #: a trial whose energy differs by at most this many ulp is accepted
STALL_IMPROVEMENT = 0.9  #: a pass makes progress when the residual falls below this share of the best so far
STALL_RESOLUTION_ULP = 1024.0  #: an accepted step that changes the energy by at most this many ulp made no measurable progress


@dataclasses.dataclass(frozen=True)
class KernelSettings:
    """What is fixed when the binding is built (everything else is a call argument)."""

    single: bool = True  #: single-precision PCG
    near_separations: float = 0.1
    probe_separations: float = 0.1
    forcing: float = 1.0e-3
    #: Pair blocks are Gauss-Newton barrier blocks on a step's first Newton pass, and after that while
    #: the residual is above this fraction of that pass's; raw blocks otherwise. The default uses
    #: them on the first pass only: over 100-step rollouts at the final settings the raw block
    #: was 3-30% faster on seven of eight contact scenes (stack20 0.70x) and level on the bowl, with
    #: 11 unconverged steps in all against 12 at the former 1e-2. 0 keeps Gauss-Newton blocks throughout.
    hybrid_fraction: float = 1.0e30
    max_cg: int = 300
    max_backtracks: int = 60
    #: Exit after this many passes in a row without a tenth's improvement of the best residual (passes
    #: that DAT cut do not count). 0: never.
    stall_passes: int = 0
    #: The stop threshold the kernel measures for itself when the call passes a ``guess``:
    #: ``max(stop_ratio * min(start RMS, residual at the guess), round_off_ratio * start RMS, stop_absolute)``.
    stop_ratio: float = 1.0e-6
    round_off_ratio: float = 0.0
    stop_absolute: float = 0.0
    #: Length, in units of ``contact.d_hat``, taken off the query radius before the travel cap is
    #: made from it (``NewtonMkOptions.cap_margin_factor``).
    cap_margin_factor: float = 0.0
    #: The travel cap shortens the whole update by one factor (``NewtonMkOptions.cap_mode: uniform``).
    cap_uniform: bool = False
    #: Vertex-local query radii (``NewtonMkOptions.adaptive_radius_scope: vertex``): the number of
    #: updates a vertex's expected move should fit into (0: one radius for all), and the largest
    #: radius in units of ``contact.d_hat``.
    local_radius_passes: float = 0.0
    local_radius_max_factor: float = 0.0
    #: The most extra moves a pass makes along the rest of an update that the travel cap alone cut
    #: short (``NewtonMkOptions.advance_moves``; 0: none).
    advance_moves: int = 0


class KernelResult(NamedTuple):
    position: jnp.ndarray  #: (V, 3)
    rows: jnp.ndarray  #: (budget, ROW_WIDTH); the first ``passes`` rows are valid
    passes: jnp.ndarray  #: Newton passes run
    found: jnp.ndarray  #: worst pair count of the step's detections (overflow check)
    min_sq: jnp.ndarray  #: smallest squared pair distance seen (intersection check)
    detections: jnp.ndarray
    converged: jnp.ndarray  #: the stop test passed
    stalled: jnp.ndarray  #: the loop left through the stall exit
    residual: jnp.ndarray  #: free residual at the latest stop test (before the last update if the budget ran out)
    scratch: jnp.ndarray  #: (32,) kernel statistics; per-phase clocks in a NEWTON_MK_PHASES build
    info: jnp.ndarray  #: (8,) raw integer outputs; ``info[7]`` is 1 when the loop left on a non-finite residual
    start_residual: jnp.ndarray = None  #: gradient RMS at the step's start (calls with a ``guess``)
    guess_residual: jnp.ndarray = None  #: free residual at the guess (calls with a ``guess``)
    threshold: jnp.ndarray = None  #: the stop threshold the loop used
    pair_vertices: jnp.ndarray = None  #: (capacity, 4) pairs of the kernel's last detection
    pair_type: jnp.ndarray = None  #: (capacity,)
    pair_count: jnp.ndarray = None  #: how many of them are valid
    #: (2, V, 3), calls with ``debug=True`` only: the last pass's line-search trial and its intended
    #: displacement from the pass's start, as the kernel left them in its work buffer. After a call
    #: that spent its whole budget of two or more passes, ``trial - displacement`` on free components
    #: is the iterate that pass started from: both ends of one accepted update from a single run.
    last_move: jnp.ndarray = None
    widest_radius: jnp.ndarray = None  #: the largest query radius any vertex had in the step
    #: Moves made: one per pass plus the advances. With ``advance_moves`` and ``debug=True``,
    #: ``last_move[0]`` is the position the last move started from.
    moves: jnp.ndarray = None


def pack_colliders(colliders):
    """``(C, 11)``: kind, normal (3), offset, center (3), radius, outside, enabled."""
    f = jnp.float64
    column = lambda v: jnp.asarray(v).astype(f).reshape(-1, 1)
    return jnp.concatenate([column(colliders.kind), jnp.asarray(colliders.normal, f).reshape(-1, 3),
                            column(colliders.offset), jnp.asarray(colliders.center, f).reshape(-1, 3),
                            column(colliders.radius), column(colliders.outside), column(colliders.enabled)], axis=1)


def make_step(detector, settings: KernelSettings):
    """The jitted step ``(problem, space, x0, target, step_start, prescribed, threshold, query_radius,
    relaxation, separation, *, budget, guess=None) -> KernelResult``.

    Two ways to call it. With ``guess`` (what the solver does): ``x0`` is the first iterate before
    truncation; the kernel pulls it back from ``step_start`` by DAT, measures the gradient RMS at
    ``step_start`` and the free residual at ``guess`` with the pair set of the step's start, and stops
    at the threshold of ``settings``; ``threshold`` is ignored. Without ``guess`` (control runs,
    pass-level tests): ``x0`` is used as it is and ``threshold`` is the stop threshold.

    ``law`` is ``laws.law_record`` of the material's constitutive law when the caller holds it (the
    solver makes it once per carry); without it the record is rebuilt inside every call. ``debug``
    (validation runs only) also returns ``last_move``; the default call is unchanged. ``move_budget``
    (validation runs only; 0: none) ends the call after that many moves.

    ``detector`` is the ``GpuDetector`` on scenes that track mesh pairs, otherwise ``None`` (the
    problem must then carry no pair buffers). ``space`` is ``coarse.coarse_space``'s dict with the
    current coarse inverse in ``C``/``E``.
    """
    register("step", "Step", "newton_mk_step")
    if detector is None:
        verts = jnp.zeros((0,), jnp.int32)
        tris, edges, capacity = jnp.zeros((0, 3), jnp.int32), jnp.zeros((0, 2), jnp.int32), 0
    else:
        verts, tris, edges, capacity = detector.verts, detector.triangles, detector.edges, int(detector.capacity)
    has_pairs = detector is not None and capacity > 0
    table = next_power_of_two(2 * max(int(tris.shape[0]), int(edges.shape[0]), 1))
    f64, i32 = jnp.float64, jnp.int32
    single = bool(settings.single)

    @functools.partial(jax.jit, static_argnames=("budget", "debug"))
    def step(problem, space, x0, target, step_start, prescribed, threshold, query_radius, relaxation, separation,
             *, budget, guess=None, law=None, debug=False, move_budget=0.0):
        n = x0.shape[0]
        own = guess is not None
        if not has_pairs and problem.contact.state.pair_vertices.shape[0] > 0:
            raise NotImplementedError("newton_mk: a fixed pair set without the GPU detector is not implemented")
        material = problem.material
        material_law = getattr(material, "law", None)
        kind, law_n0, law_n1 = laws.law_dims(material_law)
        record = laws.checked_record(material_law, law)
        tets = problem.mesh.tets.astype(i32)
        nt = tets.shape[0]
        p = problem.contact.params
        # The kernel reads these by position (step.cu, ``prm``); keep the two lists in step.
        prm = jnp.stack([jnp.asarray(v, f64) for v in (
            p.kappa, p.d_hat, p.friction_mu, p.eps_v, problem.solver.dt, p.use_barrier, p.use_cubic, p.enabled,
            query_radius, relaxation, separation, threshold, settings.forcing, settings.hybrid_fraction,
            problem.solver.eps, settings.near_separations, settings.probe_separations,
            LINE_SEARCH_ARMIJO, LINE_SEARCH_ROUNDING_ULP, STALL_IMPROVEMENT, STALL_RESOLUTION_ULP,
            settings.stop_ratio, settings.round_off_ratio, settings.stop_absolute,
            settings.cap_margin_factor * p.d_hat, 1.0 if settings.cap_uniform else 0.0,
            settings.local_radius_passes, settings.local_radius_max_factor * p.d_hat,
            float(settings.advance_moves), move_budget)])
        free = jnp.logical_not(problem.boundary_conditions.dirichlet_component_mask)
        free = jnp.broadcast_to(free if free.ndim == 2 else free[:, None], (n, 3)).astype(f64)
        m = space["C"].shape[0]
        if m == 0:
            raise NotImplementedError("newton_mk: a coarse grid is required")
        prims = int(tris.shape[0]) + int(edges.shape[0])
        nnz = space["Bc"].shape[0]
        # Work buffers. The handler lays them out with the same formulas and rejects a mismatch.
        doubles = 11 * 3 * n + 4 * n + 4 * 9 * n + laws.state_stride(material_law) * nt + 144 * capacity + 9 * nnz + 2 * max(m, 1) + 32 + 4 * prims
        ints = n + 5 * capacity + 2 * table + prims + 4
        entries, per_vertex = space["Rn"].shape[0], space["Wn"].shape[1]
        # Single precision: the float work rides at the end of the double work buffer.
        floats = 18 * n + 9 * nnz + 18 * n + 3 * n + per_vertex * n + entries + 144 * capacity + max(m, 1)
        tail = (floats + 1) // 2 if single else 0
        nodes, values = space["Wn"], space["Wv"]
        shapes = (
            jax.ShapeDtypeStruct((n, 3), f64),
            jax.ShapeDtypeStruct((budget, ROW_WIDTH), f64),
            jax.ShapeDtypeStruct((8,), i32),
            jax.ShapeDtypeStruct((8,), f64),
            jax.ShapeDtypeStruct((doubles + tail,), f64),
            jax.ShapeDtypeStruct((ints,), i32),
            jax.ShapeDtypeStruct((4 + 3 * prims,), jnp.int64),
        )
        stop = jax.lax.stop_gradient
        x, raw, info, stats, work, integers, _ = jax.ffi.ffi_call("newton_mk_step", shapes)(
            stop(x0.astype(f64)), stop((guess if own else x0).astype(f64)), stop(target.astype(f64)), stop(step_start.astype(f64)), stop(prescribed.astype(f64)),
            problem.mesh.rest_positions.astype(f64), problem.topology.mass.astype(f64), free, tets,
            jnp.broadcast_to(jnp.asarray(material.mu, f64), (nt,)), jnp.broadcast_to(jnp.asarray(material.lam, f64), (nt,)),
            stop(record.astype(f64)), pack_colliders(problem.contact.colliders), prm, verts.astype(i32), tris.astype(i32), edges.astype(i32),
            space["Br"].astype(i32), space["Bc"].astype(i32), space["Bs"].astype(i32), space["Bd"].astype(i32),
            nodes.astype(i32), values.astype(f64), space["C"].astype(f64), space["E"].astype(i32),
            space["Rn"].astype(i32), space["Rv"].astype(i32), space["Rw"].astype(f64),
            budget=np.int32(budget), max_cg=np.int32(settings.max_cg), max_bt=np.int32(settings.max_backtracks),
            capacity=np.int32(capacity), has_pairs=np.int32(1 if has_pairs else 0), table=np.int64(table),
            single=np.int32(1 if single else 0),
            stall=np.int32(settings.stall_passes), own=np.int32(1 if own else 0),
            law_kind=np.int32(kind), law_n0=np.int32(law_n0), law_n1=np.int32(law_n1),
        )
        base = doubles - 4 * prims - 32
        # The pair buffer of the last detection sits in the integer work after the vertex flags.
        pair_vertices = integers[n:n + 4 * capacity].reshape(capacity, 4)
        pair_type = integers[n + 4 * capacity:n + 5 * capacity]
        return KernelResult(x, raw, info[0], info[1], stats[0], info[2], info[3] == 1, info[3] == 2, stats[3],
                            work[base:base + 32], info, stats[4], stats[5], stats[6] if own else threshold,
                            pair_vertices, pair_type, info[6],
                            work[8 * 3 * n:10 * 3 * n].reshape(2, n, 3) if debug else None, stats[7], info[4])

    return step
