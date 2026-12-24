"""Named settings of the experimental megakernel Newton-Krylov solver (``solver.type: newton_mk``).

Pure Python: importing this module imports neither JAX nor the CUDA libraries, so a config can be
parsed and validated anywhere.

The defaults are the settings the solver's speed table was measured at (``benchmarks/newton_mk``).
Three of them were chosen per scene there:

- ``coarse_cells``: 1 on the contact scenes (stacks, pile, bowl), 4 on the drops, 16 on the bars.
  The default, 0, picks a count per body from its vertex count and shape (``coarse.auto_cells``).
- ``coarse_rebuild_interval``: 4 on seven of ten scenes; the stack of ten needed 1, the pile 2.
- ``initial_guess``: ``"previous"`` on contact scenes and drops, ``"adaptive"`` on the bars.
"""

from dataclasses import dataclass, fields

INITIAL_GUESSES = ("previous", "adaptive")
CAP_MODES = ("vertex", "uniform")
RADIUS_SCOPES = ("step", "vertex")
ON_NOT_CONVERGED = ("raise", "accept")

#: Free-residual ratio below which the implicit step gradient is trusted.
GRADIENT_TRUST_STOP_RATIO = 1.0e-6


@dataclass(frozen=True)
class NewtonMkOptions:
    #: Contact query radius in units of ``contact.d_hat``. Sets the candidate pair set and DAT's
    #: per-detection travel bound; it does not enter the energy.
    query_radius_factor: float = 1.5
    #: Displacement-aware query radius (experimental; 0 turns it off and every step uses
    #: ``query_radius_factor``). One update moves no vertex further than ``gap_fraction / 2`` of the
    #: query radius while mesh pairs are tracked, so a step whose vertices travel far needs at least
    #: travel / (that bound) Newton passes. With a value N > 0 the radius of each step is the one at
    #: which the largest predicted displacement of the step (inertial target minus position; the
    #: prescribed displacement on held components) fits into N updates, kept between
    #: ``query_radius_factor`` and ``query_radius_max_factor``.
    adaptive_radius_passes: float = 0.0
    #: Upper bound of the displacement-aware radius, in units of ``contact.d_hat``.
    query_radius_max_factor: float = 6.0
    #: What the displacement-aware radius is chosen for. ``"step"``: one radius for the whole scene
    #: and step, from the largest predicted displacement. ``"vertex"``: a radius per vertex at every
    #: detection inside the kernel, from that vertex's own expected move (on a step's first detection
    #: the way to its inertial target, later the displacement its previous update intended). A pair
    #: is then detected within half the sum of its two primitives' radii and each vertex travels at
    #: most ``gap_fraction / 2`` of its own radius, so slow or thin parts keep a small radius while
    #: fast ones get a large one.
    adaptive_radius_scope: str = "step"
    #: Margin of the travel cap, in units of ``contact.d_hat`` (experimental). One update moves no
    #: vertex further than ``gap_fraction / 2`` of (query radius - margin). With 0 a pair that no
    #: detection saw cannot touch, but it can come within ``d_hat``, where the contact energy acts,
    #: during an update whose line search did not hold its term. With 1 such a pair also stays outside
    #: ``d_hat``, so the energy of every accepted update is complete, at the price of a shorter cap.
    cap_margin_factor: float = 0.0
    #: How the travel cap shortens an update (experimental). ``"vertex"``: every vertex that would
    #: travel further than the cap is clipped by itself, so vertices of one body can be shortened by
    #: different factors. ``"uniform"``: the whole update is shortened by the factor its furthest
    #: vertex needs, which stays on the line the line search tested.
    cap_mode: str = "vertex"
    #: Advancing (experimental; 0 turns it off). When the travel cap alone, and no contact, stopped
    #: vertices short of where an update meant to take them, the kernel detects again where they are
    #: and moves on along the rest of the same update, with DAT and the cap applied against the new
    #: pair set and without another Newton solve, up to this many times per pass. A vertex whose
    #: move DAT decided at a collider or a pair stops for the pass. The energy is evaluated after
    #: every such move with the pair set just detected, and a move that raises it is undone and ends
    #: the pass: the update has then run into contacts its line search did not hold, and the next
    #: Newton pass takes over. Free travel then costs detections and energy evaluations, not Newton
    #: passes.
    advance_moves: int = 0
    #: Room, in separations, within which a vertex counts as resting on an analytic collider
    #: (the "tight" contact frame of the table).
    near_separations: float = 0.1
    #: Length, in separations, of the probe that decides whether a vertex is blocked.
    probe_separations: float = 0.1
    #: DAT's share of a gap that one update may close.
    gap_fraction: float = 0.99
    #: First iterate of a step: the previous position, or the adaptive extrapolation.
    initial_guess: str = "previous"
    #: Cells along each body's longest side in the coarse grid behind the two-level preconditioner
    #: (cubic cells, at least one per axis). 0: chosen per body from its vertex count and shape.
    coarse_cells: int = 0
    #: The coarse inverse is rebuilt on every Nth step and reused in between.
    coarse_rebuild_interval: int = 4
    #: Single-precision PCG inside the kernel ;  the Newton loop stays in double.
    single_precision_pcg: bool = True
    #: A step stops when the free residual has fallen to this fraction of its starting value.
    stop_ratio: float = 1.0e-6
    #: Round-off floor of the stop test, as a fraction of the gradient RMS at the step's start. The
    #: threshold is ``stop_ratio`` times the smaller of the start residual and the residual at the
    #: adaptive guess; in free fall the guess is exact, that residual is round-off, and the ratio
    #: cannot be met (measured: the solve stalls at 1e-9 to 1e-12 of the start residual). The floor
    #: binds only when the guess residual is below ``round_off_ratio / stop_ratio`` (1%) of the start
    #: residual, which none of the speed table's scored steps is. Zero disables it.
    round_off_ratio: float = 1.0e-8
    #: Stall exit: a step leaves the Newton loop after this many passes in a row that fail to improve
    #: the best residual by a tenth and whose accepted step changed the energy by no more than its
    #: rounding (``kernel.STALL_RESOLUTION_ULP``; passes whose update DAT cut do not count). The line
    #: search works on energy values; a solve sitting on their rounding floor would otherwise spend the
    #: whole pass budget there. A pass that lowers the energy measurably is ordinary slow progress and
    #: resets the count. A stalled step counts as converged when its residual is within ``stop_ratio`` of the
    #: step's *start* residual, or when every one of those passes had a sound Newton direction; it is
    #: reported with ``stalled=True`` and its residual. Any other stall is not converged. Zero
    #: disables the exit.
    stall_passes: int = 6
    #: Absolute floor of the stop test: a step also stops once the free residual is below this.
    #: Zero disables it. A step that starts at round-off has a threshold it cannot reach without one.
    stop_absolute: float = 0.0
    #: Newton passes allowed per step.
    max_newton_passes: int = 100
    #: PCG iterations allowed per Newton pass, and the relative residual at which PCG stops.
    max_cg: int = 300
    forcing: float = 1.0e-3
    #: Backtracking steps allowed in the line search.
    max_backtracks: int = 60
    #: Slots of the mesh-pair buffer at the start. A step that finds more pairs is run again with a
    #: buffer of twice the count found (rounded up to a power of two; the kernel binding is compiled
    #: again for the new size), up to ``pair_capacity_max``; beyond that the step raises.
    pair_capacity: int = 16384
    pair_capacity_max: int = 1048576
    #: ``"raise"`` when a step ends above ``stop_ratio``, or ``"accept"`` the step and report the
    #: residual (``NewtonMkSolver.last_report``).
    on_not_converged: str = "raise"

    def __post_init__(self):
        def positive(name):
            if not getattr(self, name) > 0:
                raise ValueError(f"solver.newton_mk.{name} must be positive, got {getattr(self, name)!r}")

        for name in ("query_radius_factor", "query_radius_max_factor", "near_separations", "probe_separations",
                     "coarse_rebuild_interval", "stop_ratio", "max_newton_passes", "max_cg", "forcing",
                     "max_backtracks", "pair_capacity", "pair_capacity_max"):
            positive(name)
        for name in ("stop_absolute", "round_off_ratio", "stall_passes", "coarse_cells", "adaptive_radius_passes",
                     "advance_moves"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"solver.newton_mk.{name} must not be negative")
        if self.pair_capacity > self.pair_capacity_max:
            raise ValueError(
                f"solver.newton_mk.pair_capacity ({self.pair_capacity}) must not exceed pair_capacity_max "
                f"({self.pair_capacity_max})")
        if not 0.0 <= self.cap_margin_factor < self.query_radius_factor:
            raise ValueError("solver.newton_mk.cap_margin_factor must satisfy 0 <= cap_margin_factor < query_radius_factor")
        if self.adaptive_radius_passes > 0.0 and self.query_radius_max_factor < self.query_radius_factor:
            raise ValueError(
                f"solver.newton_mk.query_radius_max_factor ({self.query_radius_max_factor}) must not be below "
                f"query_radius_factor ({self.query_radius_factor})")
        if not 0.0 < self.gap_fraction < 1.0:
            raise ValueError("solver.newton_mk.gap_fraction must satisfy 0 < gap_fraction < 1")
        if self.adaptive_radius_scope not in RADIUS_SCOPES:
            raise ValueError(
                f"solver.newton_mk.adaptive_radius_scope must be one of {RADIUS_SCOPES}, got {self.adaptive_radius_scope!r}")
        if self.adaptive_radius_scope == "vertex" and self.cap_mode == "uniform":
            raise ValueError("solver.newton_mk: adaptive_radius_scope 'vertex' cannot be combined with cap_mode 'uniform'")
        if self.advance_moves > 0 and (self.cap_mode == "uniform" or self.adaptive_radius_scope == "vertex"):
            raise ValueError("solver.newton_mk.advance_moves cannot be combined with cap_mode 'uniform' or "
                             "adaptive_radius_scope 'vertex'")
        if self.cap_mode not in CAP_MODES:
            raise ValueError(f"solver.newton_mk.cap_mode must be one of {CAP_MODES}, got {self.cap_mode!r}")
        if self.initial_guess not in INITIAL_GUESSES:
            raise ValueError(f"solver.newton_mk.initial_guess must be one of {INITIAL_GUESSES}, got {self.initial_guess!r}")
        if self.on_not_converged not in ON_NOT_CONVERGED:
            raise ValueError(
                f"solver.newton_mk.on_not_converged must be one of {ON_NOT_CONVERGED}, got {self.on_not_converged!r}")

    @classmethod
    def from_mapping(cls, data):
        """Options from a config mapping; unknown keys and wrong types are errors."""
        data = dict(data or {})
        known = {field.name: field for field in fields(cls)}
        unknown = sorted(set(data) - set(known))
        if unknown:
            raise ValueError(f"solver.newton_mk has unknown keys {unknown}; known: {sorted(known)}")
        values = {}
        for name, value in data.items():
            kind = known[name].type
            if kind is bool or kind == "bool":
                if not isinstance(value, bool):
                    raise ValueError(f"solver.newton_mk.{name} must be true or false, got {value!r}")
            elif kind is int or kind == "int":
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"solver.newton_mk.{name} must be an integer, got {value!r}")
            elif kind is float or kind == "float":
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"solver.newton_mk.{name} must be a number, got {value!r}")
                value = float(value)
            elif not isinstance(value, str):
                raise ValueError(f"solver.newton_mk.{name} must be a string, got {value!r}")
            values[name] = value
        return cls(**values)
