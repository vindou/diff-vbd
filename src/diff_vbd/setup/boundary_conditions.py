"""Boundary-condition assembly and evaluation helpers."""

from __future__ import annotations

import ast
import functools
from dataclasses import dataclass
from typing import Iterable, Mapping

import jax.numpy as jnp
import numpy as np

from diff_vbd.model import BoundaryConditions, DirichletSpec, RigidRegionSpec
from diff_vbd.setup.selector_io import SelectorVertexMembership

# Every entry must be a numpy *ufunc* (or ufunc-like), never a ``math``-module scalar
# function: expressions are evaluated with the group's reference coordinates bound to
# whole arrays, so one expression yields the displacement for every vertex in the group
# at once. A ``math.sin`` here would raise on the first spatially varying expression --
# or worse, silently truncate an array to a scalar on a single-vertex group.
_ALLOWED_FUNCTIONS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "log": np.log,
    "abs": np.abs,
    "hypot": np.hypot,
    "atan2": np.arctan2,
}
# ``x``/``y``/``z`` are the REFERENCE coordinates of each constrained vertex, and ``r``
# is the cylindrical radius hypot(x, y) about the z axis -- reference, not current,
# because a Dirichlet target must be a known function of time, never of the unknown the
# solver is computing. Spatial dependence is what lets a single expression prescribe a
# direction field (a bore driven along delta * r_hat needs a per-vertex direction no
# single group vector can express) or a manufactured solution u(x).
_ALLOWED_NAMES = frozenset({"t", "x", "y", "z", "r", "pi", "e", *tuple(_ALLOWED_FUNCTIONS)})
_ALLOWED_NODE_TYPES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Name,
    ast.Load,
    ast.Call,
    ast.Constant,
)


@dataclass(frozen=True)
class CompiledComponentExpression:
    source: str
    code: object


@dataclass(frozen=True)
class CompiledDirichletSpec:
    selector_name: str
    mode: str
    components: tuple[CompiledComponentExpression, ...]
    constrained_axes: tuple[bool, bool, bool] = (True, True, True)


def build_free_mask_from_aabb(
    positions: jnp.ndarray, selector_min: jnp.ndarray, selector_max: jnp.ndarray
) -> jnp.ndarray:
    """Return a free/fixed mask using selector AABB inclusion."""
    inside = jnp.all((positions >= selector_min) & (positions <= selector_max), axis=1)
    return jnp.where(inside, 0.0, 1.0).astype(positions.dtype)


def build_fixed_boundary_conditions(
    rest_positions: jnp.ndarray, constrained_mask: jnp.ndarray
) -> BoundaryConditions:
    """Build fixed Dirichlet constraints from a dense constrained-vertex mask."""
    rest_positions = jnp.asarray(rest_positions)
    constrained_mask = jnp.asarray(constrained_mask).astype(bool)
    dirichlet_group_indices = jnp.where(
        constrained_mask,
        jnp.zeros((rest_positions.shape[0],), dtype=jnp.int32),
        -jnp.ones((rest_positions.shape[0],), dtype=jnp.int32),
    )
    return BoundaryConditions(
        dirichlet_mask=constrained_mask,
        dirichlet_group_indices=dirichlet_group_indices,
        reference_positions=rest_positions,
        dirichlet_specs=(
            DirichletSpec(
                selector_name="fixed",
                mode="position",
                components=("0.0", "0.0", "0.0"),
            ),
        )
        if bool(jnp.any(constrained_mask))
        else (),
    )


@functools.lru_cache(maxsize=None)
def _compile_expression(source: str) -> CompiledComponentExpression:
    # Cached because evaluation now recompiles per step (and velocity mode per *sample*):
    # compilation is pure in the source string, so the cache is just saving reparses.
    try:
        parsed = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid Dirichlet expression {source!r}: {exc}") from exc

    for node in ast.walk(parsed):
        if not isinstance(node, _ALLOWED_NODE_TYPES):
            raise ValueError(
                f"Unsupported syntax in Dirichlet expression {source!r}: {type(node).__name__}"
            )
        if isinstance(node, ast.Name) and node.id not in _ALLOWED_NAMES:
            raise ValueError(
                f"Unsupported symbol {node.id!r} in Dirichlet expression {source!r}"
            )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
                raise ValueError(
                    f"Unsupported function call in Dirichlet expression {source!r}"
                )
    return CompiledComponentExpression(source=source, code=compile(parsed, "<dirichlet>", "eval"))


def _compile_dirichlet_spec(spec: DirichletSpec) -> CompiledDirichletSpec:
    if spec.mode not in {"position", "velocity", "array"}:
        raise ValueError(f"Unsupported Dirichlet mode {spec.mode!r}")
    axes = tuple(bool(axis) for axis in spec.constrained_axes)
    if len(axes) != 3:
        raise ValueError(
            f"Dirichlet spec for selector {spec.selector_name!r} must give 3 "
            f"constrained_axes, got {len(axes)}"
        )
    if not any(axes):
        raise ValueError(
            f"Dirichlet spec for selector {spec.selector_name!r} constrains no axis at "
            f"all; drop the spec instead of disabling every component"
        )
    if spec.mode == "array":
        # The displacement is data (BoundaryConditions.dirichlet_values), so there is
        # nothing to compile -- and nothing to validate, which is the point of the mode.
        return CompiledDirichletSpec(
            selector_name=spec.selector_name,
            mode=spec.mode,
            components=(),
            constrained_axes=axes,
        )
    if len(spec.components) != 3:
        raise ValueError(
            f"Dirichlet spec for selector {spec.selector_name!r} must have 3 components"
        )
    return CompiledDirichletSpec(
        selector_name=spec.selector_name,
        mode=spec.mode,
        components=tuple(_compile_expression(component) for component in spec.components),
        constrained_axes=axes,
    )


def _build_rigid_region_spec(
    rest_positions: jnp.ndarray, membership: SelectorVertexMembership
) -> RigidRegionSpec:
    vertex_indices = np.asarray(membership.vertex_indices, dtype=np.int32)
    if vertex_indices.size < 3:
        raise ValueError(
            f"Rigid selector {membership.selector_name!r} must contain at least 3 vertices"
        )

    region_positions = np.asarray(rest_positions[vertex_indices], dtype=np.float64)
    reference_com = region_positions.mean(axis=0)
    reference_local_positions = region_positions - reference_com
    singular_values = np.linalg.svd(reference_local_positions, compute_uv=False)
    geometric_rank = int(np.sum(singular_values > 1.0e-8))
    if geometric_rank < 2:
        raise ValueError(
            f"Rigid selector {membership.selector_name!r} is degenerate; "
            "need at least 3 non-collinear vertices"
        )

    dtype = rest_positions.dtype
    return RigidRegionSpec(
        selector_name=membership.selector_name,
        vertex_indices=jnp.asarray(vertex_indices, dtype=jnp.int32),
        reference_local_positions=jnp.asarray(reference_local_positions, dtype=dtype),
        reference_com=jnp.asarray(reference_com, dtype=dtype),
    )


def assemble_boundary_conditions(
    rest_positions: jnp.ndarray,
    selector_memberships: Iterable[SelectorVertexMembership],
    dirichlet_specs: Iterable[DirichletSpec] = (),
    rigid_selector_names: Iterable[str] = (),
    dirichlet_values: Mapping[str, np.ndarray] | None = None,
) -> BoundaryConditions:
    """Bind selector memberships to mixed Dirichlet and rigid-region constraints.

    ``dirichlet_values`` supplies the explicit per-vertex displacement for every spec
    with ``mode="array"``: one ``(len(selector.vertex_indices), 3)`` array per selector
    name, rows ordered like the selector's ``vertex_indices``. The pairing is validated
    both ways -- an array-mode spec without values, or values naming a selector without
    an array-mode spec, is a typo that would otherwise surface as a silently unmoved (or
    silently ignored) boundary.
    """
    rest_positions = jnp.asarray(rest_positions)
    num_vertices = rest_positions.shape[0]
    selector_map = {membership.selector_name: membership for membership in selector_memberships}
    compiled_specs = tuple(_compile_dirichlet_spec(spec) for spec in dirichlet_specs)
    values_map = dict(dirichlet_values or {})

    dirichlet_mask = np.zeros((num_vertices,), dtype=bool)
    dirichlet_group_indices = -np.ones((num_vertices,), dtype=np.int32)
    dense_dirichlet_values = np.zeros((num_vertices, 3), dtype=np.float64)
    # Which components each vertex is actually held on. Selectors still may not overlap
    # even on disjoint axes -- a vertex belongs to one group -- so where two rollers
    # meet (the edge of two symmetry planes), author a third selector for the edge with
    # the union of the axes.
    dense_component_mask = np.zeros((num_vertices, 3), dtype=bool)
    seen_dirichlet_selectors = set()
    for group_index, spec in enumerate(compiled_specs):
        if spec.selector_name in seen_dirichlet_selectors:
            raise ValueError(f"Duplicate Dirichlet spec for selector {spec.selector_name!r}")
        seen_dirichlet_selectors.add(spec.selector_name)
        if spec.selector_name not in selector_map:
            raise ValueError(f"Missing selector membership for {spec.selector_name!r}")
        membership = selector_map[spec.selector_name]
        membership_mask = np.asarray(membership.vertex_mask, dtype=bool)
        overlap = dirichlet_mask & membership_mask
        if np.any(overlap):
            raise ValueError(
                f"Dirichlet selectors overlap on vertices for selector {spec.selector_name!r}"
            )
        dirichlet_mask |= membership_mask
        dirichlet_group_indices[membership_mask] = group_index
        dense_component_mask[membership_mask] = np.asarray(spec.constrained_axes, dtype=bool)

        if spec.mode == "array":
            if spec.selector_name not in values_map:
                raise ValueError(
                    f"Dirichlet spec for selector {spec.selector_name!r} has mode "
                    f"'array' but no entry in dirichlet_values"
                )
            vertex_indices = np.asarray(membership.vertex_indices, dtype=np.int64)
            values = np.asarray(values_map.pop(spec.selector_name), dtype=np.float64)
            if values.shape != (vertex_indices.shape[0], 3):
                raise ValueError(
                    f"dirichlet_values[{spec.selector_name!r}] must have shape "
                    f"({vertex_indices.shape[0]}, 3), got {values.shape}"
                )
            dense_dirichlet_values[vertex_indices] = values

    if values_map:
        raise ValueError(
            f"dirichlet_values given for selectors without an 'array'-mode Dirichlet "
            f"spec: {sorted(values_map)}"
        )

    rigid_region_indices = -np.ones((num_vertices,), dtype=np.int32)
    rigid_region_specs = []
    seen_rigid_selectors = set()
    for rigid_region_index, selector_name in enumerate(rigid_selector_names):
        if selector_name in seen_rigid_selectors:
            raise ValueError(f"Duplicate rigid selector {selector_name!r}")
        seen_rigid_selectors.add(selector_name)
        if selector_name not in selector_map:
            raise ValueError(f"Missing selector membership for rigid selector {selector_name!r}")
        membership = selector_map[selector_name]
        membership_mask = np.asarray(membership.vertex_mask, dtype=bool)
        if np.any(dirichlet_mask & membership_mask):
            raise ValueError(
                f"Rigid selector {selector_name!r} overlaps Dirichlet-constrained vertices"
            )
        if np.any((rigid_region_indices >= 0) & membership_mask):
            raise ValueError(
                f"Rigid selectors overlap on vertices for selector {selector_name!r}"
            )
        rigid_region_indices[membership_mask] = rigid_region_index
        rigid_region_specs.append(_build_rigid_region_spec(rest_positions, membership))

    return BoundaryConditions(
        dirichlet_mask=jnp.asarray(dirichlet_mask),
        dirichlet_group_indices=jnp.asarray(dirichlet_group_indices, dtype=jnp.int32),
        reference_positions=rest_positions,
        dirichlet_specs=tuple(
            DirichletSpec(
                spec.selector_name,
                spec.mode,
                tuple(component.source for component in spec.components),
                spec.constrained_axes,
            )
            for spec in compiled_specs
        ),
        rigid_region_indices=jnp.asarray(rigid_region_indices, dtype=jnp.int32),
        rigid_region_specs=tuple(rigid_region_specs),
        dirichlet_values=jnp.asarray(dense_dirichlet_values, dtype=rest_positions.dtype),
        dirichlet_component_mask=jnp.asarray(dense_component_mask),
    )


def assemble_dirichlet_boundary_conditions(
    rest_positions: jnp.ndarray,
    selector_memberships: Iterable[SelectorVertexMembership],
    dirichlet_specs: Iterable[DirichletSpec],
    dirichlet_values: Mapping[str, np.ndarray] | None = None,
) -> BoundaryConditions:
    """Bind selector memberships to Dirichlet motion specs."""
    return assemble_boundary_conditions(
        rest_positions,
        selector_memberships,
        dirichlet_specs=dirichlet_specs,
        rigid_selector_names=(),
        dirichlet_values=dirichlet_values,
    )


def _evaluate_components(
    components: tuple[str, str, str],
    time_value: float,
    group_positions: np.ndarray,
) -> np.ndarray:
    """Evaluate three component expressions to a per-vertex ``(N, 3)`` displacement.

    ``group_positions`` are the group's *reference* positions: their columns are bound to
    ``x``/``y``/``z`` (and ``r = hypot(x, y)``) so a spatial expression evaluates over the
    whole group in one numpy pass. A time-only or constant expression comes back as a
    scalar and is broadcast, which is what keeps the pre-existing uniform-per-group
    behaviour bit-identical.
    """
    x, y, z = group_positions[:, 0], group_positions[:, 1], group_positions[:, 2]
    env = {
        "t": time_value,
        "x": x,
        "y": y,
        "z": z,
        "r": np.hypot(x, y),
        "pi": np.pi,
        "e": np.e,
        **_ALLOWED_FUNCTIONS,
    }
    columns = []
    for component in components:
        compiled = _compile_expression(component)
        value = eval(compiled.code, {"__builtins__": {}}, env)
        columns.append(
            np.broadcast_to(np.asarray(value, dtype=np.float64), x.shape)
        )
    return np.stack(columns, axis=1)


def _evaluate_velocity_displacement(
    components: tuple[str, str, str],
    time_value: float,
    dt: float,
    group_positions: np.ndarray,
) -> np.ndarray:
    if dt <= 0.0:
        raise ValueError(f"Expected positive dt, got {dt}")
    step_count = int(round(time_value / dt))
    displacement = np.zeros((group_positions.shape[0], 3), dtype=np.float64)
    for step_index in range(step_count):
        sample_time = step_index * dt
        displacement += dt * _evaluate_components(components, sample_time, group_positions)
    return displacement


def evaluate_spatial_field(
    components: tuple[str, str, str],
    positions: np.ndarray,
    time_value: float = 0.0,
) -> np.ndarray:
    """Evaluate three sandboxed component expressions over reference positions.

    The public face of the same machinery Dirichlet specs use -- same environment
    (``t``, ``x``, ``y``, ``z``, ``r``, the ufunc whitelist), same validation, same
    broadcasting -- so a spatially varying *body force* in a config is written in
    exactly the language a spatially varying boundary condition already is, rather
    than growing a second, subtly different expression dialect.
    """
    return _evaluate_components(
        tuple(components), time_value, np.asarray(positions, dtype=np.float64)
    )


def evaluate_dirichlet_targets(
    boundary_conditions: BoundaryConditions,
    time_value: float,
    dt: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return target positions and velocities for constrained vertices."""
    reference_positions = np.asarray(boundary_conditions.reference_positions, dtype=np.float64)
    dirichlet_mask = np.asarray(boundary_conditions.dirichlet_mask, dtype=bool)
    group_indices = np.asarray(boundary_conditions.dirichlet_group_indices, dtype=np.int32)
    target_positions = np.array(reference_positions, copy=True)
    target_velocities = np.zeros_like(reference_positions)

    for group_index, spec in enumerate(boundary_conditions.dirichlet_specs):
        group_mask = group_indices == group_index
        if not np.any(group_mask):
            continue
        group_positions = reference_positions[group_mask]
        if spec.mode == "position":
            displacement_now = _evaluate_components(
                spec.components, time_value, group_positions
            )
            displacement_next = _evaluate_components(
                spec.components, time_value + dt, group_positions
            )
        elif spec.mode == "velocity":
            displacement_now = _evaluate_velocity_displacement(
                spec.components, time_value, dt, group_positions
            )
            displacement_next = _evaluate_velocity_displacement(
                spec.components, time_value + dt, dt, group_positions
            )
        elif spec.mode == "array":
            # Held for all time rather than ramped: the escape hatch is for static
            # fields (an MMS target, a fixed imprint), and any schedule a caller wants
            # can be had by re-assembling between runs -- the array is just data.
            values = np.asarray(boundary_conditions.dirichlet_values, dtype=np.float64)
            displacement_now = displacement_next = values[group_mask]
        else:
            raise ValueError(f"Unsupported Dirichlet mode {spec.mode!r}")

        # Unconstrained axes stay at the reference value with zero velocity: the rows of
        # the returned targets are only ever applied through the component mask, but a
        # value that is never read should still not be a lie.
        axes = np.asarray(spec.constrained_axes, dtype=np.float64)
        target_positions[group_mask] = group_positions + displacement_next * axes
        target_velocities[group_mask] = (displacement_next - displacement_now) * axes / dt

    target_positions[~dirichlet_mask] = reference_positions[~dirichlet_mask]
    target_velocities[~dirichlet_mask] = 0.0
    return (
        jnp.asarray(target_positions, dtype=boundary_conditions.reference_positions.dtype),
        jnp.asarray(target_velocities, dtype=boundary_conditions.reference_positions.dtype),
    )
