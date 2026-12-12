"""Inversion-stable hyperelastic laws beyond Neo-Hookean.

Every law here is put through one construction, the one Smith, de Goes and Kim (2018)
use for stable Neo-Hookean and extend to Arruda-Boyce and Fung in their section 5.3:

    Psi(F) = s * [f(F) - c * log((I1 + 1) / 4)] + lam' / 2 * [(J - alpha)^2 - (1 - alpha)^2]

* ``f`` is the law's own distortion energy, written in the *unnormalised* invariants of
  ``C = F^T F`` (no ``J^(-2/3)`` isochoric split), so it is finite for every ``F``.
* The volumetric term replaces every ``log J`` of the textbook form. It is the only place
  ``J`` appears, and it is what tells an element from its mirror image: ``f`` depends on
  ``C`` alone and cannot.
* ``alpha`` is solved from zero stress at rest; ``s`` and ``lam'`` are solved so the
  linearisation is Hooke's law in the physical ``material.mu`` and ``material.lam``.
* ``c * log(I1 + 1)`` is the origin term: without it an element crushed to a point is a
  *stable* equilibrium. ``c`` is the value that makes the Hessian at ``F = 0`` exactly zero;
  it is dropped when the law's own Hessian there is already non-positive.

These are therefore not the textbook laws under large volume change: shear and volume
response are coupled. They agree with the textbook forms in the incompressible limit,
which is where rubber coefficients are fitted.

The four constants are not hand-derived per law. For an isotropic ``f`` that depends on
``C`` only, the expansion about rest in a small symmetric strain ``e`` is

    f(I + e) = p tr(e) + A tr(e^2) + B tr(e)^2 + O(e^3)

and ``p``, ``A``, ``B`` and ``c`` are read off four directional derivatives of ``f`` by
forward-mode autodiff. Then, with ``p``, ``A``, ``B`` those of ``f - c log((I1 + 1) / 4)``:

    s = mu / (A + p / 2),    lam' = lam + s (p - 2 B),    alpha = 1 + s p / lam'

which reproduces the 4/3 and 5/6 remapping of ``materials.stable_neo_hookean_energy_density``.

``material.mu`` and ``material.lam`` are the small-strain Lame parameters for every law,
so a law's own coefficients matter only through their ratios.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any, Callable, Mapping, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from diff_vbd.pytree import pytree_dataclass


class Strain(NamedTuple):
    """Strain measures of one deformation gradient, each formed without cancellation.

    The solver lives near ``F = I``, where ``I1`` and ``I2`` are both close to 3. Their
    excess over 3 is built from ``2E = C - I``, which is itself built from ``F - I``, so the
    small quantities are never the difference of two large ones (see ``materials``).
    """

    i1: jnp.ndarray  # I1 - 3 = tr(C) - 3
    i2: jnp.ndarray  # I2 - 3 = (tr(C)^2 - tr(C^2)) / 2 - 3
    green2: jnp.ndarray  # 2E = C - I, symmetric


def strain_measures(f: jnp.ndarray) -> Strain:
    g = f - jnp.eye(3, dtype=f.dtype)
    green2 = g.T @ g + g + g.T
    i1 = jnp.trace(green2)
    i2 = 2.0 * i1 + 0.5 * i1 * i1 - 0.5 * jnp.sum(green2 * green2)
    return Strain(i1=i1, i2=i2, green2=green2)


# ---- symmetric functions of eigenvalues, differentiable at repeated eigenvalues ---------
#
# ``h`` below is a function ``(eigenvalue, params) -> array`` of any fixed trailing shape,
# with ``params`` a flat vector. Array-valued functions are what let the parameter
# derivative be one more function of the same kind (its Jacobian in ``params``), evaluated
# on primal values only and then contracted with the parameter tangent by a plain product.
# Handing the tangent itself to a nested custom rule does not survive reverse mode.


def _is_zero(tangent: Any) -> bool:
    return isinstance(tangent, SymbolicZero)


def _evaluate(h: Callable, values: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    return jax.vmap(lambda v: h(v, params))(values)


def _parameter_jacobian(h: Callable) -> Callable:
    return jax.jacfwd(h, argnums=1)


def _divided_differences(h: Callable, values: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    """``(h(v_i) - h(v_j)) / (v_i - v_j)``, with ``h'`` where the two eigenvalues meet."""
    evaluated = _evaluate(h, values, params)
    trailing = (1,) * (evaluated.ndim - 1)
    delta = values[:, None] - values[None, :]
    # The secant loses eps / delta digits and the midpoint slope is off by O(delta^2), so
    # the switch that balances them sits at eps^(1/3).
    tolerance = float(jnp.finfo(values.dtype).eps) ** (1.0 / 3.0)
    close = jnp.abs(delta) <= tolerance * (1.0 + jnp.max(jnp.abs(values)))
    secant = (evaluated[:, None] - evaluated[None, :]) / jnp.where(
        close, 1.0, delta
    ).reshape(3, 3, *trailing)
    midpoint = 0.5 * (values[:, None] + values[None, :])
    slope = jax.vmap(jax.vmap(lambda v: jax.jacfwd(h)(v, params)))(midpoint)
    return jnp.where(close.reshape(3, 3, *trailing), slope, secant)


def matrix_function(h: Callable, matrix: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    """``Q diag(h(v_i, params)) Q^T`` for symmetric ``matrix = Q diag(v) Q^T``.

    Its derivative is the Daleckii-Krein formula, which needs divided differences of ``h``
    but never the derivative of an eigenvector. That is the point: autodiff through
    ``eigh`` divides by ``v_i - v_j`` and returns NaN at repeated eigenvalues, and the rest
    state has all three equal. The result has shape ``(3, 3) + h's shape``.
    """

    @jax.custom_jvp
    def apply(matrix, params):
        values, vectors = jnp.linalg.eigh(matrix)
        return jnp.einsum(
            "ia,a...,ja->ij...", vectors, _evaluate(h, values, params), vectors
        )

    @partial(apply.defjvp, symbolic_zeros=True)
    def apply_jvp(primals, tangents):
        matrix, params = primals
        d_matrix, d_params = tangents
        out = apply(matrix, params)
        tangent = jnp.zeros_like(out)
        if not _is_zero(d_matrix):
            # Not stop_gradient-ed on purpose: a third derivative in the matrix would go
            # through eigh here and come out NaN at a repeated eigenvalue, which is loud.
            # With stop_gradient it would come out silently wrong.
            values, vectors = jnp.linalg.eigh(matrix)
            differences = _divided_differences(h, values, params)
            rotated = (vectors.T @ d_matrix @ vectors).reshape(
                3, 3, *(1,) * (differences.ndim - 2)
            )
            tangent = tangent + jnp.einsum(
                "ia,ab...,jb->ij...", vectors, rotated * differences, vectors
            )
        if not _is_zero(d_params):
            tangent = tangent + matrix_function(_parameter_jacobian(h), matrix, params) @ d_params
        return out, tangent

    return apply(matrix, params)


def spectral_sum(g: Callable, matrix: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    """``sum_i g(v_i, params)`` over the eigenvalues of a symmetric matrix.

    First and second derivatives are exact and finite at repeated eigenvalues: the
    gradient is the matrix function ``g'(matrix)`` and its derivative is handled by
    ``matrix_function``. ``g`` takes a scalar eigenvalue and a flat parameter vector, and
    must be twice differentiable in the eigenvalue.
    """

    @jax.custom_jvp
    def total(matrix, params):
        return jnp.sum(_evaluate(g, jnp.linalg.eigvalsh(matrix), params), axis=0)

    @partial(total.defjvp, symbolic_zeros=True)
    def total_jvp(primals, tangents):
        matrix, params = primals
        d_matrix, d_params = tangents
        out = total(matrix, params)
        tangent = jnp.zeros_like(out)
        if not _is_zero(d_matrix):
            gradient = matrix_function(jax.jacfwd(g), matrix, params)
            tangent = tangent + jnp.einsum("ij...,ij->...", gradient, d_matrix)
        if not _is_zero(d_params):
            tangent = tangent + spectral_sum(_parameter_jacobian(g), matrix, params) @ d_params
        return out, tangent

    return total(matrix, params)


# ---- the laws: each is only its distortion energy f, zero at rest by construction -------


def _powers(x: jnp.ndarray, count: int) -> jnp.ndarray:
    """``[1, x, x^2, ...]`` by repeated products; ``x ** arange`` has a NaN slope at 0."""
    powers = [jnp.ones_like(x)]
    for _ in range(count - 1):
        powers.append(powers[-1] * x)
    return jnp.stack(powers)


@pytree_dataclass
class Polynomial:
    """Generalised Rivlin: ``f = sum_pq C[p, q] (I1 - 3)^p (I2 - 3)^q``; ``C[0, 0]`` is ignored.

    Neo-Hookean, Mooney-Rivlin, Yeoh and the Arruda-Boyce series are presets of this.
    """

    coefficients: jnp.ndarray  # (P + 1, Q + 1)

    name = "polynomial"

    def distortion(self, strain: Strain) -> jnp.ndarray:
        coefficients = self.coefficients.at[0, 0].set(0.0)
        rows, columns = coefficients.shape
        return _powers(strain.i1, rows) @ coefficients @ _powers(strain.i2, columns)


@pytree_dataclass
class StVenantKirchhoff:
    """``f = tr(E^2)``, the shear half of St. Venant-Kirchhoff.

    The textbook volumetric half, ``lam / 2 tr(E)^2``, is replaced by the shared ``J`` term.
    That is not cosmetic: the textbook energy depends on ``C`` alone, so a mirrored element
    is a second rest state and stays inverted (Irving et al. 2004, cited by Smith et al.).
    Here the construction gives ``alpha = 1`` and no remapping:
    ``Psi = mu tr(E^2) + lam / 2 (J - 1)^2``.
    """

    name = "st_venant_kirchhoff"

    def distortion(self, strain: Strain) -> jnp.ndarray:
        return 0.25 * jnp.sum(strain.green2 * strain.green2)


@pytree_dataclass
class Gent:
    """``f = -Jm / 2 log(1 - (I1 - 3) / Jm)``, continued quadratically near the limit.

    The singularity at ``I1 - 3 = Jm`` is the model's limiting chain extension. It is a
    tension singularity, not an inversion one, and the stable construction cannot remove
    it. Beyond ``fraction * Jm`` the energy follows its own second-order Taylor expansion:
    C2, finite everywhere, and identical to Gent below the threshold.
    """

    limit: jnp.ndarray  # Jm
    fraction: jnp.ndarray  # where the continuation takes over, as a fraction of Jm

    name = "gent"

    def distortion(self, strain: Strain) -> jnp.ndarray:
        limit, fraction = self.limit, self.fraction
        start = fraction * limit
        inside = strain.i1 <= start
        exact = -0.5 * limit * jnp.log1p(-jnp.where(inside, strain.i1, start) / limit)
        excess = strain.i1 - start
        slope = 0.5 / (1.0 - fraction)
        curvature = 0.5 / (limit * (1.0 - fraction) ** 2)
        continued = (
            -0.5 * limit * jnp.log1p(-fraction)
            + slope * excess
            + 0.5 * curvature * excess * excess
        )
        return jnp.where(inside, exact, continued)


def _ogden_term(eigenvalue: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    """``sum_p mu_p / a_p (sigma^a_p - 1)`` for one eigenvalue of ``C - I``.

    ``params`` is ``[moduli..., exponents..., stretch_floor^2]``.
    """
    terms = (params.shape[0] - 1) // 2
    moduli, exponents, floor_squared = params[:terms], params[terms:-1], params[-1]
    half = 0.5 * exponents
    squared_stretch = 1.0 + eigenvalue
    inside = squared_stretch >= floor_squared
    exact = jnp.expm1(
        half * jnp.log1p(jnp.where(inside, eigenvalue, floor_squared - 1.0))
    )
    at_floor = floor_squared**half
    excess = squared_stretch - floor_squared
    continued = (
        (at_floor - 1.0)
        + half * at_floor / floor_squared * excess
        + 0.5 * half * (half - 1.0) * at_floor / floor_squared**2 * excess * excess
    )
    return jnp.sum(moduli / exponents * jnp.where(inside, exact, continued))


@pytree_dataclass
class Ogden:
    """``f = sum_p mu_p / a_p (s1^a_p + s2^a_p + s3^a_p - 3)`` in unnormalised stretches.

    Written as a function of the eigenvalues of ``C``, i.e. of squared stretches, so no SVD
    sign convention enters. A stretch power is not smooth through zero unless the exponent
    is an even integer, and a negative exponent is singular there. Below ``stretch_floor``
    each term therefore follows its second-order Taylor expansion in the squared stretch:
    an even quartic in the stretch, C2 at the floor, and exact for exponents 2 and 4.
    """

    moduli: jnp.ndarray  # (P,)
    exponents: jnp.ndarray  # (P,)
    stretch_floor: jnp.ndarray

    name = "ogden"

    def distortion(self, strain: Strain) -> jnp.ndarray:
        params = jnp.concatenate(
            [self.moduli, self.exponents, jnp.reshape(self.stretch_floor**2, (1,))]
        )
        return spectral_sum(_ogden_term, strain.green2, params)


def neo_hookean() -> Polynomial:
    """``f = I1 - 3``. Through the construction this is ``materials``' stable Neo-Hookean."""
    return Polynomial(coefficients=jnp.asarray([[0.0], [1.0]]))


def mooney_rivlin(c10, c01) -> Polynomial:
    zero = jnp.zeros_like(jnp.asarray(c10, dtype=float))
    return Polynomial(
        coefficients=jnp.stack(
            [jnp.stack([zero, jnp.asarray(c01, dtype=float)]), jnp.stack([jnp.asarray(c10, dtype=float), zero])]
        )
    )


def yeoh(c10, c20, c30) -> Polynomial:
    values = [0.0, c10, c20, c30]
    return Polynomial(
        coefficients=jnp.stack([jnp.asarray(v, dtype=float) for v in values])[:, None]
    )


#: ``_ARRUDA_BOYCE_SHIFT[k, i]``: the coefficient of ``(I1 - 3)^k`` in ``I1^(i+1) - 3^(i+1)``.
_ARRUDA_BOYCE_SHIFT = np.array(
    [
        [math.comb(i, k) * 3.0 ** (i - k) if 1 <= k <= i else 0.0 for i in range(1, 6)]
        for k in range(6)
    ]
)


def arruda_boyce(chain_segments) -> Polynomial:
    """The five-term series ``f = sum_i a_i(N) (I1^i - 3^i)``, re-expanded about ``I1 = 3``.

    ``N`` is the number of rigid links per chain; the locking stretch is ``sqrt(N)``.
    """
    n = jnp.asarray(chain_segments, dtype=float)
    series = jnp.stack(
        [
            0.5 * jnp.ones_like(n),
            1.0 / (20.0 * n),
            11.0 / (1050.0 * n**2),
            19.0 / (7000.0 * n**3),
            519.0 / (673750.0 * n**4),
        ]
    )
    shift = jnp.asarray(_ARRUDA_BOYCE_SHIFT, dtype=series.dtype)
    return Polynomial(coefficients=(shift @ series)[:, None])


def _concrete(value) -> np.ndarray | None:
    """``value`` as NumPy, or ``None`` while it is being traced (its values are then unknown)."""
    return None if isinstance(value, jax.core.Tracer) else np.asarray(value)


def gent(limit, fraction=0.9) -> Gent:
    """Gent's law. ``limit`` must be positive and ``fraction`` in (0, 1): at ``fraction >= 1`` the
    continuation never takes over and the energy is singular (checked on concrete values)."""
    limit, fraction = jnp.asarray(limit, dtype=float), jnp.asarray(fraction, dtype=float)
    values = _concrete(limit), _concrete(fraction)
    if values[0] is not None and not np.all(values[0] > 0.0):
        raise ValueError("gent: limit must be positive")
    if values[1] is not None and not np.all((values[1] > 0.0) & (values[1] < 1.0)):
        raise ValueError("gent: fraction must lie in (0, 1)")
    return Gent(limit=limit, fraction=fraction)


def ogden(moduli, exponents, stretch_floor=0.5) -> Ogden:
    """Ogden's law. ``moduli`` and ``exponents`` are 1-D and of one length (always checked: arrays
    of different lengths would otherwise broadcast or pair up silently); the exponents must be
    nonzero and the floor in (0, 1) (checked on concrete values)."""
    moduli, exponents = jnp.asarray(moduli, dtype=float), jnp.asarray(exponents, dtype=float)
    stretch_floor = jnp.asarray(stretch_floor, dtype=float)
    if moduli.ndim != 1 or exponents.ndim != 1 or moduli.shape != exponents.shape or moduli.shape[0] == 0:
        raise ValueError(
            f"ogden: moduli and exponents must be 1-D and match in length, got shapes "
            f"{moduli.shape} and {exponents.shape}"
        )
    values = _concrete(exponents), _concrete(stretch_floor)
    if values[0] is not None and np.any(values[0] == 0.0):
        raise ValueError("ogden: exponents must be nonzero")
    if values[1] is not None and not np.all((values[1] > 0.0) & (values[1] < 1.0)):
        raise ValueError("ogden: stretch_floor must lie in (0, 1)")
    return Ogden(moduli=moduli, exponents=exponents, stretch_floor=stretch_floor)


def st_venant_kirchhoff() -> StVenantKirchhoff:
    return StVenantKirchhoff()


# ---- the shared construction ------------------------------------------------------------


class ModelConstants(NamedTuple):
    scale: jnp.ndarray  # s
    lam: jnp.ndarray  # lam'
    alpha: jnp.ndarray
    origin: jnp.ndarray  # c


def _second(function: Callable, at: jnp.ndarray) -> jnp.ndarray:
    return jax.jacfwd(jax.jacfwd(function))(at)


class RestExpansion(NamedTuple):
    """The law's own second-order expansion at rest, before the origin term is taken off.

    ``f`` along a uniaxial stretch ``1 + h`` is ``p h + (a + b) h^2`` and along a pure shear
    ``a h^2``; ``a + p / 2`` is the law's small-strain shear stiffness per unit scale. ``origin``
    is the constant ``c`` of the origin term, which takes ``c / 2`` of that stiffness.
    """

    p: jnp.ndarray
    a: jnp.ndarray
    b: jnp.ndarray
    origin: jnp.ndarray


def rest_expansion(law, dtype) -> RestExpansion:
    zero = jnp.zeros((), dtype=dtype)
    identity = jnp.eye(3, dtype=dtype)
    uniaxial = jnp.zeros((3, 3), dtype=dtype).at[0, 0].set(1.0)
    shear = uniaxial.at[1, 1].set(-1.0)

    def along(base, direction):
        return lambda h: law.distortion(strain_measures(base + h * direction))

    stretch = along(identity, uniaxial)
    p = jax.jacfwd(stretch)(zero)
    a = 0.25 * _second(along(identity, shear), zero)
    b = 0.5 * _second(stretch, zero) - a
    origin = jnp.maximum(0.5 * _second(along(jnp.zeros_like(identity), uniaxial), zero), 0.0)
    return RestExpansion(p=p, a=a, b=b, origin=origin)


def model_constants(material, dtype) -> ModelConstants:
    """``(s, lam', alpha, c)`` for ``material.law``; see the module docstring."""
    p, a, b, origin = rest_expansion(material.law, dtype)

    # The origin term's own contribution: log((I1 + 1) / 4) has p = 1/2, A = 1/4, B = -1/8.
    p = p - 0.5 * origin
    a = a - 0.25 * origin
    b = b + 0.125 * origin

    scale = material.mu / (a + 0.5 * p)
    lam = material.lam + scale * (p - 2.0 * b)
    alpha = 1.0 + scale * p / lam
    return ModelConstants(scale=scale, lam=lam, alpha=alpha, origin=origin)


def stable_energy_density(material, f: jnp.ndarray) -> jnp.ndarray:
    """Energy density of ``material.law`` under the stable construction. Zero at rest."""
    constants = model_constants(material, f.dtype)
    strain = strain_measures(f)
    j = jnp.dot(f[:, 0], jnp.cross(f[:, 1], f[:, 2]))
    distortion = material.law.distortion(strain) - constants.origin * jnp.log1p(
        strain.i1 / 4.0
    )
    volumetric = (j - 1.0) * (j + 1.0 - 2.0 * constants.alpha)
    return constants.scale * distortion + 0.5 * constants.lam * volumetric


# ---- configuration ----------------------------------------------------------------------

DEFAULT_MODEL = "stable_neo_hookean"


def _floats(value, context: str, *, depth: int):
    """Nested lists of numbers of exactly ``depth`` levels, as nested tuples of floats."""
    if depth == 0:
        if isinstance(value, bool):
            raise ValueError(f"{context} must be numeric, got bool")
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{context} must be numeric") from exc
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{context} must be a non-empty list")
    return tuple(
        _floats(entry, f"{context}[{index}]", depth=depth - 1)
        for index, entry in enumerate(value)
    )


class _Model(NamedTuple):
    #: parameter name -> (nesting depth, default); ``...`` marks a required parameter
    parameters: Mapping[str, tuple[int, Any]]
    build: Callable[..., Any]
    #: the textbook small-strain shear modulus implied by the parameters, if they imply one
    shear_modulus: Callable[..., float] | None = None


_MODELS: dict[str, _Model] = {
    DEFAULT_MODEL: _Model({}, lambda: None),
    "neo_hookean": _Model({}, lambda: None),
    "mooney_rivlin": _Model(
        {"c10": (0, ...), "c01": (0, ...)},
        mooney_rivlin,
        lambda c10, c01: 2.0 * (c10 + c01),
    ),
    "yeoh": _Model(
        {"c10": (0, ...), "c20": (0, ...), "c30": (0, ...)},
        yeoh,
        lambda c10, c20, c30: 2.0 * c10,
    ),
    "polynomial": _Model(
        {"coefficients": (2, ...)},
        lambda coefficients: Polynomial(coefficients=jnp.asarray(coefficients)),
        lambda coefficients: 2.0
        * (
            (coefficients[1][0] if len(coefficients) > 1 else 0.0)
            + (coefficients[0][1] if len(coefficients[0]) > 1 else 0.0)
        ),
    ),
    "arruda_boyce": _Model({"chain_segments": (0, ...)}, arruda_boyce),
    "gent": _Model({"limit": (0, ...), "fraction": (0, 0.9)}, gent),
    "ogden": _Model(
        {"moduli": (1, ...), "exponents": (1, ...), "stretch_floor": (0, 0.5)},
        ogden,
        lambda moduli, exponents, stretch_floor: 0.5
        * sum(m * a for m, a in zip(moduli, exponents)),
    ),
    "st_venant_kirchhoff": _Model({}, st_venant_kirchhoff),
}

MODEL_NAMES = tuple(_MODELS)


def parse_model_parameters(model: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a model's parameters from a config mapping and fill in the defaults."""
    if model not in _MODELS:
        raise ValueError(
            f"material.model must be one of {', '.join(MODEL_NAMES)}; got {model!r}"
        )
    spec = _MODELS[model].parameters
    unknown = sorted(set(raw) - set(spec))
    if unknown:
        raise ValueError(
            f"material.model {model!r} does not take {', '.join(unknown)}"
            + (f"; it takes {', '.join(spec)}" if spec else "")
        )
    parsed = {}
    for name, (depth, default) in spec.items():
        if name in raw:
            parsed[name] = _floats(raw[name], f"material.{name}", depth=depth)
        elif default is ...:
            raise ValueError(f"material.model {model!r} requires material.{name}")
        else:
            parsed[name] = default
    if model == "polynomial":
        widths = {len(row) for row in parsed["coefficients"]}
        if len(widths) != 1:
            raise ValueError("material.coefficients rows must all have the same length")
    if model == "ogden":
        if len(parsed["moduli"]) != len(parsed["exponents"]):
            raise ValueError("material.moduli and material.exponents must match in length")
        if any(a == 0.0 for a in parsed["exponents"]):
            raise ValueError("material.exponents must be nonzero")
        if not 0.0 < parsed["stretch_floor"] < 1.0:
            raise ValueError("material.stretch_floor must lie in (0, 1)")
    if model == "gent":
        if parsed["limit"] <= 0.0:
            raise ValueError("material.limit must be positive")
        if not 0.0 < parsed["fraction"] < 1.0:
            raise ValueError("material.fraction must lie in (0, 1)")
    if model == "arruda_boyce" and parsed["chain_segments"] <= 0.0:
        raise ValueError("material.chain_segments must be positive")
    return parsed


def textbook_shear_modulus(model: str, parameters: Mapping[str, Any]) -> float | None:
    """The small-strain ``mu`` the textbook law implies, or ``None`` if it must be given."""
    rule = _MODELS[model].shear_modulus
    return None if rule is None else float(rule(**parameters))


def build_law(model: str, parameters: Mapping[str, Any]):
    """The law object for a parsed config; ``None`` for the default stable Neo-Hookean."""
    return _MODELS[model].build(**parameters)


def model_name(material) -> str:
    return DEFAULT_MODEL if material.law is None else material.law.name


# ---- checks run once, when a problem is assembled ---------------------------------------

#: The largest stretch of ``material_issues``' scan for an energy that falls below rest.
_FAR_STRETCH = 30.0


def material_issues(material) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` for a material with a law.

    Errors are parameter sets for which the construction itself fails: a shear modulus
    that is not positive, a law with no shear stiffness of its own at rest, or one whose
    stiffness the origin term uses up (the law may be a sound one; the stable form cannot
    represent it with these parameters, and the message says which case it is).

    Warnings come from a scan along uniaxial stretch and uniform scaling, over stretches
    -2 to 3 and on to ``_FAR_STRETCH``:

    * a minimum other than rest. Smith et al. prove there are none for stable Neo-Hookean,
      and nothing proves it for the other laws. A minimum along a line is necessary for a
      spurious rest state, not sufficient.
    * an energy below its rest value, or still falling at the far end of the scan: rest is
      then not the lowest state and the energy may be unbounded below (a polynomial whose
      leading coefficient is negative).
    """
    dtype = jnp.asarray(material.mu).dtype
    name = material.law.name
    mu = float(material.mu)
    if not mu > 0.0:
        return [f"{name}: material.mu must be positive, got {mu:.3g}"], []
    constants = model_constants(material, dtype)
    scale, lam = float(constants.scale), float(constants.lam)
    if not (math.isfinite(scale) and math.isfinite(lam)):
        return [f"{name}: the model constants are not finite"], []
    errors = []
    if scale <= 0.0:
        raw = rest_expansion(material.law, dtype)
        stiffness, origin = float(raw.a + 0.5 * raw.p), float(raw.origin)
        if stiffness <= 0.0:
            errors.append(f"{name}: the law's small-strain shear stiffness is not positive")
        else:
            hint = (
                "; changing material.stretch_floor changes that term"
                if name == "ogden"
                else ""
            )
            errors.append(
                f"{name}: the stable form cannot represent this law with these parameters: "
                f"its origin term (c = {origin:.3g}) takes {0.5 * origin:.3g} of the law's "
                f"small-strain shear stiffness {stiffness:.3g} and leaves none{hint}"
            )
    if lam <= 0.0:
        errors.append(
            f"{material.law.name}: the volumetric modulus of the stable form is "
            f"{lam:.3g}, not positive; raise material.lam"
        )
    if errors:
        return errors, []

    stretches = jnp.linspace(-2.0, 3.0, 1001, dtype=dtype)
    far = jnp.asarray(np.geomspace(3.0, _FAR_STRETCH, 33), dtype=dtype)
    identity = jnp.eye(3, dtype=dtype)
    uniaxial = jnp.zeros((3, 3), dtype=dtype).at[0, 0].set(1.0)
    modes = {
        "uniaxial stretch": lambda s: identity + (s - 1.0) * uniaxial,
        "uniform scaling": lambda s: s * identity,
    }
    warnings = []
    for label, gradient_at in modes.items():
        slopes = np.asarray(
            jax.vmap(jax.grad(lambda s: stable_energy_density(material, gradient_at(s))))(
                stretches
            )
        )
        grid = np.asarray(stretches)
        # Rest is a minimum by construction; a point-crushed element (uniform scaling to
        # zero) is the critical point the origin term makes degenerate.
        kept = np.abs(grid - 1.0) > 0.03
        if label == "uniform scaling":
            kept &= np.abs(grid) > 0.03
        rising = (slopes[:-1] < 0.0) & (slopes[1:] > 0.0) & kept[:-1] & kept[1:]
        for index in np.flatnonzero(rising):
            # A minimum along the line may still be a saddle of the full energy (the
            # stable St. Venant-Kirchhoff has one under uniform scaling, at a point
            # reflection). Only a positive semi-definite Hessian makes it a rest state.
            weight = slopes[index] / (slopes[index] - slopes[index + 1])
            stretch = float(grid[index] + weight * (grid[index + 1] - grid[index]))
            hessian = jax.hessian(lambda f: stable_energy_density(material, f))(
                gradient_at(jnp.asarray(stretch, dtype=dtype))
            )
            eigenvalues = np.linalg.eigvalsh(np.asarray(hessian).reshape(9, 9))
            if eigenvalues.min() >= -1e-6 * np.abs(eigenvalues).max():
                warnings.append(
                    f"{material.law.name}: the energy has a second minimum along {label} "
                    f"near stretch {stretch:.2f}"
                )
        if not np.all(np.isfinite(slopes)):
            warnings.append(f"{material.law.name}: the stress is not finite along {label}")
        # Rest has energy zero. Anything measurably below it (well clear of rounding, on the
        # scale of mu) is a lower state than rest.
        energy_at = jax.vmap(
            jax.value_and_grad(lambda s: stable_energy_density(material, gradient_at(s)))
        )
        sampled = np.concatenate([grid, np.asarray(far)])
        energies = np.concatenate(
            [np.asarray(energy_at(stretches)[0]), np.asarray(energy_at(far)[0])]
        )
        below = np.flatnonzero(energies < -1.0e-4 * mu)
        if below.size:
            nearest = below[np.argmin(np.abs(sampled[below] - 1.0))]
            warnings.append(
                f"{name}: the energy falls below its rest value along {label} "
                f"(from stretch {sampled[nearest]:.2f}); rest is not its lowest state and "
                f"the energy may be unbounded below"
            )
        elif float(energy_at(far[-1:])[1][0]) < 0.0:
            warnings.append(
                f"{name}: the energy is still falling at stretch {_FAR_STRETCH:g} along "
                f"{label}; it may be unbounded below"
            )
    return errors, warnings
