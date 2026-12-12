"""The material's constitutive law as the CUDA kernels read it (elastic.cu).

The default stable Neo-Hookean has its own code path in the kernels and needs no record. Every
other law of ``solver.constitutive`` shares one form,

    psi = s [f(C) - c log((I1 + 1) / 4)] + lam' / 2 [(J - alpha)^2 - (1 - alpha)^2],

and reaches the kernels as a kind (a static integer) and a record of doubles:

    [kind, k_s, k_l, k_a, c, n0, n1, 0, parameters...]

with ``s = mu k_s``, ``lam' = lam + mu k_l`` and ``alpha = 1 + mu k_a / lam'`` formed per tet from
its own ``mu`` and ``lam``. The three factors and ``c`` come from ``constitutive.model_constants``,
so the kernels and the JAX energy use the same constants. The record's values may be traced; its
kind and length are static.

The kernels branch on the law's static shape (``law_dims``: kind and term counts, passed as
attributes) and never on the record's own first entries, and the handlers reject a record whose
length is not the one that shape has (``record_length``). A record made for another law therefore
cannot select a different material or a read past its end; one made for the same kind of law with
other coefficients is simply that law (the solver's carry holds the record of the problem it was
made for).
"""

import types

import jax.numpy as jnp

from diff_vbd.solver.constitutive import model_constants

HEAD = 8
STABLE_NEO_HOOKEAN, POLYNOMIAL, GENT, OGDEN, ST_VENANT_KIRCHHOFF = 0, 1, 2, 3, 4
_KINDS = {"polynomial": POLYNOMIAL, "gent": GENT, "ogden": OGDEN, "st_venant_kirchhoff": ST_VENANT_KIRCHHOFF}
#: Doubles of per-tet state the megakernel keeps (elastic.cu: SNH_STATE, LAW_STATE).
STATE_DEFAULT, STATE_LAW = 35, 60


def law_kind(law) -> int:
    """The kernels' integer for ``material.law``; raises for a law they do not implement."""
    if law is None:
        return STABLE_NEO_HOOKEAN
    kind = _KINDS.get(getattr(law, "name", None))
    if kind is None:
        raise NotImplementedError(
            f"solver 'newton_mk' has no CUDA kernel for the constitutive law {type(law).__name__}; "
            f"it implements stable Neo-Hookean and {', '.join(sorted(_KINDS))}"
        )
    return kind


def law_dims(law) -> tuple[int, int, int]:
    """``(kind, n0, n1)``: the law's static shape as the kernels take it (elastic.cu, ``LawDims``).

    ``n0`` and ``n1`` are the polynomial's coefficient rows and columns, or the Ogden term count and 0.
    """
    kind = law_kind(law)
    if kind == POLYNOMIAL:
        n0, n1 = (int(n) for n in jnp.shape(law.coefficients))
        return kind, n0, n1
    if kind == OGDEN:
        return kind, int(jnp.shape(law.moduli)[0]), 0
    return kind, 0, 0


def record_length(law) -> int:
    """Doubles in ``law_record(law)`` (elastic.cu, ``law_record_size``)."""
    kind, n0, n1 = law_dims(law)
    return HEAD + {POLYNOMIAL: n0 * n1, GENT: 2, OGDEN: 2 * n0 + 1}.get(kind, 0)


def checked_record(law, record):
    """``record`` if it has the shape of ``law``'s record, else an error; ``law_record(law)`` for ``None``."""
    if record is None:
        return law_record(law)
    expected = (record_length(law),)
    if tuple(jnp.shape(record)) != expected:
        raise ValueError(
            f"newton_mk: the law record has shape {tuple(jnp.shape(record))}, but the material's law "
            f"({'stable Neo-Hookean' if law is None else type(law).__name__}) has a record of shape {expected}; "
            f"the carry was made for a problem with another constitutive law")
    return record


def state_stride(law) -> int:
    return STATE_DEFAULT if law is None else STATE_LAW


def law_record(law) -> jnp.ndarray:
    """The record of doubles for ``material.law`` (zeros for the default law)."""
    f64 = jnp.float64
    kind = law_kind(law)
    if kind == STABLE_NEO_HOOKEAN:
        return jnp.zeros((HEAD,), f64)
    # The constants are linear in mu and affine in lam; read the factors off unit moduli.
    unit = model_constants(types.SimpleNamespace(mu=jnp.asarray(1.0, f64), lam=jnp.asarray(1.0, f64), law=law), f64)
    k_s, k_l, k_a = unit.scale, unit.lam - 1.0, (unit.alpha - 1.0) * unit.lam
    n0 = n1 = 0
    if kind == POLYNOMIAL:
        coefficients = jnp.asarray(law.coefficients, f64).at[0, 0].set(0.0)
        n0, n1 = coefficients.shape
        parameters = coefficients.reshape(-1)
    elif kind == GENT:
        parameters = jnp.stack([jnp.asarray(law.limit, f64), jnp.asarray(law.fraction, f64)])
    elif kind == OGDEN:
        n0 = law.moduli.shape[0]
        parameters = jnp.concatenate([
            jnp.asarray(law.moduli, f64), jnp.asarray(law.exponents, f64),
            jnp.reshape(jnp.asarray(law.stretch_floor, f64) ** 2, (1,))])
    else:
        parameters = jnp.zeros((0,), f64)
    head = jnp.stack([jnp.asarray(v, f64) for v in (kind, k_s, k_l, k_a, unit.origin, n0, n1, 0.0)])
    return jnp.concatenate([head, parameters])
