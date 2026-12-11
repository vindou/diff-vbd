"""Closed-form references, implemented independently of the solver.

Every function here is written from the textbook statement of its result, deliberately not
by reusing the solver's own expressions. A reference that shares code with the thing it
validates cannot detect an error in the shared part -- which is the entire failure mode this
module exists to prevent.

That applies most sharply to ``stable_neo_hookean_reference``. ``solver.materials`` implements
the same energy in an algebraically rearranged form, chosen so that the small quantities near
``F = I`` are formed without cancellation. The claim that the rearrangement is *algebraically
identical* is exactly the kind of claim that is true when written and false three refactors
later, so it is written here the plain way and compared.

Beam-theory results carry their own modelling error, and ``beam_reference`` reports it rather
than leaving the caller to guess a tolerance. A closed form used outside its domain of
validity measures the theory, not the solver.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Timoshenko shear correction factor for a rectangular cross-section.
_RECTANGULAR_SHEAR_FACTOR = 5.0 / 6.0


def lame_to_youngs_poisson(mu: float, lam: float) -> tuple[float, float]:
    """Convert Lame parameters to ``(youngs_modulus, poisson_ratio)``."""
    youngs = mu * (3.0 * lam + 2.0 * mu) / (lam + mu)
    poisson = lam / (2.0 * (lam + mu))
    return float(youngs), float(poisson)


@dataclass(frozen=True)
class BeamReference:
    """A beam-theory deflection together with an honest statement of its own error.

    ``violations`` is the part that earns its keep. Linear beam theory needs *three*
    independent things to hold at once, and fixing one by hand tends to break another:

    * **slenderness** high enough that shear and clamped-end effects are small;
    * **small deflection**, because the theory is linear -- a beam sagging a third of its
      own length is in a geometrically nonlinear regime the closed form does not describe;
    * **Poisson ratio away from 1/2**, because linear tetrahedra lock as the material
      approaches incompressible, and locking error would be charged to the solver.

    Making the shipped 100x20x20 beam slender enough for the first, by thinning it, makes it
    sag 45% of its length and violates the second. So the envelope is checked rather than
    assumed, and a case that leaves it reports why instead of quietly returning a number.
    """

    euler_bernoulli: float
    timoshenko: float
    slenderness: float
    shear_fraction: float
    deflection_ratio: float
    poisson: float
    modelling_tolerance: float
    violations: tuple[str, ...]

    @property
    def value(self) -> float:
        """The reference to compare against: always the shear-corrected one."""
        return self.timoshenko

    @property
    def is_valid(self) -> bool:
        return not self.violations

    def describe(self) -> str:
        head = (
            f"L/h={self.slenderness:.1f}, delta/L={self.deflection_ratio:.2%}, "
            f"nu={self.poisson:.3f}, shear={self.shear_fraction:.2%} "
            f"-> {self.timoshenko:.4f} +-{self.modelling_tolerance:.0%}"
        )
        return head if self.is_valid else head + "  VIOLATIONS: " + "; ".join(self.violations)


def beam_reference(
    *,
    length: float,
    height: float,
    depth: float,
    mu: float,
    lam: float,
    density: float,
    gravity: float = 9.81,
) -> BeamReference:
    """Tip deflection of a cantilever sagging under its own weight.

    Euler-Bernoulli gives ``w L^4 / (8 E I)``; Timoshenko adds ``w L^2 / (2 k G A)`` for the
    shear the former neglects. The shear term scales as ``(h/L)^2`` relative to the bending
    term, which is why slenderness decides whether the reference is worth anything.

    ``modelling_tolerance`` is the band inside which beam theory can be believed for this
    geometry -- not a solver tolerance. It is deliberately generous below slenderness 10,
    where the clamped-end restraint and three-dimensional effects that beam theory does not
    describe at all start to matter more than the shear term it does describe.
    """
    youngs, poisson = lame_to_youngs_poisson(mu, lam)
    shear_modulus = youngs / (2.0 * (1.0 + poisson))
    area = height * depth
    second_moment = depth * height**3 / 12.0
    load_per_length = density * area * gravity

    bending = load_per_length * length**4 / (8.0 * youngs * second_moment)
    shear = load_per_length * length**2 / (
        2.0 * _RECTANGULAR_SHEAR_FACTOR * shear_modulus * area
    )
    slenderness = length / height
    total = bending + shear
    deflection_ratio = total / length

    if slenderness >= 20.0:
        tolerance = 0.02
    elif slenderness >= 10.0:
        tolerance = 0.05
    else:
        tolerance = 0.15

    violations = []
    if slenderness < 10.0:
        violations.append(
            f"slenderness {slenderness:.1f} < 10: shear and clamped-end effects are not "
            f"described by beam theory at this thickness"
        )
    if deflection_ratio > 0.05:
        violations.append(
            f"deflection {deflection_ratio:.1%} of length exceeds 5%: linear beam theory "
            f"assumes small deflection, and this is geometrically nonlinear"
        )
    if poisson > 0.40:
        violations.append(
            f"poisson {poisson:.3f} > 0.40: linear tetrahedra lock near incompressibility, "
            f"so discretisation error would be charged to the solver"
        )

    return BeamReference(
        euler_bernoulli=float(bending),
        timoshenko=float(total),
        slenderness=float(slenderness),
        shear_fraction=float(shear / total),
        deflection_ratio=float(deflection_ratio),
        poisson=float(poisson),
        modelling_tolerance=tolerance,
        violations=tuple(violations),
    )


@dataclass(frozen=True)
class HangingBarReference:
    """A prismatic bar hanging under its own weight, clamped at the top.

    The one-dimensional solution. A section at height ``z`` carries the weight of
    everything below it, so ``N(z) = rho g A z`` and ``sigma_zz(z) = rho g z`` -- linear,
    zero at the free end, maximum at the clamp. Integrating ``eps = sigma / E`` downward
    from the clamp gives a *quadratic* displacement field::

        u(z) = (rho g / 2E) (L^2 - z^2)      downward, zero at the clamp

    which is what makes this a pointwise case rather than a single tip number.

    **Why it earns its place next to the beam.** It loads an *axial* mode. Local
    Gauss-Seidel relaxation converges on short-wavelength modes quickly and on smooth
    global ones at ``1 - O(1/N^2)`` per sweep, so a cantilever's slender bending is the
    worst case a method like VBD can be handed and an axial bar is close to the best.
    Measured on this solver: the bar reaches 95.7% of the closed form in 9000 sweeps with
    the equilibrium residual falling 14.5x, while the cantilever reaches 0.09% with its
    residual flat. Same solver, same material -- the difference is the mode.

    **Domain of validity.** The 1-D solution assumes uniaxial stress with *free* lateral
    contraction. A fully clamped end face forbids Poisson contraction, so within roughly
    one cross-section width of the clamp the material is stiffer than the theory and the
    bar elongates slightly less. That is Saint-Venant's principle, it is a property of the
    boundary condition rather than an error, and ``valid_below`` marks where to stop
    comparing.
    """

    length: float
    width: float
    youngs: float
    density: float
    gravity: float

    @property
    def _coefficient(self) -> float:
        return self.density * self.gravity / (2.0 * self.youngs)

    def displacement(self, z: np.ndarray) -> np.ndarray:
        """Downward displacement at reference height ``z``, zero at the clamp."""
        z = np.asarray(z, dtype=np.float64)
        return self._coefficient * (self.length**2 - z**2)

    def sigma_zz(self, z: np.ndarray) -> np.ndarray:
        """Axial stress: linear in height, zero at the free end."""
        z = np.asarray(z, dtype=np.float64)
        return self.density * self.gravity * z

    @property
    def tip_displacement(self) -> float:
        """Total elongation, ``rho g L^2 / 2E``."""
        return float(self.displacement(0.0))

    @property
    def valid_below(self) -> float:
        """Heights below this are more than 1.5 widths clear of the clamp."""
        return self.length - 1.5 * self.width


def hanging_bar_reference(
    *,
    length: float,
    width: float,
    mu: float,
    lam: float,
    density: float,
    gravity: float = 9.81,
) -> HangingBarReference:
    youngs, _poisson = lame_to_youngs_poisson(mu, lam)
    return HangingBarReference(
        length=float(length),
        width=float(width),
        youngs=youngs,
        density=float(density),
        gravity=float(gravity),
    )


@dataclass(frozen=True)
class LameThickCylinderReference:
    """Plane-strain Lame solution for a hollow cylinder driven by bore displacement.

    The displacement field of the axisymmetric plane-strain problem is ``u_r = A r + B/r``
    (Timoshenko & Goodier, Art. 28). The two constants come from the two boundary
    conditions this benchmark actually imposes: prescribed radial displacement ``delta``
    at the bore ``r = a``, and a traction-free outer surface ``sigma_rr(b) = 0``. Stated
    in displacement rather than the more familiar internal-pressure form because there is
    no traction API -- the bore is *driven*, and the pressure is an output (the reaction),
    not an input.

    From the strains ``e_rr = A - B/r^2``, ``e_tt = A + B/r^2`` and the plane-strain
    Hooke's law::

        sigma_rr = 2 (lam + mu) A - 2 mu B / r^2
        sigma_tt = 2 (lam + mu) A + 2 mu B / r^2

    so ``sigma_rr(b) = 0`` fixes ``A = mu B / ((lam + mu) b^2)`` and ``u_r(a) = delta``
    fixes ``B``.
    """

    inner_radius: float
    outer_radius: float
    bore_displacement: float
    mu: float
    lam: float
    A: float
    B: float

    def u_r(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        return self.A * r + self.B / r

    def sigma_rr(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        return 2.0 * (self.lam + self.mu) * self.A - 2.0 * self.mu * self.B / r**2

    def sigma_tt(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        return 2.0 * (self.lam + self.mu) * self.A + 2.0 * self.mu * self.B / r**2

    @property
    def bore_pressure(self) -> float:
        """The internal pressure equivalent to the prescribed bore displacement."""
        return -float(self.sigma_rr(self.inner_radius))


def lame_thick_cylinder_reference(
    *,
    mu: float,
    lam: float,
    inner_radius: float,
    outer_radius: float,
    bore_displacement: float,
) -> LameThickCylinderReference:
    coefficient = mu / ((lam + mu) * outer_radius**2)
    B = bore_displacement * inner_radius / (coefficient * inner_radius**2 + 1.0)
    A = coefficient * B
    return LameThickCylinderReference(
        inner_radius=float(inner_radius),
        outer_radius=float(outer_radius),
        bore_displacement=float(bore_displacement),
        mu=float(mu),
        lam=float(lam),
        A=float(A),
        B=float(B),
    )


@dataclass(frozen=True)
class IndentationReference:
    """One rigid frictionless axisymmetric punch on an elastic half-space (Sneddon 1965).

    Everything a displacement-controlled benchmark needs, together: the imprint the punch
    stamps into the surface (``profile`` and ``contact_radius``, which set the Dirichlet
    data), and the load that imprint transmits (``load``, which the reaction must
    recover). The *exponent* is the discriminating quantity -- flat punch, sphere and
    cone give 1, 3/2 and 2, three distinct signatures of how the contact area grows with
    depth -- and it is far more mesh-robust than the magnitude, which the finite block,
    the quantised contact patch, and the bonded (all-component Dirichlet) approximation
    of a frictionless punch all perturb.

    ``load`` is ``P = prefactor * delta**exponent`` with ``E* = E / (1 - nu^2)``:

    * flat punch, radius a:      ``P = 2 a E* delta``
    * sphere (paraboloid), R:    ``P = (4/3) E* sqrt(R) delta^1.5``, ``a = sqrt(R delta)``
    * cone, semi-angle psi:      ``P = (2/pi) E* tan(psi) delta^2``,
      ``a = (2/pi) delta tan(psi)``
    """

    name: str
    exponent: float
    prefactor: float
    _profile: object
    _contact_radius: object

    def load(self, delta: float) -> float:
        return float(self.prefactor * delta**self.exponent)

    def contact_radius(self, delta: float) -> float:
        return float(self._contact_radius(delta))

    def profile(self, r: np.ndarray) -> np.ndarray:
        """Tip height above its lowest point: the imprint is ``u_z = -(delta - profile)``."""
        return self._profile(np.asarray(r, dtype=np.float64))


def _plane_strain_modulus(mu: float, lam: float) -> float:
    youngs, poisson = lame_to_youngs_poisson(mu, lam)
    return youngs / (1.0 - poisson**2)


def flat_punch_reference(*, mu: float, lam: float, radius: float) -> IndentationReference:
    e_star = _plane_strain_modulus(mu, lam)
    return IndentationReference(
        name="flat_punch",
        exponent=1.0,
        prefactor=2.0 * radius * e_star,
        _profile=lambda r: np.zeros_like(r),
        _contact_radius=lambda delta: radius,
    )


def hertz_sphere_reference(
    *, mu: float, lam: float, sphere_radius: float
) -> IndentationReference:
    e_star = _plane_strain_modulus(mu, lam)
    return IndentationReference(
        name="sphere",
        exponent=1.5,
        prefactor=(4.0 / 3.0) * e_star * np.sqrt(sphere_radius),
        _profile=lambda r: r**2 / (2.0 * sphere_radius),
        _contact_radius=lambda delta: np.sqrt(sphere_radius * delta),
    )


def cone_reference(*, mu: float, lam: float, semi_angle: float) -> IndentationReference:
    """``semi_angle`` is measured from the axis, in radians (a blunt cone is close to
    pi/2), matching how the ``indenter_cone`` asset is specified."""
    e_star = _plane_strain_modulus(mu, lam)
    tangent = np.tan(semi_angle)
    return IndentationReference(
        name="cone",
        exponent=2.0,
        prefactor=(2.0 / np.pi) * e_star * tangent,
        _profile=lambda r: r / tangent,
        _contact_radius=lambda delta: (2.0 / np.pi) * delta * tangent,
    )


def stable_neo_hookean_reference(mu: float, lam: float, f: np.ndarray) -> float:
    """Stable Neo-Hookean energy density, in the plain textbook form (Smith et al. 2018).

    ``Psi = mu/2 (Ic - 3) + lam/2 (J - alpha)^2 - mu/2 log(Ic + 1)``, with the model
    parameters obtained from the physical Lame parameters by the same remapping the solver
    uses, and the rest-state value subtracted so that ``Psi(I) == 0``.

    Written with no attempt to avoid cancellation -- that is the point. In float64 the
    cancellation costs a few digits near ``F = I`` and the comparison still pins the algebra
    to eleven or so; the solver's rearrangement exists for float32, where it matters.
    """
    f = np.asarray(f, dtype=np.float64)
    model_mu = (4.0 / 3.0) * mu
    model_lam = lam + (5.0 / 6.0) * mu
    alpha = 1.0 + 0.75 * model_mu / model_lam

    def raw(matrix: np.ndarray) -> float:
        first_invariant = float(np.sum(matrix * matrix))
        jacobian = float(np.linalg.det(matrix))
        return (
            0.5 * model_mu * (first_invariant - 3.0)
            + 0.5 * model_lam * (jacobian - alpha) ** 2
            - 0.5 * model_mu * np.log(first_invariant + 1.0)
        )

    return float(raw(f) - raw(np.eye(3)))


def linear_elastic_energy_density(mu: float, lam: float, f: np.ndarray) -> float:
    """Small-strain energy density ``mu * eps:eps + lam/2 * tr(eps)^2``.

    The reference the *remapping* has to satisfy. ``solver.materials`` scales the physical
    Lame parameters by 4/3 and 5/6 before use, justified by the claim that the small-strain
    response still matches linear elasticity -- a claim about the physical ``mu`` and ``lam``,
    which is what this consumes.
    """
    f = np.asarray(f, dtype=np.float64)
    strain = 0.5 * (f + f.T) - np.eye(3)
    return float(mu * np.sum(strain * strain) + 0.5 * lam * np.trace(strain) ** 2)


def uniform_scaling_jacobian(scale: float) -> float:
    """``det(s * I)`` for a uniform dilation: the simplest exact statement about J."""
    return float(scale**3)


# ---- stable forms of the other constitutive laws ----------------------------------------
#
# ``solver.constitutive`` gets every law's constants by autodiff of the law in F. The
# references below get them the other way: from each law's partial derivatives in the
# invariants, written out by hand, and with every energy in its plain, cancelling form.
# For f(I1, I2) the small-strain expansion f = p tr(e) + A tr(e^2) + B tr(e)^2 has
#
#     p = 2 f1 + 4 f2,    A = f1,    B = 2 f2 + 2 f11 + 8 f12 + 8 f22
#
# with the partials taken at rest, and the origin constant is f1 at I1 = I2 = 0.


def stable_law_reference(
    mu: float,
    lam: float,
    f: np.ndarray,
    *,
    distortion,
    rest_expansion: tuple[float, float, float],
    origin: float,
) -> float:
    """``s [f - c log((I1 + 1) / 4)] + lam' / 2 [(J - alpha)^2 - (1 - alpha)^2]``.

    ``distortion(i1, i2, f)`` is the law's ``f``; ``rest_expansion`` is its ``(p, A, B)``
    and ``origin`` its ``c`` before clamping at zero.
    """
    f = np.asarray(f, dtype=np.float64)
    p, a, b = rest_expansion
    c = max(float(origin), 0.0)
    p, a, b = p - c / 2.0, a - c / 4.0, b + c / 8.0
    scale = mu / (a + p / 2.0)
    model_lam = lam + scale * (p - 2.0 * b)
    alpha = 1.0 + scale * p / model_lam

    cauchy_green = f.T @ f
    i1 = np.trace(cauchy_green)
    i2 = 0.5 * (i1**2 - np.trace(cauchy_green @ cauchy_green))
    j = np.linalg.det(f)
    return float(
        scale * (distortion(i1, i2, f) - c * np.log((i1 + 1.0) / 4.0))
        + 0.5 * model_lam * ((j - alpha) ** 2 - (1.0 - alpha) ** 2)
    )


def polynomial_reference_terms(coefficients):
    """``(distortion, rest_expansion, origin)`` for ``sum C[p, q] (I1 - 3)^p (I2 - 3)^q``."""
    c = np.array(coefficients, dtype=np.float64)
    c[0, 0] = 0.0
    padded = np.zeros((max(c.shape[0], 3), max(c.shape[1], 3)))
    padded[: c.shape[0], : c.shape[1]] = c

    def distortion(i1, i2, _f):
        return sum(
            c[p, q] * (i1 - 3.0) ** p * (i2 - 3.0) ** q
            for p in range(c.shape[0])
            for q in range(c.shape[1])
        )

    f1, f2 = padded[1, 0], padded[0, 1]
    f11, f12, f22 = 2.0 * padded[2, 0], padded[1, 1], 2.0 * padded[0, 2]
    expansion = (2.0 * f1 + 4.0 * f2, f1, 2.0 * f2 + 2.0 * f11 + 8.0 * f12 + 8.0 * f22)
    origin = sum(
        p * c[p, q] * (-3.0) ** (p - 1) * (-3.0) ** q
        for p in range(1, c.shape[0])
        for q in range(c.shape[1])
    )
    return distortion, expansion, origin


def arruda_boyce_reference_terms(chain_segments: float):
    """The five-term Arruda-Boyce series, ``sum a_i (I1^i - 3^i)``, as printed."""
    n = float(chain_segments)
    series = [0.5, 1.0 / (20.0 * n), 11.0 / (1050.0 * n**2), 19.0 / (7000.0 * n**3), 519.0 / (673750.0 * n**4)]

    def distortion(i1, _i2, _f):
        return sum(a * (i1**i - 3.0**i) for i, a in enumerate(series, start=1))

    f1 = sum(i * a * 3.0 ** (i - 1) for i, a in enumerate(series, start=1))
    f11 = sum(i * (i - 1) * a * 3.0 ** (i - 2) for i, a in enumerate(series, start=1))
    return distortion, (2.0 * f1, f1, 2.0 * f11), series[0]


def gent_reference_terms(limit: float, fraction: float = 0.9):
    """Gent, ``-Jm / 2 log(1 - (I1 - 3) / Jm)``, with its Taylor continuation past the threshold."""
    start = fraction * limit

    def distortion(i1, _i2, _f):
        x = i1 - 3.0
        if x <= start:
            return -0.5 * limit * np.log(1.0 - x / limit)
        slope = 0.5 / (1.0 - start / limit)
        curvature = 0.5 * limit / (limit - start) ** 2
        value = -0.5 * limit * np.log(1.0 - start / limit)
        return value + slope * (x - start) + 0.5 * curvature * (x - start) ** 2

    return distortion, (1.0, 0.5, 1.0 / limit), 0.5 / (1.0 + 3.0 / limit)


def ogden_reference_terms(moduli, exponents, stretch_floor: float = 0.5):
    """Ogden in the singular values of F, each term continued below the stretch floor."""
    moduli = np.asarray(moduli, dtype=np.float64)
    exponents = np.asarray(exponents, dtype=np.float64)
    floor = stretch_floor**2
    half = exponents / 2.0
    slope = half * floor ** (half - 1.0)
    curvature = half * (half - 1.0) * floor ** (half - 2.0)

    def distortion(_i1, _i2, f):
        total = 0.0
        for stretch in np.linalg.svd(f, compute_uv=False):
            squared = stretch**2
            if squared >= floor:
                terms = squared**half - 1.0
            else:
                terms = (
                    floor**half
                    - 1.0
                    + slope * (squared - floor)
                    + 0.5 * curvature * (squared - floor) ** 2
                )
            total += np.sum(moduli / exponents * terms)
        return total

    expansion = (np.sum(moduli), 0.5 * np.sum(moduli * (exponents - 1.0)), 0.0)
    origin = np.sum(moduli / exponents * (slope - curvature * floor))
    return distortion, expansion, origin


def stable_st_venant_kirchhoff_reference(mu: float, lam: float, f: np.ndarray) -> float:
    """``mu tr(E^2) + lam / 2 (J - 1)^2``: the stable construction applied to StVK."""
    f = np.asarray(f, dtype=np.float64)
    green = 0.5 * (f.T @ f - np.eye(3))
    return float(mu * np.sum(green * green) + 0.5 * lam * (np.linalg.det(f) - 1.0) ** 2)
