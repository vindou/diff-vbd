"""Contact of surface samples with analytic colliders (P2 of the research programme): the ``newton_mk`` model on samples.

Each surface sample s (``surface.SurfaceSamples``) carries an area weight w_s and moves as x_s = X_s + sum_k B_sk u_k.
The contact potential is the area integral of ``newton_mk``'s cubic penalty, by sample quadrature:

    E_c = kappa_area * sum_s w_s sum_c max(d_hat - d_c(x_s), 0)^3,

with d_c the collider's signed distance (the package's plane and sphere colliders, ``contact.colliders``). The friction
potential is the package's lagged smooth Coulomb friction: the normal force 3 kappa_area w_s (d_hat - d)^2, the
normal and the tangent basis are all frozen at the step's start position. The slip is measured from there, with the
same ``f0`` and the same ``eps_v`` (``contact.friction``).

The per-sample Hessian (3x3 in x_s) is clamped to PSD. A step is made feasible on the constraint points: no point may
come within ``separation`` of a collider along the linear update. This is the analogue of ``newton_mk``'s truncation
(gap fraction 0.99).
- The constraint points are the samples, plus optional ``guards`` (``surface.guard_points``): the corners of every
  sub-box that may hold material.
- For a convex allowed region (a plane's half-space, the inside of a container sphere), the guards certify the whole
  body over the whole linear step, by the trilinear hull property.
- The samples alone guarantee nothing between them: at a sharp corner they sit a chamfer's width inside it (measured
  in iteration 158). The dense audit (``audit``) measures this.
- For a ball obstacle (non-convex allowed region) no point set certifies; that is P4.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.contact.colliders import collider_normal, collider_signed_distance
from diff_vbd.solver.contact.friction import smooth_friction_f0, tangent_basis
from diff_vbd.solver.implicit.surface import SurfaceSamples


@dataclasses.dataclass(frozen=True)
class Colliders:
    """Analytic colliders in the package's layout: kind 0 = plane (normal . x = offset), 1 = sphere."""

    kind: np.ndarray
    normal: np.ndarray
    offset: np.ndarray
    center: np.ndarray
    radius: np.ndarray
    outside: np.ndarray

    @staticmethod
    def make(specs) -> "Colliders":
        rows = []
        for s in specs:
            if s["kind"] == "plane":
                n = np.asarray(s["normal"], dtype=np.float64)
                rows.append((0, n / np.linalg.norm(n), float(s.get("offset", 0.0)), np.zeros(3), 0.0, True))
            elif s["kind"] == "sphere":
                rows.append((1, np.array([0.0, 0.0, 1.0]), 0.0, np.asarray(s["center"], dtype=np.float64),
                             float(s["radius"]), bool(s.get("outside", True))))
            else:
                raise ValueError(f"unknown collider kind {s['kind']!r}")
        kind, normal, offset, center, radius, outside = zip(*rows)
        return Colliders(np.array(kind, dtype=np.int32), np.stack(normal), np.array(offset), np.stack(center),
                         np.array(radius), np.array(outside))

    def arrays(self):
        return tuple(jnp.asarray(a) for a in (self.kind, self.normal, self.offset, self.center, self.radius,
                                              self.outside))


def signed_distances(colliders, x):
    """``(S, C)`` signed distances of points ``x`` (S, 3) to every collider."""
    kind, normal, offset, center, radius, outside = colliders

    def one_point(p):
        return jax.vmap(lambda k, n, o, c, r, out: collider_signed_distance(p, k, n, o, c, r, out))(
            kind, normal, offset, center, radius, outside)

    return jax.vmap(one_point)(x)


@dataclasses.dataclass(frozen=True)
class SurfaceContact:
    samples: SurfaceSamples
    colliders: Colliders
    d_hat: float
    kappa_area: float  #: stiffness per unit area: E_c = kappa_area * integral of max(d_hat - d, 0)^3
    guards: SurfaceSamples | None = None  #: extra constraint points with no energy (``surface.guard_points``)
    friction: float = 0.0
    eps_v: float = 1e-3  #: friction velocity scale; the slip scale is eps_v * dt
    separation: float = 0.0  #: the feasible-step rule keeps every sample at least this far from every collider
    gap_fraction: float = 0.99  #: fraction of the per-sample time of impact a step may take

    def device(self):
        s = self.samples
        return dict(nodes=jnp.asarray(s.nodes), basis=jnp.asarray(s.basis), weight=jnp.asarray(s.weight),
                    points=jnp.asarray(s.points), colliders=self.colliders.arrays())

    def constraint_points(self):
        """``(points, nodes, basis)`` of the feasibility set: the samples, then the guards."""
        s, g = self.samples, self.guards
        if g is None:
            return s.points, s.nodes, s.basis
        return (np.concatenate([s.points, g.points]), np.concatenate([s.nodes, g.nodes]),
                np.concatenate([s.basis, g.basis]))


def sample_positions(dev, u):
    return dev["points"] + jnp.einsum("sk,ski->si", dev["basis"], u[dev["nodes"]])


def sample_values(dev, v):
    return jnp.einsum("sk,ski->si", dev["basis"], v[dev["nodes"]])


def scatter_samples(dev, values, num_nodes):
    """Sum per-sample vectors ``(S, 3)`` into nodes through the basis: J^T values."""
    per = dev["basis"][..., None] * values[:, None, :]
    return jax.ops.segment_sum(per.reshape(-1, 3), dev["nodes"].reshape(-1), num_segments=num_nodes)


def make_functions(contact: SurfaceContact, dt):
    """Per-sample energy (of x, lagged x_prev), its projected 3x3 Hessian and the feasible step, all jittable."""
    d_hat, kappa, mu = contact.d_hat, contact.kappa_area, contact.friction
    eps_v_h = contact.eps_v * (1.0 if dt is None else dt)
    use_friction = mu > 0.0 and dt is not None

    def sample_energy(x, x_prev, w, colliders):
        kind, normal, offset, center, radius, outside = colliders

        def one(k, n, o, c, r, out):
            gap = collider_signed_distance(x, k, n, o, c, r, out)
            depth = jnp.maximum(d_hat - gap, 0.0)
            e = kappa * w * depth**3
            if use_friction:
                gap_prev = collider_signed_distance(x_prev, k, n, o, c, r, out)
                force = jax.lax.stop_gradient(3.0 * kappa * w * jnp.maximum(d_hat - gap_prev, 0.0) ** 2)
                basis = jax.lax.stop_gradient(tangent_basis(collider_normal(x_prev, k, n, c, out)))
                slip_vector = basis.T @ (x - x_prev)
                slip = jnp.sqrt(jnp.dot(slip_vector, slip_vector) + 1e-24)
                e = e + jnp.where(gap_prev < d_hat, mu * force * smooth_friction_f0(slip, eps_v_h), 0.0)
            return e

        return jnp.sum(jax.vmap(one)(kind, normal, offset, center, radius, outside))

    def energy(dev, x, x_prev):
        return jnp.sum(jax.vmap(sample_energy, in_axes=(0, 0, 0, None))(x, x_prev, dev["weight"], dev["colliders"]))

    def hessians(dev, x, x_prev):
        h = jax.vmap(jax.hessian(sample_energy), in_axes=(0, 0, 0, None))(x, x_prev, dev["weight"], dev["colliders"])
        h = 0.5 * (h + jnp.swapaxes(h, -1, -2))
        values, vectors = jnp.linalg.eigh(h)
        return jnp.einsum("sij,sj,skj->sik", vectors, jnp.maximum(values, 0.0), vectors)

    def max_step(dev, x, dx, exclude):
        """Largest alpha in [0, 1] keeping every sample >= separation from every collider, times gap_fraction.

        Exact along the line for both kinds: planes by the linear gap, spheres by the quadratic |p + alpha dx| = rho
        (p = x - centre; rho = radius - separation inside a container, radius + separation outside a ball). A
        Lipschitz bound (d - s) / |dx| would also count tangential motion and lock samples sliding along a wall.
        """
        kind, normal, _, center, radius, outside = dev["colliders"]
        d = signed_distances(dev["colliders"], x)  # (S, C)
        room = jnp.maximum(d - contact.separation, 0.0)
        approach = -(dx @ normal.T)  # (S, C): rate of gap decrease for planes
        alpha_plane = jnp.where(approach > 0, room / jnp.where(approach > 0, approach, 1.0), jnp.inf)
        p = x[:, None, :] - center[None]  # (S, C, 3)
        a = jnp.sum(dx * dx, axis=1)[:, None]
        b = jnp.einsum("sci,si->sc", p, dx)
        rho = jnp.where(outside, radius + contact.separation, jnp.maximum(radius - contact.separation, 0.0))[None]
        c = jnp.sum(p * p, axis=-1) - rho**2  # < 0 inside a container's allowed ball, > 0 outside a ball
        disc = b * b - a * c
        safe_a = jnp.where(a > 0, a, 1.0)
        root = jnp.sqrt(jnp.maximum(disc, 0.0))
        # container (outside false): the allowed set is |p| <= rho; leave it at the larger root (c <= 0 gives one >= 0)
        alpha_in = jnp.where(a > 0, jnp.maximum((-b + root) / safe_a, 0.0), jnp.inf)
        # at (or within rounding past) the boundary: blocked only when moving outward
        alpha_in = jnp.where((c >= 0) & (b >= 0), 0.0, alpha_in)
        # ball (outside true): allowed |p| >= rho; hit at the smaller root when approaching and the line meets it
        alpha_out = jnp.where((a > 0) & (b < 0) & (disc >= 0), (-b - root) / safe_a, jnp.inf)
        alpha_out = jnp.where(c <= 0, jnp.where(b < 0, 0.0, jnp.inf), jnp.maximum(alpha_out, 0.0))
        alpha_sphere = jnp.where(outside[None], alpha_out, alpha_in)
        alpha = jnp.where(kind[None, :] == 0, alpha_plane, alpha_sphere)
        # Active constraints (``exclude``) move only tangentially (projected direction): a plane's gap is unchanged,
        # and a chord inside a container stays inside. A ball's surface is convex toward the sample, so a ball's
        # active entries are kept in the test.
        alpha = jnp.where(exclude & ~((kind[None, :] == 1) & outside[None, :]), jnp.inf, alpha)
        return jnp.minimum(1.0, contact.gap_fraction * jnp.min(alpha))

    return energy, hessians, max_step


def constraint_data(dev, x):
    """Signed distances ``(S, C)`` and unit normals into free space ``(S, C, 3)`` of points ``x`` (S, 3)."""
    kind, normal, offset, center, radius, outside = dev["colliders"]
    gaps = signed_distances(dev["colliders"], x)

    def one_point(p):
        return jax.vmap(lambda k, n, c, out: collider_normal(p, k, n, c, out))(kind, normal, center, outside)

    return gaps, jax.vmap(one_point)(x)


def audit(contact: SurfaceContact, dense: SurfaceSamples, u) -> dict:
    """Dense penetration audit: evaluate many more samples than the solver uses, count those inside a collider."""
    dev = dict(nodes=jnp.asarray(dense.nodes), basis=jnp.asarray(dense.basis), points=jnp.asarray(dense.points))
    x = sample_positions(dev, jnp.asarray(u))
    d = np.asarray(signed_distances(contact.colliders.arrays(), x))
    return dict(samples=int(dense.count), penetrating=int((d < 0).sum()), min_gap=float(d.min()))
