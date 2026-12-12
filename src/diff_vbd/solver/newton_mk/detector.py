"""Mesh-pair detection on the GPU (detect.cu), with the overflow and intersection checks."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.model import ContactState
from diff_vbd.solver.newton_mk.kernels import detect_pairs
from diff_vbd.solver.newton_mk.stepping import tracks_pairs


class PairOverflow(ValueError):
    """More contact pairs were found than the pair buffer holds (``pair_capacity``)."""

    def __init__(self, found: int, capacity: int, detail: str = ""):
        super().__init__(f"{found} contact pairs exceed the GPU detector's capacity {capacity}{detail}")
        self.found, self.capacity = found, capacity


class GpuDetector:
    """Detects the mesh pairs within a radius of the surface and writes them into the problem."""

    def __init__(self, problem, capacity: int | None = None):
        self.tracks_pairs = tracks_pairs(problem)
        self.d_hat = float(problem.contact.params.d_hat)
        triangles, edges = problem.contact.surface_triangles, problem.contact.surface_edges
        triangles = np.asarray(triangles, np.int32).reshape(-1, 3)
        edges = np.asarray(edges, np.int32).reshape(-1, 2)
        self.capacity = int(capacity or problem.contact.state.pair_vertices.shape[0])
        #: The largest ``found`` seen since the caller last reset it.
        self.last_found = 0
        tris, edgs = jnp.asarray(triangles), jnp.asarray(edges)
        verts = jnp.asarray(np.unique(triangles).astype(np.int32))
        # The megakernel reads the surface itself.
        self.verts, self.triangles, self.edges = verts, tris, edgs
        cap = self.capacity
        self._detect = jax.jit(lambda x, radius: detect_pairs(x, verts, tris, edgs, radius, cap))

    def on_device(self, problem, anchor, radius):
        """``(problem with fresh pairs, found, min_sq)`` with no host read: traceable inside a jit.

        The caller checks ``found <= capacity`` and the intersection floor once per step
        (``check``) instead of after every detection.
        """
        if not self.tracks_pairs:
            zero = jnp.zeros((), jnp.int32)
            return problem, zero, jnp.asarray(jnp.inf, jnp.float64)
        pair_vertices, pair_type, pair_valid, found, min_sq = self._detect(anchor, jnp.asarray(radius, jnp.float64))
        return self._with_pairs(problem, radius, pair_vertices, pair_type, pair_valid), found, min_sq

    def check(self, found, min_sq, *, reject_intersections: bool = True, where: str = ""):
        """The overflow and already-intersecting checks on the step's worst ``found`` and ``min_sq``."""
        found, min_sq = jax.device_get((found, min_sq))
        found = int(found)
        self.last_found = max(self.last_found, found)
        if found > self.capacity:
            raise PairOverflow(found, self.capacity)
        floor = 1.0e-6 * self.d_hat
        if reject_intersections and found and float(min_sq) <= floor * floor:
            raise ValueError(
                f"a contact pair is already intersecting{where} (distance {float(np.sqrt(min_sq)):g}, floor {floor:g})"
            )

    def _with_pairs(self, problem, radius, pair_vertices, pair_type, pair_valid):
        state = problem.contact.state
        contact_state = ContactState(
            pair_vertices=pair_vertices,
            pair_type=pair_type,
            pair_valid=pair_valid,
            incident_contacts=jnp.zeros_like(state.incident_contacts),
            incident_contact_mask=jnp.zeros_like(state.incident_contact_mask),
        )
        ccd = dataclasses.replace(
            problem.contact.ccd, detection_band=jnp.asarray(radius, dtype=problem.contact.ccd.slack.dtype)
        )
        return dataclasses.replace(problem, contact=dataclasses.replace(problem.contact, state=contact_state, ccd=ccd))

    def __call__(self, problem, anchor, radius, *, reject_intersections: bool = True):
        if not self.tracks_pairs:
            return problem
        pair_vertices, pair_type, pair_valid, found, min_sq = self._detect(anchor, jnp.asarray(radius, jnp.float64))
        self.check(found, min_sq, reject_intersections=reject_intersections, where=" at the start of the step")
        return self._with_pairs(problem, radius, pair_vertices, pair_type, pair_valid)
