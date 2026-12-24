"""Energy descent and convergence of the solver's accepted updates, checked apart from feasibility.

DAT and the travel cap keep a pair that no detection saw from touching. They do not keep it out of
the contact energy's range: a pair further apart than the query radius at a pass's start may end the
update closer than ``d_hat``, and the energy that pass's line search compared held no term for it.
So an update can be intersection-free without lowering the step's energy, and the three properties
are measured separately:

- feasibility: ``collision.audit_swept`` (the auditor);
- descent: ``energies`` evaluates the step's incremental potential at both ends of an update with
  one complete pair set, and at the end with the pair set of the update's start within the solver's
  radius, which is what the line search could see;
- convergence: ``residuals`` measures the gradient at a step's final state with a complete pair set,
  to compare with the residual and threshold the kernel reported.

A pair set is complete for a position when it holds every pair whose term can be non-zero there:
the pairs within ``d_hat`` at the position (the contact energy) and the pairs within ``d_hat`` at the
step's start (lagged friction acts through the normal force a pair had there, however far apart the
pair is now). The complete set of an update is the union over its two ends and the step's start.

``activation_entries`` counts, with the auditor's own distance code, the pairs within ``d_hat`` at an
update's end and those among them that were beyond the solver's radius at its start.

The energy and gradient are the package's plain-JAX ones (``potential.variational_energy``,
``frame``) with the package's host (NumPy) pair detection: they share no code with the CUDA kernel,
but they are the same definition of the energy, which is the point of the comparison.
"""

import numpy as np

from benchmarks.siggraph2027.audit import collision


def activation_entries(before, after, mesh, d_hat: float, radius: float) -> dict:
    """Pairs within ``d_hat`` at ``after``, and those of them further apart than ``radius`` at ``before``."""
    def distances(positions, vt_pairs, ee_pairs):
        tri, edge = positions[mesh.triangles], positions[mesh.edges]
        vertex = positions[mesh.vertices]
        vi, vj = vt_pairs
        ei, ej = ee_pairs
        return (collision.point_triangle_distance(vertex[vi], tri[vj, 0], tri[vj, 1], tri[vj, 2]),
                collision.segment_segment_distance(edge[ei, 0], edge[ei, 1], edge[ej, 0], edge[ej, 1]))

    tri, edge = after[mesh.triangles], after[mesh.edges]
    tri_centre, tri_radius = collision._bounds(tri)
    edge_centre, edge_radius = collision._bounds(edge)
    vertex = after[mesh.vertices]
    vi, vj = collision._pairs_within(vertex, np.zeros(len(vertex)), tri_centre, tri_radius, d_hat)
    keep = ~(mesh.vertices[vi][:, None] == mesh.triangles[vj]).any(axis=1)
    vi, vj = vi[keep], vj[keep]
    ei, ej = collision._pairs_within(edge_centre, edge_radius, edge_centre, edge_radius, d_hat, same=True)
    keep = ~(mesh.edges[ei][:, :, None] == mesh.edges[ej][:, None, :]).any(axis=(1, 2))
    ei, ej = ei[keep], ej[keep]
    vt_after, ee_after = distances(after, (vi, vj), (ei, ej))
    vt_before, ee_before = distances(before, (vi, vj), (ei, ej))
    end = np.concatenate([vt_after, ee_after])
    start = np.concatenate([vt_before, ee_before])
    active = end < d_hat
    unseen = active & (start > radius)
    return dict(active_pairs=int(active.sum()), entered_unseen=int(unseen.sum()),
                entered_from_outside_dhat=int((active & (start >= d_hat)).sum()),
                unseen_minimum_distance=float(end[unseen].min()) if unseen.any() else None)


class Evaluator:
    """The step's incremental potential and its gradient with host-detected pair sets."""

    def __init__(self, problem, options, capacity: int = 262144):
        import jax

        from diff_vbd.solver.newton_mk import frame, reference
        from diff_vbd.solver.newton_mk.solver import SEPARATION_FRACTION
        from diff_vbd.solver.newton_mk.stepping import objective_gradient
        from diff_vbd.solver.potential import variational_energy

        self.problem, self.capacity, self.detect = problem, capacity, reference.detect_on_host
        self.d_hat = float(problem.contact.params.d_hat)
        self.energy = variational_energy
        relaxation, separation = options.gap_fraction, SEPARATION_FRACTION * self.d_hat
        near, probe = options.near_separations, options.probe_separations

        @jax.jit
        def residual(detected, position, target, start, radius):
            gradient = objective_gradient(detected, position, target, start)
            gradient = jax.numpy.where(detected.boundary_conditions.dirichlet_component_mask, 0.0, gradient)
            contact = frame.contact_frame(detected, position, gradient, radius, relaxation, separation,
                                          near_separations=near, probe_separations=probe)
            return jax.numpy.sqrt(jax.numpy.mean(gradient * gradient)), frame.free_rms(gradient, contact)

        self._residual = residual

    def pairs(self, queries):
        """The problem with the union of the pairs within ``radius`` of ``positions`` over ``queries``."""
        import dataclasses

        import jax.numpy as jnp

        from diff_vbd.model import ContactState

        found = []
        for positions, radius in queries:
            state = self.detect(self.problem, positions, radius, self.capacity).contact.state
            valid = np.asarray(state.pair_valid)
            if int(valid.sum()) >= self.capacity:
                raise RuntimeError(f"properties: host detection filled its buffer ({int(valid.sum())} pairs)")
            found.append(np.concatenate([np.asarray(state.pair_type)[valid, None], np.asarray(state.pair_vertices)[valid]], axis=1))
        rows = np.unique(np.concatenate(found, axis=0), axis=0)
        if len(rows) > self.capacity:
            raise RuntimeError(f"properties: the union of pair sets ({len(rows)}) exceeds the buffer")
        vertices = np.zeros((self.capacity, 4), dtype=np.int32)
        kinds = np.zeros((self.capacity,), dtype=np.int32)
        valid = np.zeros((self.capacity,), dtype=bool)
        vertices[:len(rows)], kinds[:len(rows)], valid[:len(rows)] = rows[:, 1:], rows[:, 0], True
        old = self.problem.contact.state
        state = ContactState(pair_vertices=jnp.asarray(vertices), pair_type=jnp.asarray(kinds), pair_valid=jnp.asarray(valid),
                             incident_contacts=jnp.zeros_like(old.incident_contacts),
                             incident_contact_mask=jnp.zeros_like(old.incident_contact_mask))
        radius = max(radius for _, radius in queries)
        ccd = dataclasses.replace(self.problem.contact.ccd,
                                  detection_band=jnp.asarray(radius, dtype=self.problem.contact.ccd.slack.dtype))
        contact = dataclasses.replace(self.problem.contact, state=state, ccd=ccd)
        return dataclasses.replace(self.problem, contact=contact), len(rows)

    def energies(self, before, after, target, start, radius) -> dict:
        """Energies of one update. ``radius``: the solver's query radius in that step."""
        complete, count = self.pairs([(before, self.d_hat), (after, self.d_hat), (start, self.d_hat)])
        seen, _ = self.pairs([(before, radius)])
        e0 = float(self.energy(complete, before, target, start))
        e1 = float(self.energy(complete, after, target, start))
        e1_seen = float(self.energy(seen, after, target, start))
        return dict(energy_before=e0, energy_after=e1, energy_after_seen=e1_seen, complete_pairs=count)

    def residuals(self, position, target, start, radius) -> dict:
        """The reference residual at a step's end with a complete pair set, and with the pair set a
        detection at the solver's radius gives there (what the kernel's last stop test held)."""
        complete, count = self.pairs([(position, max(radius, self.d_hat)), (start, self.d_hat)])
        gradient_rms, free = self._residual(complete, position, target, start, radius)
        local, _ = self.pairs([(position, radius)])
        _, free_local = self._residual(local, position, target, start, radius)
        return dict(reference_gradient_rms=float(gradient_rms), reference_free_residual=float(free),
                    reference_free_residual_local_pairs=float(free_local), reference_pairs=count)
