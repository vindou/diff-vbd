"""An independent collision auditor (``final.md`` §3.1).

It shares nothing with the solver: no candidate list, no detection code, no distance routine, no
surface extraction. NumPy and SciPy's k-d tree on the CPU, float64, with exact rational arithmetic
where a sign is in doubt. Inputs are vertex positions and the tets of a canonical scene.

Static audit of one configuration (``audit_static``):

- **intersections**: surface edges that pass through surface triangles they share no vertex with
  (self-intersections and inter-body intersections alike). Orientation signs are evaluated in
  float64 and, where any of them is within rounding of zero, again exactly (``fractions.Fraction``).
  An edge that only touches a triangle counts.
- **minimum separation**: the smallest distance over vertex-triangle and edge-edge pairs that share
  no vertex, split into pairs of different bodies and pairs within one body, searched out to
  ``radius``.
- **colliders**: the deepest penetration of the analytic colliders.
- **inversions**: tets with det F <= 0, and the smallest det F.

Swept audit of one straight move x0 -> x1 (``audit_swept``), for accepted Newton updates: every
vertex-triangle and edge-edge pair whose swept bounds come within ``radius`` is advanced through
the move by conservative advancement. The distance between two primitives in straight-line motion
changes by at most L dt, with L the largest displacement of a vertex of one relative to a vertex of
the other, so from a distance d no contact can happen before d / L; the audit steps by half of
that, which certifies a lower bound of d / 2 on every interval. The number of steps grows as
L / (smallest gap): a long tangential slide past a thin gap is slow, not wrong. A pair that reaches ``contact_tolerance`` is a contact, with
its time; a pair that exhausts the iteration cap is reported as uncertified, never passed silently.

The broad phase is a k-d tree over primitive centres with per-primitive bounding radii, which
returns a superset of the pairs within the radius. ``exhaustive=True`` takes every pair instead,
for small adversarial cases and for checking the broad phase itself.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from benchmarks.siggraph2027.scene import surface, tet_jacobians

# ---------------------------------------------------------------------------------------------
# Narrow phase: distances. Every routine is vectorised over rows.


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def point_segment_distance(p, a, b):
    ab = b - a
    length = _dot(ab, ab)
    t = np.where(length > 0.0, _dot(p - a, ab) / np.where(length > 0.0, length, 1.0), 0.0)
    closest = a + np.clip(t, 0.0, 1.0)[:, None] * ab
    return np.linalg.norm(p - closest, axis=1)


def point_triangle_distance(p, a, b, c):
    """The smaller of the distance to the three sides and, where the projection falls inside, to the plane."""
    best = np.minimum(point_segment_distance(p, a, b), np.minimum(point_segment_distance(p, b, c), point_segment_distance(p, c, a)))
    ab, ac, ap = b - a, c - a, p - a
    normal = np.cross(ab, ac)
    area = _dot(normal, normal)
    ok = area > 0.0
    safe = np.where(ok, area, 1.0)
    # Barycentric coordinates of the projection of p.
    v = _dot(np.cross(ap, ac), normal) / safe
    w = _dot(np.cross(ab, ap), normal) / safe
    inside = ok & (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)
    plane = np.abs(_dot(ap, normal)) / np.sqrt(safe)
    return np.where(inside, np.minimum(best, plane), best)


def segment_segment_distance(p, q, r, s):
    """The smaller of the four endpoint-segment distances and, where both closest points are interior, the line distance."""
    best = np.minimum(np.minimum(point_segment_distance(p, r, s), point_segment_distance(q, r, s)),
                      np.minimum(point_segment_distance(r, p, q), point_segment_distance(s, p, q)))
    u, v, w = q - p, s - r, p - r
    a, b, c, d, e = _dot(u, u), _dot(u, v), _dot(v, v), _dot(u, w), _dot(v, w)
    denominator = a * c - b * b
    ok = denominator > 1e-14 * a * c  # not parallel
    safe = np.where(ok, denominator, 1.0)
    sc, tc = (b * e - c * d) / safe, (a * e - b * d) / safe
    interior = ok & (sc > 0.0) & (sc < 1.0) & (tc > 0.0) & (tc < 1.0)
    line = np.linalg.norm(w + sc[:, None] * u - tc[:, None] * v, axis=1)
    return np.where(interior, np.minimum(best, line), best)


# ---------------------------------------------------------------------------------------------
# Narrow phase: does a segment pass through a triangle? Exact where float64 is in doubt.


def _orient(a, b, c, d):
    """Six times the signed volume of (a, b, c, d), with a bound on its rounding error."""
    x, y, z = b - a, c - a, d - a
    value = _dot(x, np.cross(y, z))
    scale = np.abs(x).max(axis=1) * np.abs(y).max(axis=1) * np.abs(z).max(axis=1)
    return value, 64.0 * np.finfo(np.float64).eps * scale


def _orient_exact(a, b, c, d) -> int:
    ax, ay, az = (Fraction(float(v)) for v in a)
    x, y, z = ([Fraction(float(v)) - o for v, o in zip(point, (ax, ay, az))] for point in (b, c, d))
    value = (x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0]) + x[2] * (y[0] * z[1] - y[1] * z[0]))
    return (value > 0) - (value < 0)


def segment_triangle_intersects(p, q, a, b, c):
    """Per row: does segment pq meet triangle abc (touching included)? Returns (hits, rows decided exactly).

    A segment in the triangle's plane is not decided here (both endpoints have orientation zero);
    such a pair is at distance zero and the separation audit reports it.
    """
    count = len(p)
    signs = np.zeros((5, count), dtype=np.int8)
    doubtful = np.zeros(count, dtype=bool)
    groups = ((a, b, c, p), (a, b, c, q), (p, q, a, b), (p, q, b, c), (p, q, c, a))
    for index, group in enumerate(groups):
        value, bound = _orient(*group)
        signs[index] = np.sign(value).astype(np.int8)
        doubtful |= np.abs(value) <= bound
    for row in np.flatnonzero(doubtful):
        for index, group in enumerate(groups):
            signs[index, row] = _orient_exact(*(points[row] for points in group))
    sp, sq, s1, s2, s3 = signs
    straddles = (sp * sq <= 0) & ~((sp == 0) & (sq == 0))
    through = ~(((s1 > 0) | (s2 > 0) | (s3 > 0)) & ((s1 < 0) | (s2 < 0) | (s3 < 0)))
    return straddles & through, doubtful


# ---------------------------------------------------------------------------------------------
# Broad phase.


def _pairs_within(centres_a, radii_a, centres_b, radii_b, reach, same=False, exhaustive=False, chunk=2_000_000):
    """Index pairs (i, j) whose bounding spheres come within ``reach``. A superset is fine; nothing may be missed."""
    if len(centres_a) == 0 or len(centres_b) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if exhaustive:
        i, j = np.meshgrid(np.arange(len(centres_a)), np.arange(len(centres_b)), indexing="ij")
        i, j = i.ravel(), j.ravel()
    else:
        limit = reach + float(radii_a.max()) + float(radii_b.max())
        tree_b = cKDTree(centres_b)
        found = cKDTree(centres_a).sparse_distance_matrix(tree_b, limit, output_type="coo_matrix")
        i, j = found.row.astype(np.int64), found.col.astype(np.int64)
        # A sparse matrix may not keep a pair at distance exactly zero: add coincident centres, then drop repeats.
        near, _ = tree_b.query(centres_a, k=1)
        zero = np.flatnonzero(near == 0.0)
        if len(zero):
            extra = tree_b.query_ball_point(centres_a[zero], 0.0)
            i = np.concatenate([i, np.repeat(zero, [len(e) for e in extra])])
            j = np.concatenate([j, np.concatenate([np.asarray(e, dtype=np.int64) for e in extra])])
            code = np.unique(i * len(centres_b) + j)
            i, j = code // len(centres_b), code % len(centres_b)
    if same:
        keep = i < j
        i, j = i[keep], j[keep]
    keep = np.zeros(len(i), dtype=bool)
    for start in range(0, len(i), chunk):
        part = slice(start, start + chunk)
        gap = np.linalg.norm(centres_a[i[part]] - centres_b[j[part]], axis=1) - radii_a[i[part]] - radii_b[j[part]]
        keep[part] = gap <= reach
    return i[keep], j[keep]


def _bounds(points):
    """Centre and radius of a sphere around each primitive; ``points`` is (N, k, 3)."""
    centre = 0.5 * (points.min(axis=1) + points.max(axis=1))
    return centre, np.linalg.norm(points - centre[:, None], axis=2).max(axis=1)


class Surface:
    """The boundary of a tet mesh, derived here from the tets (not taken from the solver)."""

    def __init__(self, tets):
        tets = np.asarray(tets, dtype=np.int64)
        self.triangles, self.edges = (array.astype(np.int64) for array in surface(tets))
        self.vertices = np.unique(self.triangles)
        count = int(tets.max()) + 1
        rows = np.concatenate([tets[:, i] for i in range(4) for _ in range(3)])
        cols = np.concatenate([tets[:, j] for i in range(4) for j in range(4) if j != i])
        graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(count, count))
        self.body_count, self.body = connected_components(graph, directed=False)


# ---------------------------------------------------------------------------------------------
# Static audit.


def collider_penetration(positions, colliders):
    """Deepest penetration of each analytic collider (positive: inside the forbidden side), over the vertices given.

    Exact for a plane and for the inside of a sphere (the allowed region is convex, so a mesh whose
    vertices are inside is inside). For the outside of a sphere the triangles are checked too.
    """
    out = []
    for collider in colliders:
        if collider["kind"] == "plane":
            normal = np.asarray(collider["normal"], dtype=float)
            signed = positions @ (normal / np.linalg.norm(normal)) - float(collider["offset"])
        elif collider["kind"] == "sphere" and not collider.get("outside", True):
            signed = float(collider["radius"]) - np.linalg.norm(positions - np.asarray(collider["center"], dtype=float), axis=1)
        elif collider["kind"] == "sphere":
            signed = np.linalg.norm(positions - np.asarray(collider["center"], dtype=float), axis=1) - float(collider["radius"])
        else:
            raise NotImplementedError(f"collider {collider}")
        out.append(dict(collider=dict(collider), minimum_signed_distance=float(signed.min()), penetrating_vertices=int((signed < 0.0).sum())))
    return out


def audit_static(positions, tets, rest_positions=None, colliders=(), radius=None, exhaustive=False, surface_data=None) -> dict:
    positions = np.asarray(positions, dtype=np.float64)
    mesh = surface_data or Surface(tets)
    tri, edge = positions[mesh.triangles], positions[mesh.edges]
    tri_centre, tri_radius = _bounds(tri)
    edge_centre, edge_radius = _bounds(edge)
    if radius is None:
        radius = 2.0 * float(np.median(2.0 * edge_radius))  # two typical edge lengths

    # Edges through triangles.
    i, j = _pairs_within(edge_centre, edge_radius, tri_centre, tri_radius, 0.0, exhaustive=exhaustive)
    shared = (mesh.edges[i][:, :, None] == mesh.triangles[j][:, None, :]).any(axis=(1, 2))
    i, j = i[~shared], j[~shared]
    hits, doubtful = segment_triangle_intersects(edge[i, 0], edge[i, 1], tri[j, 0], tri[j, 1], tri[j, 2])
    hit_pairs = np.stack([i[hits], j[hits]], axis=1)
    inter = mesh.body[mesh.edges[hit_pairs[:, 0], 0]] != mesh.body[mesh.triangles[hit_pairs[:, 1], 0]]

    # Minimum separation: vertex-triangle and edge-edge pairs sharing no vertex.
    vertex = positions[mesh.vertices]
    vi, vj = _pairs_within(vertex, np.zeros(len(vertex)), tri_centre, tri_radius, radius, exhaustive=exhaustive)
    keep = ~(mesh.vertices[vi][:, None] == mesh.triangles[vj]).any(axis=1)
    vi, vj = vi[keep], vj[keep]
    vt = point_triangle_distance(vertex[vi], tri[vj, 0], tri[vj, 1], tri[vj, 2])
    vt_inter = mesh.body[mesh.vertices[vi]] != mesh.body[mesh.triangles[vj, 0]]
    ei, ej = _pairs_within(edge_centre, edge_radius, edge_centre, edge_radius, radius, same=True, exhaustive=exhaustive)
    keep = ~(mesh.edges[ei][:, :, None] == mesh.edges[ej][:, None, :]).any(axis=(1, 2))
    ei, ej = ei[keep], ej[keep]
    ee = segment_segment_distance(edge[ei, 0], edge[ei, 1], edge[ej, 0], edge[ej, 1])
    ee_inter = mesh.body[mesh.edges[ei, 0]] != mesh.body[mesh.edges[ej, 0]]

    def smallest(values, mask):
        values = values[mask & (values <= radius)]
        return float(values.min()) if len(values) else None

    out = dict(
        bodies=int(mesh.body_count), surface_triangles=int(len(mesh.triangles)), surface_edges=int(len(mesh.edges)),
        search_radius=float(radius), exhaustive=bool(exhaustive),
        edge_triangle_candidates=int(len(i)), exact_predicate_rows=int(doubtful.sum()),
        intersections=int(hits.sum()), intersections_inter_body=int(inter.sum()), intersections_self=int((~inter).sum()),
        intersecting_pairs=hit_pairs[:20].tolist(),
        vertex_triangle_pairs=int(len(vi)), edge_edge_pairs=int(len(ei)),
        # None: no pair of that kind within the search radius.
        minimum_separation_inter_body=_min(smallest(vt, vt_inter), smallest(ee, ee_inter)),
        minimum_separation_self=_min(smallest(vt, ~vt_inter), smallest(ee, ~ee_inter)),
        colliders=collider_penetration(positions, colliders),
    )
    if rest_positions is not None:
        jacobians = tet_jacobians(rest_positions, np.asarray(tets, dtype=np.int64), positions)
        out.update(minimum_jacobian=float(jacobians.min()), inverted_tets=int((jacobians <= 0.0).sum()))
    return out


def _min(a, b):
    values = [value for value in (a, b) if value is not None]
    return min(values) if values else None


# ---------------------------------------------------------------------------------------------
# Swept audit: conservative advancement through one straight move.


def _advance(distance, x0, x1, speed, contact_tolerance, max_iterations):
    """Advance rows from t = 0 to 1. ``distance(t, rows)`` evaluates the pair distance; ``speed`` is its Lipschitz bound."""
    count = len(speed)
    t = np.zeros(count)
    observed = np.full(count, np.inf)
    contact_time = np.full(count, np.nan)
    active = np.arange(count)
    iterations = 0
    while len(active) and iterations < max_iterations:
        d = distance(t[active], active)
        observed[active] = np.minimum(observed[active], d)
        touching = d <= contact_tolerance
        contact_time[active[touching]] = t[active[touching]]
        still, d = active[~touching], d[~touching]
        with np.errstate(divide="ignore"):
            step = np.where(speed[still] > 0.0, 0.5 * d / np.where(speed[still] > 0.0, speed[still], 1.0), np.inf)
        finishing = t[still] >= 1.0
        t[still] = np.minimum(t[still] + step, 1.0)
        active = still[~finishing]  # a row leaves after its distance at t = 1 has been evaluated
        iterations += 1
    return observed, contact_time, active, iterations


def audit_swept(x0, x1, tets, colliders=(), radius=None, contact_tolerance=None, max_iterations=200000, exhaustive=False,
                surface_data=None) -> dict:
    """Audit the straight move x0 -> x1. ``radius``: pairs whose swept bounds stay farther apart are not advanced.

    ``contact_tolerance`` (default 1e-10 of the median surface edge): a pair that comes this close is
    a contact. It must be positive: the advancement halves the distance to a true contact at every
    step and would never reach zero.
    """
    x0, x1 = np.asarray(x0, dtype=np.float64), np.asarray(x1, dtype=np.float64)
    mesh = surface_data or Surface(tets)
    move = np.linalg.norm(x1 - x0, axis=1)
    tri_ids, edge_ids = mesh.triangles, mesh.edges
    tri_swept = np.concatenate([x0[tri_ids], x1[tri_ids]], axis=1)
    edge_swept = np.concatenate([x0[edge_ids], x1[edge_ids]], axis=1)
    vertex_swept = np.stack([x0[mesh.vertices], x1[mesh.vertices]], axis=1)
    tri_centre, tri_radius = _bounds(tri_swept)
    edge_centre, edge_radius = _bounds(edge_swept)
    vertex_centre, vertex_radius = _bounds(vertex_swept)
    typical = float(np.median(np.linalg.norm(x0[edge_ids[:, 0]] - x0[edge_ids[:, 1]], axis=1)))
    if radius is None:
        radius = typical
    if contact_tolerance is None:
        contact_tolerance = 1e-10 * typical

    vi, vj = _pairs_within(vertex_centre, vertex_radius, tri_centre, tri_radius, radius, exhaustive=exhaustive)
    keep = ~(mesh.vertices[vi][:, None] == tri_ids[vj]).any(axis=1)
    vi, vj = vi[keep], vj[keep]
    v = mesh.vertices[vi]
    a, b, c = tri_ids[vj].T

    def at(index, t):
        return x0[index] + t[:, None] * (x1[index] - x0[index])

    def vt_distance(t, rows):
        return point_triangle_distance(at(v[rows], t), at(a[rows], t), at(b[rows], t), at(c[rows], t))

    delta = x1 - x0

    def relative(first, second):
        return np.linalg.norm(delta[first] - delta[second], axis=1)

    # d(t) = min over the triangle of |p(t) - point(t)|, and that difference moves by at most the
    # largest relative displacement of p against a corner: common motion of the pair costs nothing.
    vt_speed = np.maximum(relative(v, a), np.maximum(relative(v, b), relative(v, c)))
    vt_min, vt_time, vt_left, vt_iterations = _advance(vt_distance, x0, x1, vt_speed, contact_tolerance, max_iterations)

    ei, ej = _pairs_within(edge_centre, edge_radius, edge_centre, edge_radius, radius, same=True, exhaustive=exhaustive)
    keep = ~(edge_ids[ei][:, :, None] == edge_ids[ej][:, None, :]).any(axis=(1, 2))
    ei, ej = ei[keep], ej[keep]
    p, q = edge_ids[ei].T
    r, s = edge_ids[ej].T

    def ee_distance(t, rows):
        return segment_segment_distance(at(p[rows], t), at(q[rows], t), at(r[rows], t), at(s[rows], t))

    ee_speed = np.maximum(np.maximum(relative(p, r), relative(p, s)), np.maximum(relative(q, r), relative(q, s)))
    ee_min, ee_time, ee_left, ee_iterations = _advance(ee_distance, x0, x1, ee_speed, contact_tolerance, max_iterations)

    vt_contacts, ee_contacts = np.flatnonzero(~np.isnan(vt_time)), np.flatnonzero(~np.isnan(ee_time))
    observed = _min(float(vt_min.min()) if len(vt_min) else None, float(ee_min.min()) if len(ee_min) else None)
    # A plane and the inside of a sphere bound convex regions, so a straight move between two allowed
    # points stays allowed: the end points decide. The outside of a sphere needs the whole segment.
    collider_reports = []
    for collider in colliders:
        report = dict(collider=dict(collider), start=collider_penetration(x0, [collider])[0]["minimum_signed_distance"],
                      end=collider_penetration(x1, [collider])[0]["minimum_signed_distance"])
        if collider["kind"] == "sphere" and collider.get("outside", True):
            centre = np.broadcast_to(np.asarray(collider["center"], dtype=float), x0.shape)
            report["along_move"] = float((point_segment_distance(centre, x0, x1) - float(collider["radius"])).min())
        collider_reports.append(report)
    return dict(
        search_radius=float(radius), contact_tolerance=float(contact_tolerance), exhaustive=bool(exhaustive),
        largest_vertex_move=float(move.max()),
        vertex_triangle_pairs=int(len(vi)), edge_edge_pairs=int(len(ei)),
        contacts=int(len(vt_contacts) + len(ee_contacts)),
        first_contact_time=_min(float(vt_time[vt_contacts].min()) if len(vt_contacts) else None,
                                float(ee_time[ee_contacts].min()) if len(ee_contacts) else None),
        uncertified_pairs=int(len(vt_left) + len(ee_left)),
        # Smallest distance seen at the times evaluated, and the bound certified for all times in the move.
        minimum_distance_observed=observed, minimum_distance_certified=None if observed is None else 0.5 * observed,
        iterations=int(max(vt_iterations, ee_iterations)), colliders=collider_reports,
    )
