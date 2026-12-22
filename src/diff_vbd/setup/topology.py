"""Topology and precompute builders."""

import jax
import jax.numpy as jnp

from diff_vbd.solver.kinematics import tet_volume


def build_incidence(tets: jnp.ndarray, num_vertices: int):
    """Build padded incident tet lists for each vertex."""
    incident_lists = [[] for _ in range(num_vertices)]
    for tet_index, tet in enumerate(jax.device_get(tets)):
        for vertex in tet:
            incident_lists[int(vertex)].append(tet_index)

    max_incident = max(len(entries) for entries in incident_lists)
    incident_tets = []
    incident_mask = []
    for entries in incident_lists:
        pad = max_incident - len(entries)
        incident_tets.append(entries + [0] * pad)
        incident_mask.append([True] * len(entries) + [False] * pad)

    return jnp.array(incident_tets, dtype=jnp.int32), jnp.array(incident_mask)


def build_vertex_adjacency(tets: jnp.ndarray, num_vertices: int):
    """Build the vertex adjacency graph induced by tetrahedra."""
    adjacency = [set() for _ in range(num_vertices)]
    for tet in jax.device_get(tets):
        tet_vertices = [int(v) for v in tet]
        for i, src in enumerate(tet_vertices):
            for dst in tet_vertices[i + 1 :]:
                adjacency[src].add(dst)
                adjacency[dst].add(src)
    return adjacency


def build_vertex_coloring(tets: jnp.ndarray, num_vertices: int):
    """Build a deterministic greedy vertex coloring from tet adjacency."""
    adjacency = build_vertex_adjacency(tets, num_vertices)
    colors = [-1] * num_vertices
    for vertex in range(num_vertices):
        used = {colors[nbr] for nbr in adjacency[vertex] if colors[nbr] >= 0}
        color = 0
        while color in used:
            color += 1
        colors[vertex] = color

    num_colors = max(colors) + 1
    color_lists = [[] for _ in range(num_colors)]
    for vertex, color in enumerate(colors):
        color_lists[color].append(vertex)

    max_group_size = max(len(group) for group in color_lists)
    color_groups = []
    color_group_mask = []
    for group in color_lists:
        pad = max_group_size - len(group)
        color_groups.append(group + [0] * pad)
        color_group_mask.append([True] * len(group) + [False] * pad)

    return (
        jnp.array(color_groups, dtype=jnp.int32),
        jnp.array(color_group_mask),
        jnp.array(colors, dtype=jnp.int32),
    )


def build_surface_topology(tets: jnp.ndarray):
    """Return the boundary triangles and boundary edges, in *global* vertex indices.

    A face is on the boundary exactly when it belongs to a single tet; an interior face is
    shared by two. The winding is kept outward, which contact needs -- an inverted triangle
    reports its normal backwards and the barrier then pushes the wrong way.

    Note this deliberately does *not* reuse ``export.extract_surface_mesh``: that one
    re-indexes into a compact surface-local numbering for writing meshes out, whereas
    contact has to index straight into ``position``, ``mass`` and the incidence tables, all
    of which are in global indices.

    Surface **edges** exist nowhere else in the codebase and are what edge-edge primitives
    are built from.
    """
    # The four faces of a tet, wound so their normals point out of the tet.
    face_offsets = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))

    face_counts: dict[tuple[int, ...], int] = {}
    face_table: dict[tuple[int, ...], tuple[int, ...]] = {}
    for tet in jax.device_get(tets):
        vertices = [int(v) for v in tet]
        for offsets in face_offsets:
            face = tuple(vertices[o] for o in offsets)
            key = tuple(sorted(face))
            face_counts[key] = face_counts.get(key, 0) + 1
            face_table[key] = face

    triangles = [face_table[key] for key, count in face_counts.items() if count == 1]
    triangles.sort()

    edges = set()
    for a, b, c in triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            edges.add((min(u, v), max(u, v)))

    surface_vertices = sorted({v for triangle in triangles for v in triangle})

    return (
        jnp.asarray(triangles, dtype=jnp.int32).reshape(-1, 3),
        jnp.asarray(sorted(edges), dtype=jnp.int32).reshape(-1, 2),
        jnp.asarray(surface_vertices, dtype=jnp.int32).reshape(-1),
    )


def build_lumped_masses(rest_positions: jnp.ndarray, tets: jnp.ndarray, weights: jnp.ndarray | None = None):
    """Build per-vertex lumped masses from tet rest volumes with density 1.

    ``weights`` ``(T,)``, when given, multiplies each tet's mass before it is shared out: a
    density that varies from tet to tet (the masses are linear in it).

    One gather, one vmap, one scatter-add -- deliberately, rather than the obvious loop that
    accumulates a tet at a time. Each iteration of that loop is a separate device dispatch,
    so its cost is ~0.8ms per tetrahedron *of pure overhead* and independent of mesh size:
    fine at a thousand tets, an hour and a half at six million. Setup is a one-off, which is
    exactly why a quadratic-looking constant like that hides for so long.

    ``repeat(..., 4)`` lines the per-tet quarter volumes up against the flattened connectivity,
    so every (tet, corner) slot gets its own contribution and the duplicate vertex indices
    accumulate the way ``.at[].add()`` promises.
    """
    if tets.shape[-1] == 10:
        return _quadratic_lumped_masses(rest_positions, tets, weights)
    quarter_volumes = jax.vmap(tet_volume)(rest_positions[tets]) / 4.0
    if weights is not None:
        quarter_volumes = quarter_volumes * weights
    masses = jnp.zeros((rest_positions.shape[0],), dtype=rest_positions.dtype)
    return masses.at[tets.reshape(-1)].add(jnp.repeat(quarter_volumes, 4))


#: Share of a quadratic tet's mass lumped on each corner and on each mid-edge node (HRZ lumping:
#: the diagonal of the consistent mass matrix, 1/70 and 8/105 of the element's mass, scaled to
#: sum to one). Row-sum lumping is not usable here: it gives the corners a negative mass.
TET10_CORNER_MASS = (1.0 / 70.0) / (4.0 / 70.0 + 6.0 * 8.0 / 105.0)
TET10_EDGE_MASS = (8.0 / 105.0) / (4.0 / 70.0 + 6.0 * 8.0 / 105.0)


def _quadratic_lumped_masses(rest_positions: jnp.ndarray, tets: jnp.ndarray, weights=None):
    volumes = jax.vmap(tet_volume)(rest_positions[tets[:, :4]])
    if weights is not None:
        volumes = volumes * weights
    shares = jnp.asarray([TET10_CORNER_MASS] * 4 + [TET10_EDGE_MASS] * 6, dtype=rest_positions.dtype)
    masses = jnp.zeros((rest_positions.shape[0],), dtype=rest_positions.dtype)
    return masses.at[tets.reshape(-1)].add((volumes[:, None] * shares[None, :]).reshape(-1))


def quadratic_mesh(positions, tets):
    """A linear tet mesh as a quadratic one: ``(positions, tets)`` with a node added at the
    midpoint of every edge and ten columns of connectivity (corners, then the mid-edge nodes in
    ``kinematics.TET10_EDGES`` order). The original vertices keep their indices. NumPy, on the host.
    """
    import numpy as np

    from diff_vbd.solver.kinematics import TET10_EDGES

    positions = np.asarray(positions)
    tets = np.asarray(tets)
    count = positions.shape[0]
    pairs = np.stack([np.sort(tets[:, list(edge)], axis=1) for edge in TET10_EDGES], axis=1)  # (T, 6, 2)
    keys = pairs[..., 0].astype(np.int64) * count + pairs[..., 1]
    unique, inverse = np.unique(keys.reshape(-1), return_inverse=True)
    midpoints = 0.5 * (positions[unique // count] + positions[unique % count])
    connectivity = np.concatenate([tets, (count + inverse.reshape(-1, 6)).astype(tets.dtype)], axis=1)
    return np.concatenate([positions, midpoints.astype(positions.dtype)], axis=0), connectivity
