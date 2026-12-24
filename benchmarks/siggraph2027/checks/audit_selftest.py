"""Self-test of the collision auditor on cases with known answers: ``python -m benchmarks.siggraph2027.checks.audit_selftest``.

The auditor is the yardstick for the solver's feasibility claim, so it is tested against things that
are not the auditor: brute-force sampling, closed-form geometry, exhaustive pair checking, and
constructed moves whose contact time is known. Prints one line per case and exits 1 on any failure.
"""

import sys

import numpy as np

from benchmarks.siggraph2027.audit import collision as audit

RESULTS = []


def case(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


TET = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
TET_IDS = np.array([[0, 1, 2, 3]])


def cube(origin, size, rng=None, jitter=0.0):
    """A cube of six tets around its main diagonal; returns (positions (8, 3), tets (6, 4))."""
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float)
    positions = np.asarray(origin, dtype=float) + size * corners
    if rng is not None and jitter:
        positions = positions + rng.uniform(-jitter, jitter, positions.shape) * size
    v = lambda i, j, k: 4 * i + 2 * j + k  # noqa: E731
    paths = [((1, 0, 0), (1, 1, 0)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (1, 1, 0)), ((0, 1, 0), (0, 1, 1)),
             ((0, 0, 1), (1, 0, 1)), ((0, 0, 1), (0, 1, 1))]
    tets = np.array([[v(0, 0, 0), v(*a), v(*b), v(1, 1, 1)] for a, b in paths])
    # Positive orientation for every tet.
    for row in tets:
        a, b, c, d = positions[row]
        if np.dot(np.cross(b - a, c - a), d - a) < 0:
            row[[1, 2]] = row[[2, 1]]
    return positions, tets


def merge(*parts):
    positions, tets, offset = [], [], 0
    for p, t in parts:
        positions.append(p)
        tets.append(t + offset)
        offset += len(p)
    return np.concatenate(positions), np.concatenate(tets)


def distances(rng):
    # Point-triangle against dense barycentric sampling (an upper bound that converges from above).
    n, grid = 300, 200
    u, v = np.meshgrid(np.linspace(0, 1, grid + 1), np.linspace(0, 1, grid + 1))
    keep = u + v <= 1.0 + 1e-12
    u, v = u[keep], v[keep]
    worst, negative = 0.0, 0.0
    for kind in ("generic", "sliver", "near"):
        p = rng.normal(size=(n, 3))
        a, b, c = rng.normal(size=(3, n, 3))
        if kind == "sliver":
            c = a + (b - a) * rng.uniform(0.2, 0.8, (n, 1)) + 1e-6 * rng.normal(size=(n, 3))
        if kind == "near":
            w = rng.dirichlet((1, 1, 1), n)
            p = w[:, :1] * a + w[:, 1:2] * b + w[:, 2:] * c + 1e-7 * rng.normal(size=(n, 3))
        d = audit.point_triangle_distance(p, a, b, c)
        for row in range(n):
            samples = a[row] + u[:, None] * (b[row] - a[row]) + v[:, None] * (c[row] - a[row])
            brute = np.linalg.norm(samples - p[row], axis=1).min()
            spacing = max(np.linalg.norm(b[row] - a[row]), np.linalg.norm(c[row] - a[row])) / grid
            worst = max(worst, (brute - d[row]) / spacing)
            negative = min(negative, brute - d[row])
    case("point-triangle distance vs sampling", negative > -1e-12 and worst < 1.5,
         f"largest excess of the sampled minimum {worst:.3f} grid spacings; most negative {negative:.1e}")

    # Segment-segment against dense sampling.
    grid = 300
    s = np.linspace(0, 1, grid + 1)
    worst, negative = 0.0, 0.0
    for kind in ("generic", "parallel", "crossing"):
        p, q, r, t = rng.normal(size=(4, n, 3))
        if kind == "parallel":
            t = r + (q - p) * rng.uniform(0.5, 2.0, (n, 1)) + 1e-9 * rng.normal(size=(n, 3))
        if kind == "crossing":
            mid = p + (q - p) * rng.uniform(0.1, 0.9, (n, 1))
            direction = rng.normal(size=(n, 3))
            r, t = mid - direction + 1e-8 * rng.normal(size=(n, 3)), mid + direction
        d = audit.segment_segment_distance(p, q, r, t)
        for row in range(n):
            first = p[row] + s[:, None] * (q[row] - p[row])
            second = r[row] + s[:, None] * (t[row] - r[row])
            brute = np.sqrt(((first[:, None, :] - second[None, :, :]) ** 2).sum(-1)).min()
            spacing = max(np.linalg.norm(q[row] - p[row]), np.linalg.norm(t[row] - r[row])) / grid
            worst = max(worst, (brute - d[row]) / spacing)
            negative = min(negative, brute - d[row])
    case("segment-segment distance vs sampling", negative > -1e-12 and worst < 1.5,
         f"largest excess {worst:.3f} grid spacings; most negative {negative:.1e}")

    # Closed forms.
    one = lambda *x: np.array([x], dtype=float)  # noqa: E731
    d = audit.segment_segment_distance(one(0, 0, 0), one(1, 0, 0), one(0, 1e-9, 0), one(1, 1e-9, 1e-16))[0]
    case("nearly parallel edges 1e-9 apart", abs(d - 1e-9) < 1e-15, f"distance {d:.6e}")
    d = audit.point_triangle_distance(one(0.25, 0.25, 0.3), one(0, 0, 0), one(1, 0, 0), one(0, 1, 0))[0]
    case("point above the interior", abs(d - 0.3) < 1e-15, f"distance {d}")
    d = audit.point_triangle_distance(one(0.5, -1e-6, 0.0), one(0, 0, 0), one(1, 0, 0), one(0, 1, 0))[0]
    case("point just outside a triangle side, in its plane", abs(d - 1e-6) < 1e-18, f"distance {d:.6e}")
    d = audit.point_triangle_distance(one(-3.0, -4.0, 0.0), one(0, 0, 0), one(1, 0, 0), one(0, 1, 0))[0]
    case("point beyond a triangle corner", abs(d - 5.0) < 1e-14, f"distance {d}")


def intersections():
    far = merge((TET, TET_IDS), (TET + [3.0, 0, 0], TET_IDS))
    report = audit.audit_static(*far, exhaustive=True, radius=10.0)
    expected = 3.0 - 1.0  # vertex (1,0,0) of the first to vertex (3,0,0) of the second
    case("two separate tets", report["intersections"] == 0 and abs(report["minimum_separation_inter_body"] - expected) < 1e-14,
         f"intersections {report['intersections']}, separation {report['minimum_separation_inter_body']}")

    # The apex of a second tet pokes through the slanted face of the first.
    poke = merge((TET, TET_IDS), (np.array([[0.2, 0.2, 0.2], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]), TET_IDS))
    report = audit.audit_static(*poke, exhaustive=True)
    case("a vertex poked through a face", report["intersections_inter_body"] >= 3 and report["intersections_self"] == 0,
         f"intersections {report['intersections']}")

    # Grazing: the second tet's vertex lies exactly on the first's face x + y + z = 1.
    graze = merge((TET, TET_IDS), (np.array([[0.25, 0.25, 0.5], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]), TET_IDS))
    report = audit.audit_static(*graze, exhaustive=True)
    case("grazing: a vertex exactly on a face", report["intersections"] >= 1 and report["minimum_separation_inter_body"] == 0.0,
         f"intersections {report['intersections']}, separation {report['minimum_separation_inter_body']}")

    # The same grazing case far from the origin, where float64 orientation signs are in doubt: the
    # coordinates are exact binary fractions, so the vertex is still exactly on the face.
    shift = np.array([2.0 ** 20, -2.0 ** 21, 2.0 ** 19])
    report = audit.audit_static(graze[0] + shift, graze[1], exhaustive=True)
    case("grazing far from the origin (exact predicates)", report["intersections"] >= 1 and report["exact_predicate_rows"] >= 1,
         f"intersections {report['intersections']}, rows decided exactly {report['exact_predicate_rows']}")
    # Lifted off the face by 2^-30: no intersection, by the exact predicates too.
    lifted = graze[0].copy()
    lifted[4:] += 2.0 ** -30
    report = audit.audit_static(lifted + shift, graze[1], exhaustive=True)
    case("lifted 2^-30 off the face, far from the origin", report["intersections"] == 0 and report["minimum_separation_inter_body"] > 0,
         f"intersections {report['intersections']}, separation {report['minimum_separation_inter_body']:.3e}")

    # Edge-edge contact with no vertex inside the other body: two tets with crossed edges.
    crossed = merge((TET, TET_IDS), (np.array([[0.5, -0.5, 0.2], [0.5, 1.5, 0.2], [2.0, 0.5, 1.5], [2.0, 0.5, -1.0]]), TET_IDS))
    report = audit.audit_static(*crossed, exhaustive=True)
    case("edges crossed, no vertex inside", report["intersections"] >= 1, f"intersections {report['intersections']}")

    # Self-intersection within one body: two tets joined at a vertex, folded through each other.
    folded = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.6, 0.6, 0.6], [-0.5, 0.2, 0.2], [0.2, -0.5, 0.2]], dtype=float)
    tets = np.array([[0, 1, 2, 3], [0, 4, 5, 6]])
    report = audit.audit_static(folded, tets, exhaustive=True)
    case("self-intersection of one body", report["bodies"] == 1 and report["intersections_self"] >= 1,
         f"bodies {report['bodies']}, self-intersections {report['intersections_self']}")

    # Inversion.
    flipped = TET.copy()
    flipped[3, 2] = -0.5
    report = audit.audit_static(flipped, TET_IDS, rest_positions=TET, exhaustive=True)
    case("an inverted tet", report["inverted_tets"] == 1 and abs(report["minimum_jacobian"] + 0.5) < 1e-15,
         f"J {report['minimum_jacobian']}")


def broad_phase(rng):
    for trial in range(6):
        parts = [cube(rng.uniform(0, 2.2, 3), 1.0, rng, 0.15) for _ in range(10)]
        positions, tets = merge(*parts)
        fast = audit.audit_static(positions, tets, radius=0.6)
        slow = audit.audit_static(positions, tets, radius=0.6, exhaustive=True)
        keys = ("intersections", "intersections_inter_body", "intersections_self", "minimum_separation_inter_body", "minimum_separation_self")
        same = all(fast[key] == slow[key] for key in keys)
        case(f"k-d tree broad phase equals exhaustive, soup {trial}", same and slow["intersections"] > 0,
             f"intersections {fast['intersections']} / {slow['intersections']}, separation {fast['minimum_separation_inter_body']} / "
             f"{slow['minimum_separation_inter_body']}, candidates {fast['edge_triangle_candidates']} / {slow['edge_triangle_candidates']}")


def swept(rng):
    # Tunnelling: a small tet passes clean through a large triangle face between two clear end states.
    big = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, -4]], dtype=float)  # its face z = 0 has normal +z outside
    small = 0.1 * TET + [1.0, 1.0, 0.5]
    x0 = np.concatenate([big, small])
    x1 = x0.copy()
    x1[4:, 2] -= 1.0 + 0.1  # ends at z in [-0.6, -0.5]: wholly inside the big tet, surfaces apart
    tets = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    ends = [audit.audit_static(x, tets, exhaustive=True)["intersections"] for x in (x0, x1)]
    report = audit.audit_swept(x0, x1, tets, exhaustive=True, radius=10.0)
    expected = 0.5 / 1.1  # the lowest vertices start at z = 0.5 and move 1.1 down
    case("tunnelling through a face is seen by the sweep, not by the end states",
         ends == [0, 0] and report["contacts"] > 0 and abs(report["first_contact_time"] - expected) < 1e-6,
         f"end-state intersections {ends}, contacts {report['contacts']}, first at t = {report['first_contact_time']:.9f} (expected {expected:.9f})")

    # Edge-edge crossing during the move: two tets whose nearest features are skew edges.
    a = np.array([[0, -1, 0], [0, 1, 0], [-1, 0, -1], [-1, 0, 1]], dtype=float)   # edge 0-1 along y at x = 0
    b = np.array([[1, 0, -1], [1, 0, 1], [2, -1, 0], [2, 1, 0]], dtype=float)     # edge 0-1 along z at x = 1
    x0 = np.concatenate([a, b])
    x1 = x0.copy()
    x1[4:, 0] -= 2.0
    report = audit.audit_swept(x0, x1, np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), exhaustive=True, radius=10.0)
    case("edge-edge crossing during a move", report["contacts"] > 0 and abs(report["first_contact_time"] - 0.5) < 1e-6,
         f"contacts {report['contacts']}, first at t = {report['first_contact_time']:.9f} (expected 0.5)")

    # Near miss: a tet slides past a face with a known smallest gap.
    gap = 1e-4
    x0 = np.concatenate([big, 0.1 * TET + [0.5, 1.0, gap]])
    x1 = x0.copy()
    x1[4:, 0] += 2.0
    report = audit.audit_swept(x0, x1, tets, exhaustive=True, radius=10.0)
    ok = report["contacts"] == 0 and report["uncertified_pairs"] == 0 and report["minimum_distance_certified"] <= gap <= report["minimum_distance_observed"] + 1e-15
    # A slide of 2.0 past a 1e-4 gap needs about 2 * 2.0 / 1e-4 = 40,000 advancement steps.
    case("near miss with a 1e-4 gap", ok and abs(report["minimum_distance_observed"] - gap) < 1e-12,
         f"observed {report['minimum_distance_observed']:.6e}, certified {report['minimum_distance_certified']:.6e}, iterations {report['iterations']}")

    capped = audit.audit_swept(x0, x1, tets, exhaustive=True, radius=10.0, max_iterations=500)
    case("an exhausted iteration cap is reported, not passed", capped["uncertified_pairs"] > 0 and capped["contacts"] == 0,
         f"uncertified pairs {capped['uncertified_pairs']}")

    # A rigid translation of both bodies together costs nothing (relative motion bounds the distance change).
    together = audit.audit_swept(x0, x0 + [5.0, -3.0, 2.0], tets, exhaustive=True, radius=10.0)
    case("common translation of a close pair", together["contacts"] == 0 and together["iterations"] <= 3
         and abs(together["minimum_distance_observed"] - gap) < 1e-12, f"iterations {together['iterations']}")

    # Several vertices closing on one plane at once, stopping 1e-6 short (the DAT situation).
    x0 = np.concatenate([big, 0.1 * TET[[1, 2, 0, 3]] * [1, 1, 1] + [1.0, 1.0, 0.3]])
    x0[4:7, 2] = 0.3
    x0[7, 2] = 0.4
    x1 = x0.copy()
    x1[4:, 2] -= 0.3 - 1e-6
    report = audit.audit_swept(x0, x1, tets, exhaustive=True, radius=10.0)
    case("three vertices stop 1e-6 short of a face", report["contacts"] == 0 and abs(report["minimum_distance_observed"] - 1e-6) < 1e-12,
         f"observed {report['minimum_distance_observed']:.6e}, certified {report['minimum_distance_certified']:.6e}")

    # The broad phase of the sweep against exhaustive, on moving soups.
    for trial in range(3):
        parts = [cube(rng.uniform(0, 4.0, 3), 1.0, rng, 0.1) for _ in range(6)]
        positions, tets_soup = merge(*parts)
        target = positions + np.repeat(rng.normal(scale=0.8, size=(6, 3)), 8, axis=0)
        fast = audit.audit_swept(positions, target, tets_soup, radius=0.5)
        slow = audit.audit_swept(positions, target, tets_soup, radius=0.5, exhaustive=True)
        same = fast["contacts"] == slow["contacts"] and fast["first_contact_time"] == slow["first_contact_time"]
        case(f"swept broad phase equals exhaustive, soup {trial}", same,
             f"contacts {fast['contacts']} / {slow['contacts']}, first {fast['first_contact_time']} / {slow['first_contact_time']}")


def colliders():
    points = np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.02], [3.0, 0.0, 5.0]])
    plane = audit.collider_penetration(points, [{"kind": "plane", "normal": [0, 0, 2.0], "offset": 0.0}])[0]
    bowl = audit.collider_penetration(points, [{"kind": "sphere", "center": [0, 0, 5.0], "radius": 5.0, "outside": False}])[0]
    case("plane and bowl penetration", abs(plane["minimum_signed_distance"] + 0.02) < 1e-15 and plane["penetrating_vertices"] == 1
         and abs(bowl["minimum_signed_distance"] + 0.02) < 1e-12 and bowl["penetrating_vertices"] == 1,
         f"plane {plane['minimum_signed_distance']}, bowl {bowl['minimum_signed_distance']:.6f}")


def main() -> int:
    rng = np.random.default_rng(2027)
    distances(rng)
    intersections()
    broad_phase(rng)
    swept(rng)
    colliders()
    print(f"SELFTEST {sum(RESULTS)} of {len(RESULTS)} passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
