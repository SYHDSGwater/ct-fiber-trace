"""Check local non-rigid motion limits and lost-quad area by integer arithmetic.

The certificate concerns strictly positive mathematical penetrations.
It does not make a claim about how a tolerance-based classifier handles
a vertex almost exactly on the other triangle's plane.
"""

from __future__ import annotations
from fractions import Fraction
import itertools
import numpy as np

from area_bound import enclose, UNIT
from motion_guard import TRIANGLES, depth, indices

FACES = TRIANGLES.tolist()


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def edges(t):
    return [(b[0] - a[0], b[1] - a[1], b[2] - a[2]) for a, b in zip(t, t[1:] + t[:1])]


def robust(a, b, length, divisor):
    """Does A-B contain a closed ball of the given radius strictly in its interior?

    The outward normals of facets of a 3-D triangle difference are among
    the two face normals and the nine pairs of non-parallel edge vectors.
    Test both signs by projection. Inputs and all products are Python ints.
    """
    x, y = edges(a), edges(b)
    m, n = cross(x[0], x[1]), cross(y[0], y[1])
    if cross(m, n) == (0, 0, 0):
        return False
    axes = [m, n] + [cross(p, q) for p in x for q in y]
    for d in axes:
        if d == (0, 0, 0):
            continue
        p = [dot(k, d) for k in a]
        q = [dot(k, d) for k in b]
        margin = min(max(p) - min(q), max(q) - min(p))
        if margin <= 0 or (margin * divisor) ** 2 <= length * length * dot(d, d):
            return False
    return True


def vertices(g, candidates):
    return indices(g.xyz.shape, candidates)


def best_pairs(g, pairs):
    """Find the most deeply crossing face pair at each input contact.

    This vectorized float64 search proposes witnesses only.
    The final proof checks selected witnesses exactly.
    """
    for i in range(0, len(pairs), 10000):
        ids = pairs[i : i + 10000]
        data = g.xyz.reshape(-1, 3)[vertices(g, ids)].astype(float)
        options = []
        for a in range(4):
            for b in range(2):
                t1 = data[:, 0, TRIANGLES[a]]
                t2 = data[:, 1, TRIANGLES[(a // 2) * 2 + b]]
                options.append(depth(t1, t2))
        values = np.stack(options, axis=1)
        yield ids, values.max(axis=1), np.argmax(values, axis=1)


def certified(g, rows, k, budget):
    if type(k) != int or k < 0 or k > 52:
        raise ValueError("Unexpected coordinate scale")
    budget = Fraction(budget)
    if budget <= 0 or budget > 1:
        raise ValueError("Expected a positive budget at most one")
    radius = 2 * budget * (1 << k)
    accepted = 0
    for j in range(0, len(rows), 8192):
        block = rows[j : j + 8192]
        pts = g.xyz.reshape(-1, 3)[vertices(g, block[:, :2])].astype(float)
        ints = np.ldexp(pts, k)
        if (
            not np.isfinite(ints).all()
            or (np.abs(ints) >= 2**53).any()
            or not np.array_equal(ints, np.rint(ints))
        ):
            raise ValueError("Non-exact witness position")
        for (x, y), idx in zip(ints.astype(np.int64).tolist(), block[:, 2].tolist()):
            if not 0 <= idx < 8:
                raise ValueError("Invalid face pair index")
            a = [x[u] for u in FACES[idx // 2]]
            b = [y[u] for u in FACES[2 * (idx // 4) + idx % 2]]
            if not robust(a, b, radius.numerator, radius.denominator):
                raise ArithmeticError("A witness does not meet the required margin")
            accepted += 1
    return accepted


def valid_pattern(offsets):
    # Each missing quad has an absent corner. A necessary inequality
    # selects one neighboring quad sharing each of its four corners.
    choices = ({-11, -10, -1}, {-9, -10, 1}, {9, 10, -1}, {11, 10, 1})
    offsets = set(offsets)
    return offsets <= set.union(*choices) and all(offsets & x for x in choices)


def constraints(origin, h, w, pattern):
    r, c = np.divmod(origin, w)
    near = []
    for v in pattern:
        i = (v + 5) // 10
        j = v - 10 * i
        y, x = r + i, c + j
        near.append(np.where((x >= 0) & (x < w) & (y >= 0) & (y < h), y * w + x, h * w))
    return np.stack(near, axis=1)


def verify(g, component, candidate, terms, budget):
    """Verify the witness subgraph, the integer charges and the resulting area bound."""
    if component not in g.core:
        raise ValueError("Label is not in the area core")
    inside = g.labels == component
    lo, hi, k = enclose(g, inside)
    if candidate.dtype != np.int64 or candidate.ndim != 2 or candidate.shape[1] != 3:
        raise ValueError("Expect an integer [left, right, face] witness matrix")
    p, q = candidate[:, 0], candidate[:, 1]
    sz = g.ok.size
    if not (len(p) and (p >= 0).all() and (p < q).all() and (q < sz).all()):
        raise ValueError("Invalid witness locations")
    if not inside.ravel()[candidate[:, :2]].all():
        raise ValueError("Wrong component")
    w = g.ok.shape[1]
    if not ((np.abs(p // w - q // w) > 1) | (np.abs(p % w - q % w) > 1)).all():
        raise ValueError("Adjacent cells")
    if sz > 100000000 or len(candidate) > 5000000:
        raise ValueError("Unexpectedly large certificate")
    witness = np.unique(p * sz + q)
    if len(witness) != len(p):
        raise ValueError("Redundant witness")
    ok = certified(g, candidate, int(k), budget)
    cost = np.zeros(sz, np.int64)
    score = 0
    reserves = 0
    counts = dict(edges=0, triangles=0, neighbor=0)

    def require_edge(a, b):
        code = np.minimum(a, b) * sz + np.maximum(a, b)
        if not np.isin(code, witness).all():
            raise ValueError("Unknown forced edge")

    for rule, data in terms:
        if data.dtype != np.int64 or data.ndim != 2 or data.shape[1] < 3 or data.shape[1] > 10:
            raise ValueError("Unknown term format")
        row = data[:, :-1]
        charge = data[:, -1]
        if (
            (charge <= 0).any()
            or (row < 0).any()
            or (row >= sz).any()
            or not inside.ravel()[row].all()
        ):
            raise ValueError("Invalid charge")
        reserves += int(row.shape[1]) * sum(map(int, charge))
        if reserves >= 2**62:
            raise OverflowError("Certificate outside supported range")
        if rule in ("contact", "triangle"):
            if row.shape[1] != (2 if rule == "contact" else 3):
                raise ValueError("Wrong clique")
            for a, b in itertools.combinations(row.T, 2):
                require_edge(a, b)
            score += (row.shape[1] - 1) * sum(map(int, charge))
            counts["edges" if rule == "contact" else "triangles"] += len(row)
            for col in row.T:
                np.add.at(cost, col, charge)
        else:
            if (
                not isinstance(rule, list)
                or not all(type(x) == int for x in rule)
                or not valid_pattern(rule)
            ):
                raise ValueError("Unknown neighborhood")
            if not np.array_equal(row[:, 1:], constraints(row[:, 0], *g.ok.shape, rule)):
                raise ValueError("Invalid neighbor row")
            np.add.at(cost, row[:, 0], -charge)
            for col in row[:, 1:].T:
                np.add.at(cost, col, charge)
            counts["neighbor"] += len(row)
    # A lost-quad indicator never exceeds one. Deduct any overdraw in full.
    deduction = sum(map(int, np.maximum(cost - lo, 0)))
    loss = score - deduction
    return dict(
        component=int(component),
        vertices_budget_voxels=str(Fraction(budget)),
        active_pairs=ok,
        charges=counts,
        units_per_voxel_squared=UNIT,
        area_upper=hi,
        weighted_sum=score,
        overdraw=deduction,
        loss_lower=loss,
        required_loss=loss / hi,
        largest_possible=1.0 - loss / hi,
        excludes_ninety_percent=bool(10 * loss > hi),
    )
