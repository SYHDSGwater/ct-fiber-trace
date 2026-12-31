"""Recover input positions for raster vertices. Check them with integer geometry."""

from __future__ import annotations
import numpy as np

from chart_certificate import check_cells, UNIT, MICRO, REASONS
from extend_input import vertices
from fiber_paths import TraceIndex, _lookup
from fine_guard import attachments, same_components
from sample_origin import reader_mask
from strip_cost import cells

LIMITS = (0.25, 0.5, 1.0, 2.0)


def nearest_uv(p, quad):
    """Project onto the input's NE-to-SW split, including boundary segments."""
    basis = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    score = np.full(len(p), np.inf)
    best = np.zeros((len(p), 2))

    def offer(dist, uv):
        select = dist < score
        best[select] = uv[select]
        score[select] = dist[select]

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    for i, j, k in ((0, 1, 2), (3, 2, 1)):
        a = quad[:, i]
        b = quad[:, j] - a
        c = quad[:, k] - a
        n = np.cross(b, c)
        den = dot(n, n)
        u = dot(n, np.cross(p - a, c)) / np.where(den > 0, den, 1.0)
        v = dot(n, np.cross(b, p - a)) / np.where(den > 0, den, 1.0)
        d = p - a - u[:, None] * b - v[:, None] * c
        keep = (den > 0) & (u >= 0) & (v >= 0) & (u + v <= 1.0)
        loc = basis[i] + u[:, None] * (basis[j] - basis[i]) + v[:, None] * (basis[k] - basis[i])
        offer(np.where(keep, dot(d, d), np.inf), loc)
    for i, j in ((0, 1), (0, 2), (1, 3), (2, 3), (1, 2)):
        a = quad[:, i]
        u = quad[:, j] - a
        den = dot(u, u)
        t = np.clip(dot(p - a, u) / np.where(den > 0, den, 1.0), 0.0, 1.0)
        d = p - a - t[:, None] * u
        offer(dot(d, d), basis[i] + t[:, None] * (basis[j] - basis[i]))
    return best


def match(source, active, points):
    n = len(points)
    mapped = np.full((n, 2), -1, np.int64)
    if not n:
        return mapped
    grid = TraceIndex(points)
    _, tags = _lookup(source, active, grid.points, grid.first, grid.shape, grid.origin, 0.02)
    chosen = tags[:, 1] >= 0
    ids = grid.order[chosen]
    loc = tags[chosen, 1]
    for start in range(0, len(ids), 50000):
        local = slice(start, start + 50000)
        v = ids[local]
        y, x = np.divmod(loc[local].astype(np.int64), active.shape[1])
        data = np.stack(
            (source[y, x], source[y, x + 1], source[y + 1, x], source[y + 1, x + 1]), axis=1
        ).astype(float)
        chart = nearest_uv(points[v].astype(float), data) + np.column_stack((x, y))
        mapped[v] = np.rint(chart * UNIT).astype(np.int64)
    return mapped


def domain(g, support):
    if support.shape != g.valid.shape or support.dtype != bool or (support & ~g.valid).any():
        raise ValueError("Expected a subset of the original grid")
    return cells(reader_mask(g.xyz, support)) & g.ok


def witness(x, before, after, delivered, old, requested):
    ids = np.flatnonzero(vertices(requested))
    lookup = np.full((len(ids), 2), -1, np.int64)
    prior = old.ravel()[ids]
    for subset, mask in [(prior, before), (~prior, after)]:
        query = delivered.reshape(-1, 3)[ids[subset]]
        lookup[subset] = match(x, mask, query)
    return ids, lookup


def measure(x, before, after, delivered, old, requested, proposal=None):
    if proposal is None:
        proposal = witness(x, before, after, delivered, old, requested)
    ids, uv = proposal
    error, e = check_cells(x, before, after, delivered, old, ids, uv, requested)
    sign = dict(
        matched_vertices=int((e >= 0).sum()),
        vertices=len(e),
        offered_cells=len(error),
        reasons={label: int((error == key).sum()) for key, label in REASONS.items()},
        continuous=int((error >= 0).sum()),
        within={str(t): int(((error >= 0) & (error <= int(t * MICRO))).sum()) for t in LIMITS},
    )
    return proposal, error, sign


def prune(base, full, delta, error, limit=1.0):
    """Only withdraw new vertices. Never replace a previous raster coordinate."""
    if limit not in LIMITS:
        raise ValueError("Invalid source limit")
    added = full.ok & ~base.ok
    if not np.array_equal(base.valid | delta, full.valid) or (base.valid & delta).any():
        raise ValueError("The candidate must be a pure addition")
    if error.shape != (int(added.sum()),):
        raise ValueError("Certificate length mismatch")
    bad = added.copy()
    bad[added] = (error < 0) | (error > int(limit * MICRO))
    proposal = delta & ~vertices(bad)
    active, steps = attachments(base, proposal, full.ok)
    valid = base.valid | active
    resulting = cells(valid) & full.ok
    change = resulting & ~base.ok
    if (bad & change).any() or (active & ~vertices(change)).any():
        raise ArithmeticError("Invalid withdrawal")
    counts = same_components(base.ok, resulting)
    amount = error[change[added]]
    stats = dict(
        added=int(change.sum()),
        sites=int(active.sum()),
        area=float(full.area[change].sum()),
        worst_micro=int(amount.max()) if len(amount) else None,
        rounds=steps,
        components=counts,
    )
    return active, change, stats


def subset(proposal, requested):
    ids, uv = proposal
    locations = np.flatnonzero(vertices(requested))
    at = np.searchsorted(ids, locations)
    if (at >= len(ids)).any() or not np.array_equal(ids[at], locations):
        raise ValueError("Incomplete witness")
    return locations, uv[at]
