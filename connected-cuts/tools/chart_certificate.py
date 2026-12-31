"""Continuous certificates for a quadrilateral mapped to a supported chart.

A single (u,v) per raster vertex is a witness, in fixed-point input cells.
The source uses its upper-right to lower-left split. Test every triangle
of both output splits. All inclusion tests and distance comparisons below
are integer operations, independent of how the witness was guessed.
"""

from __future__ import annotations
from functools import lru_cache
from itertools import combinations
from math import isqrt, ldexp
import numpy as np

UNIT = 65536
MICRO = 1000000
XYZ = 1 << 149
SPLITS = ((0, 1, 2), (1, 3, 2), (0, 1, 3), (0, 3, 2))
BOUNDARY = ((0, 1), (1, 3), (3, 2), (2, 0))
EDGES = tuple(combinations(range(4), 2))
DIRECTIONS = ((1, 0), (0, 1), (1, 1))
REASONS = {-1: "unmatched", -2: "orientation", -3: "extent", -4: "unsupported"}


def oriented(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def integer_xyz(points):
    if points.dtype != np.float32 or points.ndim != 3 or points.shape[2] != 3:
        raise ValueError("Expected stored float32 XYZ")

    @lru_cache(65536)
    def vertex(x, y):
        # Every finite float32 is a multiple of 2^-149, including subnormals.
        if not (0 <= x < points.shape[1] and 0 <= y < points.shape[0]):
            raise ValueError("Outside grid")
        p = points[y, x]
        return (
            int(ldexp(float(p[0]), 149)),
            int(ldexp(float(p[1]), 149)),
            int(ldexp(float(p[2]), 149)),
        )

    return vertex


def dot3(a, b, u, v):
    return a[0] * u + b[0] * v, a[1] * u + b[1] * v, a[2] * u + b[2] * v


def distance_squared(a, b, scale):
    return (a[0] - b[0] * scale) ** 2 + (a[1] - b[1] * scale) ** 2 + (a[2] - b[2] * scale) ** 2


def ceiling(squared, scale):
    """Smallest integer number of millionths at least as large as the length."""
    d = (XYZ * scale) ** 2
    t = squared * MICRO**2
    low = isqrt(t // d)
    return low + int(low**2 * d < t)


def source_at(node, u, v, d):
    """Address is (u,v)/(UNIT*d). Result in units of 1/(XYZ*UNIT*d)."""
    h = UNIT * d
    x, r = divmod(u, h)
    y, s = divmod(v, h)
    if r + s <= h:
        a = h - r - s
        b = r
        c = s
    else:
        x += 1
        y += 1
        a = r + s - h
        b = h - r
        c = h - s
    origin = node(x, y) if a else (0, 0, 0)
    # b is on (floor(u)+1,floor(v)) in the lower triangle. In the
    # upper triangle b is on (ceil(u)-1,ceil(v)); c is its other neighbor.
    if r + s <= h:
        east = node(x + 1, y) if b else (0, 0, 0)
        south = node(x, y + 1) if c else (0, 0, 0)
    else:
        east = node(x - 1, y) if b else (0, 0, 0)
        south = node(x, y - 1) if c else (0, 0, 0)
    return tuple(a * origin[i] + b * east[i] + c * south[i] for i in range(3))


def backed(ok, point):
    """Closed membership, including points on a valid cell's outer boundary."""
    u, v = point
    y, m = divmod(v, UNIT)
    x, n = divmod(u, UNIT)
    for i in (y,) if m else (y, y - 1):
        for j in (x,) if n else (x, x - 1):
            if 0 <= i < ok.shape[0] and 0 <= j < ok.shape[1] and ok[i, j]:
                return True
    return False


def bounds(q):
    left, right = min(p[0] for p in q) // UNIT, (max(p[0] for p in q) - 1) // UNIT
    top, bottom = min(p[1] for p in q) // UNIT, (max(p[1] for p in q) - 1) // UNIT
    return left, top, right, bottom


def covered(ok, q, box):
    """Separating axes for strict interior overlap with each missing cell."""
    x0, y0, x1, y1 = box
    if not (0 <= x0 <= x1 < ok.shape[1] and 0 <= y0 <= y1 < ok.shape[0]):
        return False
    for r in range(y0, y1 + 1):
        for c in range(x0, x1 + 1):
            if ok[r, c]:
                continue
            # The bounding box already tests the axes of the square.
            # For each directed edge, maximize cross(edge, p-a) over the cell.
            for i, j in BOUNDARY:
                a, b = q[i], q[j]
                far = ((c + int(b[1] < a[1])) * UNIT, (r + int(b[0] > a[0])) * UNIT)
                if oriented(a, b, far) <= 0:
                    break
            else:
                return False
    return True


def edge_error(source, p, q, a, b):
    """Crossings with the infinite horizontal, vertical and diagonal grid lines."""
    largest = 0
    for u, v in DIRECTIONS:
        lo = p[0] * u + p[1] * v
        hi = q[0] * u + q[1] * v
        if hi < lo:
            lo, hi = hi, lo
            p, q = q, p
            a, b = b, a
        d = hi - lo
        for s in range((lo // UNIT + 1) * UNIT, hi, UNIT):
            h = hi - s
            k = s - lo
            x = p[0] * h + q[0] * k
            y = p[1] * h + q[1] * k
            approx = dot3(a, b, h, k)
            value = distance_squared(source_at(source, x, y, d), approx, UNIT)
            largest = max(largest, ceiling(value, UNIT * d))
    return largest


def interior_error(source, q, x, box):
    """Check input lattice vertices contained by each mapped output triangle."""
    left, top, right, bottom = box
    maximum = 0
    for i in range(left + 1, right + 1):
        for j in range(top + 1, bottom + 1):
            v = (i * UNIT, j * UNIT)
            for a, b, c in SPLITS:
                f = oriented(q[b], q[c], v)
                if f < 0:
                    continue
                g = oriented(q[c], q[a], v)
                if g < 0:
                    continue
                h = oriented(q[a], q[b], v)
                if h < 0:
                    continue
                d = f + g + h
                p = tuple(x[a][u] * f + x[b][u] * g + x[c][u] * h for u in range(3))
                maximum = max(maximum, ceiling(distance_squared(p, source(i, j), d), d))
    return maximum


def check_cells(source, original, expanded, output, old, ids, xy, query):
    """Return row-major cell errors in millionths of a native voxel, or a refusal.

    original and expanded are masks of eligible input cells. old is the
    raster's original valid vertex mask. ids names exactly the raster vertices
    incident on requested output cells. xy stores the corresponding witnesses.
    """
    if (
        original.shape != expanded.shape
        or original.shape != (source.shape[0] - 1, source.shape[1] - 1)
        or original.dtype != bool
        or expanded.dtype != bool
        or (original & ~expanded).any()
        or old.shape != output.shape[:2]
        or old.dtype != bool
        or query.dtype != bool
        or query.shape != (old.shape[0] - 1, old.shape[1] - 1)
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or xy.shape != (len(ids), 2)
        or xy.dtype.kind != "i"
    ):
        raise ValueError("Mismatched grids or malformed witness arrays")
    if len(ids) and (ids[0] < 0 or ids[-1] >= old.size or (ids[1:] <= ids[:-1]).any()):
        raise ValueError("Expected unique positions in increasing order")
    w = old.shape[1]
    row, col = np.nonzero(query)
    corner = (row * w + col)[:, None] + np.array([0, 1, w, w + 1])
    positions, lookup = np.unique(corner, return_inverse=True)
    if not np.array_equal(positions, ids):
        raise ValueError("The witness does not cover the requested positions")
    lookup = lookup.reshape(-1, 4)
    node = integer_xyz(source)
    delivered = integer_xyz(output)
    addresses = []
    values = []
    costs = []
    for i, (u, v) in zip(ids.tolist(), xy.tolist()):
        r, c = divmod(i, w)
        p = (int(u), int(v))
        point = delivered(c, r)
        available = original if old[r, c] else expanded
        e = -1
        if backed(available, p):
            measure = distance_squared(source_at(node, *p, 1), point, UNIT)
            e = ceiling(measure, UNIT)
            if e > MICRO // 100:
                e = -1
        addresses.append(p)
        values.append(point)
        costs.append(e)
    result = np.empty(len(lookup), np.int64)
    for t, group in enumerate(lookup.tolist()):
        eps = [costs[i] for i in group]
        if min(eps) < 0:
            result[t] = -1
            continue
        q = [addresses[i] for i in group]
        if any(oriented(q[a], q[b], q[c]) <= 0 for a, b, c in SPLITS):
            result[t] = -2
            continue
        rect = bounds(q)
        if rect[2] - rect[0] >= 8 or rect[3] - rect[1] >= 8:
            result[t] = -3
            continue
        if not covered(expanded, q, rect):
            result[t] = -4
            continue
        x = [values[i] for i in group]
        e = max(max(eps), interior_error(node, q, x, rect))
        for i, j in EDGES:
            e = max(e, edge_error(node, q[i], q[j], x[i], x[j]))
        result[t] = e
    return result, np.asarray(costs, np.int64)
