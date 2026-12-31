"""Measure how much of each traced fiber stays near the same piece of chart.

The index uses the coordinate frame of the traces. Each assignment names a
quad, not a vertex. Require both triangulations independently. Masks cannot
reassign a point once a comparison is in progress.
"""

from __future__ import annotations
import numpy as np
from numba import njit
from overlap import distance2

PITCH = 2.4
RADIUS = 80.0 / PITCH
BIN = 128.0
RADII = (20.0, 40.0, 80.0)


def to_high(xyz, registration):
    """Map a lower resolution grid into the XYZ frame of the curves."""
    t = np.asarray(registration, dtype=float)
    if t.shape != (3, 4) or not np.isfinite(t).all():
        raise ValueError("Expected a 3 by 4 affine registration")
    result = np.empty_like(xyz, dtype=np.float64)
    inv = np.linalg.inv(t[:, :3])
    for i in range(0, len(result), 64):
        result[i : i + 64] = (xyz[i : i + 64].astype(float) - t[:, 3]) @ inv.T
    return result


@njit
def _lookup(xyz, ok, points, first, shape, origin, radius):
    """Visit eligible quads in row-major order and retain the first tie."""
    nz, ny, nx = shape
    best = np.full((len(points), 2), np.inf)
    tags = np.full((len(points), 2), -1, np.int32)
    corners = np.empty((4, 3), np.float64)
    lower = np.empty(3, np.float64)
    upper = np.empty(3, np.float64)
    lo = np.empty(3, np.int64)
    hi = np.empty(3, np.int64)
    limit = radius * radius
    for i in range(ok.shape[0]):
        for j in range(ok.shape[1]):
            if not ok[i, j]:
                continue
            q = i * ok.shape[1] + j
            for axis in range(3):
                low = 1.0e25
                high = -1.0e25
                for corner in range(4):
                    val = xyz[i + corner // 2, j + corner % 2, axis]
                    corners[corner, axis] = val
                    low = min(low, val)
                    high = max(high, val)
                lower[axis] = low - radius - 1.0e-7
                upper[axis] = high + radius + 1.0e-7
                lo[axis] = max(0, int(np.floor((lower[axis] - origin[axis]) / BIN)))
                hi[axis] = min(
                    shape[2 - axis] - 1, int(np.floor((upper[axis] - origin[axis]) / BIN))
                )
            if lo[0] > hi[0] or lo[1] > hi[1] or lo[2] > hi[2]:
                continue
            for z in range(lo[2], hi[2] + 1):
                for y in range(lo[1], hi[1] + 1):
                    base = (z * ny + y) * nx
                    for k in range(first[base + lo[0]], first[base + hi[0] + 1]):
                        p = points[k]
                        if (
                            p[0] < lower[0]
                            or p[0] > upper[0]
                            or p[1] < lower[1]
                            or p[1] > upper[1]
                            or p[2] < lower[2]
                            or p[2] > upper[2]
                        ):
                            continue
                        a, b, c, d = corners[0], corners[1], corners[2], corners[3]
                        e0 = min(distance2(p, a, b, d), distance2(p, a, d, c))
                        e1 = min(distance2(p, a, b, c), distance2(p, b, d, c))
                        if e0 <= limit and e0 < best[k, 0]:
                            best[k, 0] = e0
                            tags[k, 0] = q
                        if e1 <= limit and e1 < best[k, 1]:
                            best[k, 1] = e1
                            tags[k, 1] = q
    return best, tags


class TraceIndex:
    def __init__(self, points):
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) == 0
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected a nonempty XYZ series")
        if len(points) > 100000000 or np.max(np.abs(points)) > 1.0e8:
            raise ValueError("Trace set too large")
        self.origin = np.floor(points.min(0) / BIN) * BIN
        ids = np.floor((points - self.origin) / BIN).astype(np.int64)
        self.shape = tuple(int(k + 1) for k in ids.max(0)[::-1])
        nz, ny, nx = self.shape
        if nx * ny * nz > 100000000:
            raise ValueError("Index too large")
        grid = (ids[:, 2] * ny + ids[:, 1]) * nx + ids[:, 0]
        self.order = np.argsort(grid, kind="stable")
        self.points = np.ascontiguousarray(points[self.order], dtype=np.float64)
        bins, count = np.unique(grid, return_counts=True)
        self.first = np.zeros(nx * ny * nz + 1, np.int32)
        self.first[1 + bins] = count
        np.cumsum(self.first, out=self.first, dtype=np.int32)

    def assign(self, xyz, ok, radius=RADIUS):
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Bad proximity radius")
        if xyz.ndim != 3 or xyz.shape[2] != 3 or ok.shape != (xyz.shape[0] - 1, xyz.shape[1] - 1):
            raise ValueError("Vertex and quad arrays differ")
        if ok.dtype != bool or ok.size >= 2**31:
            raise ValueError("Unsupported eligibility grid")
        for i, j in np.ndindex(2, 2):
            q = xyz[i : i + ok.shape[0], j : j + ok.shape[1]]
            if not np.isfinite(q[ok]).all() or np.any(abs(q[ok]) > 1.0e8):
                raise ValueError("Non-finite or out-of-domain vertex on a selected quad")
        dist, tags = _lookup(xyz, ok, self.points, self.first, self.shape, self.origin, radius)
        good = np.flatnonzero(np.all(tags >= 0, axis=1))
        rows = good[np.argsort(self.order[good])]
        return self.order[rows], tags[rows], np.sqrt(dist[rows]) * PITCH


def links(x, index):
    if index.ndim != 1 or index[0] != 0 or index[-1] != len(x) or np.any(np.diff(index) <= 0):
        raise ValueError("Malformed curve boundaries")
    step = np.zeros(len(x), float)
    step[1:] = np.linalg.norm(x[1:] - x[:-1], axis=1)
    step[index[:-1]] = 0.0
    step[step > 12.0] = 0.0
    return step * PITCH


def trace_steps(identifiers, faces, both, step, shape):
    """Return endpoint indices for steps and four required quad indices."""
    if len(identifiers) != len(faces) or len(both) != len(faces):
        raise ValueError("Missing assignments")
    if (len(identifiers) and (identifiers.min() < 0 or identifiers.max() >= len(step))) or np.any(
        np.diff(identifiers) <= 0
    ):
        raise ValueError("Expected increasing trace positions")
    width = shape[1]
    if len(faces) and (faces.min() < 0 or faces.max() >= shape[0] * width):
        raise ValueError("Quad outside grid")
    pair = (np.diff(identifiers) == 1) & (step[identifiers[1:]] > 0)
    for axis in (faces // width, faces % width):
        pair &= (np.abs(np.diff(axis, axis=0)) <= 1).all(1)
    use = np.flatnonzero(pair) + 1
    q = np.column_stack([faces[use - 1], faces[use]])
    r = np.maximum(both[use].max(axis=1), both[use - 1].max(axis=1))
    return identifiers[use], q, r


def keep_steps(assignments, step, masks):
    shape = next(iter(masks.values())).shape
    ids, q, r = trace_steps(*assignments, step, shape)
    support = {}
    for k, v in masks.items():
        if v.shape != shape or v.dtype != bool:
            raise ValueError("Inconsistent masks")
        keep = v.ravel()[q].all(1)
        support[k] = [(ids[keep & (r <= dist)]).astype(np.int32) for dist in RADII]
    return support


@njit
def longest(ends, step, index):
    output = np.zeros(len(index) - 1, np.float64)
    k = 0
    total = 0.0
    last = -2
    for j in ends:
        while j >= index[k + 1]:
            k += 1
            total = 0.0
        if j != last + 1:
            total = 0.0
        total += step[j]
        output[k] = max(output[k], total)
        last = j
    return output
