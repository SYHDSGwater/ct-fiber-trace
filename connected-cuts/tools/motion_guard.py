"""Extra screens for experiments that change the input geometry.

The original Villa predicate remains the primary test. This module also
checks for strictly positive penetration on overlapping bounding boxes
without the historical near-plane vertex exception. It is a numerical,
not an exact-arithmetic, second opinion on proper intersections.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

TRIANGLES = np.array([[0, 1, 3], [0, 3, 2], [0, 1, 2], [1, 3, 2]])


def indices(shape, quads):
    w = shape[1]
    start = quads + quads // (w - 1)
    return start[..., None] + np.array([0, 1, w, w + 1])


def face_changes(base, result, surviving):
    ids = np.flatnonzero(surviving)
    if not len(ids):
        raise ValueError("No surviving quads")
    low = np.ones(2) * np.inf
    high = np.zeros(2)
    angle = np.zeros(2)
    issue = set()
    unmeasurable = 0
    for off in range(0, len(ids), 25000):
        q = ids[off : off + 25000]
        corners = indices(base.shape, q)

        def normals(points):
            p = points.reshape(-1, 3)[corners].astype(float)
            t = p[:, TRIANGLES, :]
            n = np.cross(t[:, :, 1] - t[:, :, 0], t[:, :, 2] - t[:, :, 0])
            l = np.linalg.norm(n, axis=-1)
            return n / np.maximum(l[:, :, None], 1.0e-20), l

        n, size = normals(base)
        m, other = normals(result)
        tiny = (size <= 1.0e-10) | (other <= 1.0e-10)
        unmeasurable += int(tiny.sum())
        ratio = other / np.maximum(size, 1.0e-20)
        theta = np.rad2deg(np.arccos(np.clip((n * m).sum(2), -1.0, 1.0)))
        bad = tiny | (ratio < 0.8) | (ratio > 1.25) | (theta > 15.0)
        issue.update(q[bad.any(1)].tolist())
        for j in range(2):
            sel = slice(2 * j, 2 * j + 2)
            low[j] = min(low[j], float(ratio[:, sel].min()))
            high[j] = max(high[j], float(ratio[:, sel].max()))
            angle[j] = max(angle[j], float(theta[:, sel].max()))
    return dict(
        eligible_quads=len(ids),
        affected_quads=len(issue),
        degenerate_faces=unmeasurable,
        minimum_area_ratio=low.tolist(),
        maximum_area_ratio=high.tolist(),
        maximum_normal_degrees=angle.tolist(),
    )


def overlapping_boxes(x, support):
    """Yield pairs not excluded by Chebyshev adjacency, regardless of winding."""
    q = np.flatnonzero(support)
    if not len(q):
        return
    corners = indices(x.shape, q)
    positions = x.reshape(-1, 3)[corners].astype(float)
    lo = positions.min(axis=1)
    hi = positions.max(axis=1)
    center = (lo + hi) * 0.5
    radius = np.linalg.norm(hi - center, axis=1)
    tree = cKDTree(center)
    rmax = radius.max() + 1.0e-6
    w = support.shape[1]
    for i in range(0, len(center), 4096):
        stop = min(i + 4096, len(center))
        candidates = tree.query_ball_point(center[i:stop], radius[i:stop] + rmax)
        a = np.repeat(np.arange(i, stop), np.fromiter((len(t) for t in candidates), int))
        b = np.concatenate(candidates).astype(np.int64)
        qa, qb = q[a], q[b]
        ok = (a < b) & ((np.abs(qa // w - qb // w) > 1) | (np.abs(qa % w - qb % w) > 1))
        a, b = a[ok], b[ok]
        inside = (hi[a] >= lo[b]).all(1) & (hi[b] >= lo[a]).all(1)
        if inside.any():
            yield np.column_stack((q[a[inside]], q[b[inside]]))


def depth(a, b):
    """Radius about zero in the difference of two noncoplanar triangles.

    An interior intersection needs positive overlap along both face
    normals and all nonzero edge cross-products. Additional coplanar
    directions are unnecessary for a strictly positive depth test.
    """
    origin = a[:, :1]
    a = a - origin
    b = b - origin
    i = np.roll(a, -1, axis=1) - a
    j = np.roll(b, -1, axis=1) - b
    e = np.cross(i[:, 0], i[:, 1])
    f = np.cross(j[:, 0], j[:, 1])
    candidate = np.cross(i[:, :, None], j[:, None]).reshape(-1, 9, 3)
    axis = np.concatenate([e[:, None], f[:, None], candidate], axis=1)
    scale = np.linalg.norm(axis, axis=2)
    n = axis / np.maximum(1.0e-30, scale[:, :, None])
    u = np.einsum("nkd,nrd->nkr", n, a)
    v = np.einsum("nkd,nrd->nkr", n, b)
    margin = np.minimum(u.max(2) - v.min(2), v.max(2) - u.min(2))
    margin[scale < 1.0e-12] = np.inf
    result = margin.min(axis=1)
    result[(scale[:, :2] <= 1.0e-10).any(1)] = 0.0
    return result


def penetrate(x, support, epsilon=1.0e-7):
    if not 0.0 < epsilon < 0.001:
        raise ValueError("Invalid independent penetration threshold")
    contacts = []
    total = np.zeros(2, int)
    tested = 0
    peak = 0.0
    for batch in overlapping_boxes(x, support):
        for i in range(0, len(batch), 8192):
            pair = batch[i : i + 8192]
            tested += len(pair)
            xyz = x.reshape(-1, 3)[indices(x.shape, pair)].astype(float)
            active = np.zeros(len(pair), bool)
            for d in (0, 1):
                for j in range(2):
                    for k in range(2):
                        a = xyz[:, 0, TRIANGLES[2 * d + j]]
                        b = xyz[:, 1, TRIANGLES[2 * d + k]]
                        amt = depth(a, b)
                        peak = max(peak, float(amt.max()))
                        total[d] += int((amt > epsilon).sum())
                        active |= amt > epsilon
            if active.any():
                contacts.append(pair[active])
    q = np.vstack(contacts) if contacts else np.empty((0, 2), np.int64)
    return q, dict(
        positive_penetration=total.tolist(),
        pairs=len(q),
        tested_boxes=tested,
        maximum_depth=peak,
        threshold=epsilon,
    )
