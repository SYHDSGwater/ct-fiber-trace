"""Input checks and first crossing of a fixed sphere by a piecewise linear path."""

import numpy as np
from ctfiber.io import check_volume


def outside(im, x):
    pts = np.asarray(x)
    return bool(np.any((pts < 0.0) | (pts > np.asarray(im.shape) - 1)))


def pair(im, a, b):
    check_volume(im)
    pair = np.asarray((a, b), float)
    if pair.shape != (2, 3) or not np.isfinite(pair).all():
        raise ValueError("Provide two finite 3D points in array order Z,Y,X")
    if outside(im, pair):
        raise ValueError("A click lies outside the image")
    length = float(np.linalg.norm(pair[1] - pair[0]))
    if length < 1.0:
        raise ValueError("Use two distinct clicks at least 1 voxel apart")
    return pair[0], pair[1], length


def stop(path, origin, radius):
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("Expected a positive radius")
    path = np.asarray(path, float)
    d = path - origin
    ds = np.linalg.norm(d, axis=-1)
    hits = np.flatnonzero(ds >= radius - min(1.0e-8, 0.01 * radius))
    if not hits.size:
        return None
    k = hits[0]
    if k == 0:
        raise ValueError("Outside from start")
    first, step = d[k - 1], d[k] - d[k - 1]
    c = first @ first - radius**2
    a = step @ step
    b = first @ step
    if a == 0.0:
        raise ValueError("Degenerate crossing segment")
    u = (-b + np.sqrt(max(0.0, b**2 - a * c))) / a
    point = path[k - 1] + np.clip(u, 0.0, 1.0) * step
    return np.vstack([path[:k], point])
