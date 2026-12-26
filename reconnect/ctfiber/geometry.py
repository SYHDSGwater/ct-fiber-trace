"""Geometry primitives. Positions are voxel centers, in array order."""

from __future__ import annotations

import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def axes(direction):
    """Stable, right-handed orthonormal frame with the given first axis."""
    u = unit(direction)
    if u.shape != (3,) or not np.all(np.isfinite(u)) or np.linalg.norm(u) < 0.999:
        raise ValueError("Expected a finite nonzero 3-vector")
    v = unit(np.cross(u, np.eye(3)[np.argmin(np.abs(u))]))
    return np.stack([u, v, np.cross(u, v)])


def distances(x):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]


def interpolate(x, arc, at):
    return np.stack([np.interp(at, arc, col) for col in x.T], axis=-1)


def resample(x, n):
    """Place n samples uniformly along a polyline, including its endpoints."""
    arc = distances(x)
    return interpolate(x, arc, np.linspace(0.0, arc[-1], n))


def hermite(p, q, left, right, n=129):
    """Cubic with chord-length speed and two external tangent estimates."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (
        (1 - 3 * t * t + 2 * t**3) * p
        + (3 * t * t - 2 * t**3) * q
        + np.linalg.norm(q - p) * (t * (1 - t) ** 2 * unit(left) - t * t * (1 - t) * unit(right))
    )


def review_section(curve, spans):
    """Return an interior, roughly one-voxel section index and total section count."""
    p, q = curve[0], curve[-1]
    squared = np.sum((q - p) ** 2)
    count = max(3, int(round(np.sqrt(squared))) + 1)
    values = np.concatenate([s.review[:-1] for s in spans] + [np.zeros(1)])
    mark = int(np.argmax(values)) if values.max() > 0 else len(curve) // 2
    t = (curve[mark] - p) @ (q - p) / squared
    return int(np.clip(round(t * (count - 1)), 1, count - 2)), count
