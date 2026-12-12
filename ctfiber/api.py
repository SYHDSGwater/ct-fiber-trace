"""Point-to-point tracing in an isotropic CT volume, local coordinates in ZYX."""

from __future__ import annotations

import numpy as np

from .registration import estimate, Settings
from .io import check_volume


def validate(volume, clicks):
    check_volume(volume)
    x = np.asarray(clicks, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Provide two or more finite Z,Y,X control points")
    if not np.all((x >= 0) & (x <= np.asarray(volume.shape) - 1)):
        raise ValueError("A control point is outside the CT volume")
    lengths = np.linalg.norm(np.diff(x, axis=0), axis=1)
    if np.any(lengths < 1.0):
        raise ValueError("Consecutive control points must be at least one voxel apart")
    if np.any(lengths > 256.0):
        raise ValueError("Add a control point. Each span must be at most 256 voxels")
    return x


def _fit(volume, p, q, settings, learned):
    if learned:
        from .learned import solve

        return solve(volume, p, q, settings)
    return estimate(volume, p, q, settings)


def trace(volume, start, end, *, settings=Settings(), learned=False):
    """Return one proposed curve in local voxel coordinates, with diagnostics."""
    p, q = validate(volume, [start, end])
    return _fit(volume, p, q, settings, learned)


def trace_chain(volume, clicks, *, settings=Settings(), learned=False):
    """Fit adjacent controls independently, retaining every click exactly."""
    x = validate(volume, clicks)
    spans = [_fit(volume, p, q, settings, learned) for p, q in zip(x[:-1], x[1:])]
    points = np.concatenate([sp.points[:-1] for sp in spans] + [x[-1:]])
    return points, spans
