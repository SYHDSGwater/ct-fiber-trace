"""Paired per-tree errors in voxels. Do not use these metrics inside tracing."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .geometry import resample, distances


def errors(estimate, reference):
    estimate = np.asarray(estimate)
    if (
        estimate.ndim != 2
        or estimate.shape[1] != 3
        or len(estimate) < 2
        or not np.isfinite(estimate).all()
    ):
        raise ValueError("Expected at least two finite 3D points")
    n = max(3, round(distances(reference)[-1] * 2) + 1)
    pred = resample(estimate, n)
    ref = resample(reference, n)
    dev = np.linalg.norm(pred - ref, axis=1)[1:-1]
    # Approximate closest-curve metric. Both curves include endpoints and are
    # sampled at <=0.5-voxel intervals. Oversampling prevents phase artifacts.
    m = max(3, int(np.ceil(distances(estimate)[-1] * 2)) + 1)
    dense = resample(estimate, m)
    fwd = cKDTree(dense).query(ref[1:-1])[0]
    rev = cKDTree(ref).query(dense[1:-1])[0]
    return dict(
        error=float(dev.mean()),
        max_error=float(dev.max()),
        symmetric=float((fwd.mean() + rev.mean()) / 2),
        over4=int(dev.mean() > 4),
        length=float(distances(estimate)[-1]),
    )
