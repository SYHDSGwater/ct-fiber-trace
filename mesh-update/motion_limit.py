"""Optional CT-distance limit. Apply before the local geometric backtracking."""

from __future__ import annotations

import numpy as np

from mesh_update import Applied, apply


def travel(a, b):
    """Measure float32 endpoints in double precision."""
    return np.linalg.norm(
        np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64), axis=-1
    )


def limit_motion(a, b, radius):
    """Clamp individual world-space moves and recheck at storage precision.

    Invalid coordinates of -1 must be identical in both grids. Grid masks
    and data types are checked by the caller. A and B may also be flat arrays.
    """
    if (
        a.shape != b.shape
        or a.ndim < 2
        or a.shape[-1] != 3
        or a.dtype != np.float32
        or b.dtype != np.float32
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not np.isfinite(radius)
        or radius <= 0
        or isinstance(radius, (bool, np.bool_))
    ):
        raise ValueError("Need float32 coordinates and a positive finite motion limit")
    dist = travel(a, b)
    w = np.ones(a.shape[:-1], np.float32)
    clipped = dist > float(radius)
    out = b.copy()
    if not clipped.any():
        return out, w
    initial = a[clipped].astype(float)
    delta = b[clipped].astype(float) - initial
    step = float(radius) / dist[clipped]
    # Try the exact boundary, then retreat beyond the ulp at this grid scale.
    next_point = (initial + step[:, None] * delta).astype(np.float32)
    outside = travel(initial, next_point) > radius
    if outside.any():
        error = 2.0 * np.linalg.norm(np.abs(np.spacing(next_point[outside])), axis=1)
        scaled = np.maximum(float(radius) - error.astype(float), 0.0) / dist[clipped][outside]
        step[outside] = scaled
        next_point[outside] = (initial[outside] + scaled[:, None] * delta[outside]).astype(
            np.float32
        )
    bad = travel(initial, next_point) > radius
    if bad.any():
        next_point[bad] = initial[bad]
        step[bad] = 0.0
    out[clipped] = next_point
    w[clipped] = np.minimum(step.astype(np.float32), np.nextafter(np.float32(1), np.float32(0)))
    if np.any(travel(a, out) > radius):
        raise ArithmeticError("Motion limit exceeded after rounding")
    return out, w


def bounded_update(a, b, valid, step, limit, lock=None):
    """Limit proposal motion and then check the edited triangles."""
    capped, ratio = limit_motion(a, b, limit)
    initial_lock = np.zeros_like(valid) if lock is None else np.asarray(lock)
    if initial_lock.shape != valid.shape or initial_lock.dtype != bool:
        raise ValueError("Expected a boolean operator mask on the aligned grid")
    extra = np.zeros_like(valid)
    # If blending itself rounds out of bounds, lock that location to A and
    # re-apply all checks. Never change a vertex after geometric verification.
    for _ in range(3):
        result = apply(a, capped, valid, step, initial_lock | extra)
        moved = travel(a, result.points)
        bad = valid & (moved > limit)
        if not bad.any():
            break
        extra |= bad
    else:
        raise ArithmeticError("Could not enforce motion at float32 export precision")
    report = dict(result.report)
    report["motion_limit"] = float(limit)
    report["limited_vertices"] = int(np.count_nonzero(valid & (ratio < 1.0)))
    report["extra_rounding_locks"] = int(extra.sum())
    report["operator_sites"] = int(initial_lock.sum())
    report["motion_reference"] = (
        "Before clipping. The proposal geometry section describes the limited input."
    )
    report["limited_exact"] = report["proposal_exact"]
    report["limited_exact_fraction"] = report["proposal_exact_fraction"]
    orig = travel(a, b)[valid]
    actual = moved[valid]
    uniform = np.all(result.points[valid] == b[valid], axis=1)
    report.update(
        proposal_exact=int(uniform.sum()),
        proposal_exact_fraction=float(uniform.mean()),
        requested_moves=int(np.count_nonzero(orig)),
        requested_moves_exact=int(uniform[orig > 0].sum()),
        proposed_mean_shift=float(orig.mean()),
        retained_shift_fraction=float(actual.sum() / orig.sum()) if orig.max() > 0 else None,
    )
    return Applied(result.points, result.weight * ratio, result.reasons, report)
