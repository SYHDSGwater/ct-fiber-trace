"""Estimate an integer crop for a second render using fixed original landmarks."""

from __future__ import annotations

from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from strip_cost import CROSS


def translated(raw, variant, first_scale, other_scale):
    none = (np.empty(0, np.int64), np.empty((0, 3), np.float32))
    if not np.array_equal(first_scale, other_scale):
        return *none, dict(ok=False, reason="Different scales")
    row, col = raw.valid.shape
    donors = np.flatnonzero(variant.valid)
    source = np.flatnonzero(raw.valid)
    if len(source) < 64 or len(donors) < 64:
        return *none, dict(ok=False, reason="Insufficient landmarks")
    sample = source[np.linspace(0, len(source) - 1, min(len(source), 10001), dtype=np.int64)]
    ref = cKDTree(variant.xyz[variant.valid])
    dist, near = ref.query(raw.xyz.reshape(-1, 3)[sample])
    good = dist <= 0.01
    if good.mean() < 0.95:
        return *none, dict(ok=False, reason="Few matching landmarks")
    shifts = np.array(np.divmod(donors[near[good]], variant.valid.shape[1])) - np.array(
        np.divmod(sample[good], col)
    )
    # Prefer the most frequent displacement. Break ties by row, then column.
    m = Counter(map(tuple, shifts.T))
    best = min(m, key=lambda key: (-m[key], key))
    dy, dx = map(int, best)
    log = dict(
        row_shift=dy, col_shift=dx, matched_sample=m[best], sample_size=len(sample), ok=False
    )
    if m[best] / len(sample) < 0.95:
        return *none, dict(log, reason="Inconsistent offsets")
    if not (0 <= dy <= variant.valid.shape[0] - row and 0 <= dx <= variant.valid.shape[1] - col):
        return *none, dict(log, reason="Incomplete extent")
    window = variant.xyz[dy : dy + row, dx : dx + col]
    available = variant.valid[dy : dy + row, dx : dx + col]
    common = raw.valid & available
    aligned = np.zeros_like(common)
    d = np.linalg.norm(window[common].astype(float) - raw.xyz[common], axis=1)
    aligned[common] = d <= 0.01
    log.update(
        verified=int(aligned.sum()), total=int(raw.valid.sum()), over_one=int((d > 1.0).sum())
    )
    if aligned.sum() < 0.95 * raw.valid.sum():
        return *none, dict(log, reason="Full-grid mismatch")
    bad = ndi.binary_dilation(raw.valid & ~aligned, np.ones((3, 3), bool), iterations=2)
    short = ndi.binary_dilation(aligned, CROSS, iterations=4)
    offered = available & ~raw.valid
    allowed = offered & ~bad & short
    log.update(
        ok=True,
        reason="Anchored",
        new_sites=int(offered.sum()),
        offered=int(allowed.sum()),
        outside=int(variant.valid.sum() - available.sum()),
        near_disagreement=int((offered & bad).sum()),
        too_distant=int((offered & ~bad & ~short).sum()),
    )
    return np.flatnonzero(allowed), window[allowed], log
