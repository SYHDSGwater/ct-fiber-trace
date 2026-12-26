"""Predict each open end in isolation. No other endpoints enter the forecast."""

from __future__ import annotations

import math

import numpy as np
from ctfiber.geometry import distances, interpolate
from filament.advance import heads, readout
from filament.runtime import load


def predict(volume, ends, distance, *, backend="torch", views=4, step=24, network=None):
    """Return fixed arclength samples, uncertainties and valid lengths per proposal.

    Each row is one observed fragment in ZYX ending in the gap direction.
    A prefix may be shorter than requested. Missing future samples use the last
    valid point for storage only. They are excluded from matching by the lengths.
    """
    ends = np.asarray(ends, float)
    dims = np.array(volume.shape, float)
    if (ends.ndim != 3 or ends.shape[1:] != (2, 3) or not np.isfinite(ends).all()
            or dims.shape != (3,) or (dims < 2).any()
            or (ends < 0).any() or (ends > dims-1).any()
            or (np.linalg.norm(ends[:, 1]-ends[:, 0], axis=1) < 0.25).any()):
        raise ValueError("Expected in-volume, distinct old and current marks (N, 2, 3)")
    if not 4 <= distance <= 768 or step not in (12, 16, 24, 32) or views not in (1, 2, 4, 8):
        raise ValueError("Check tracking limits")
    net = load("aim", backend) if network is None else network
    samples = np.arange(0, math.ceil(distance / 2) + 1) * 2
    tracks = np.empty((len(ends), len(samples), 6), dtype=np.float32)
    valid = np.empty(len(ends), dtype=np.float32)
    for i, (old, tip) in enumerate(ends):
        line = np.array([old, tip])
        signals = [np.zeros((1, 3))]
        for _ in range(math.ceil(distance / step)):
            a = distances(line)
            if a[-1] - a[1] >= samples[-1]:
                break
            prior = interpolate(line, a, a[-1]-24) if len(line) > 2 else old
            observations = heads(net, volume, prior, line[-1], k=views)
            if min(observations[-1]) <= 1.0e-5:
                break
            points, spread, disagreement, outside, _ = readout(observations, k=views)
            q = points[1:1 + step//2]
            ok = np.all((q >= 0) & (q <= dims-1), axis=1)
            m = int(np.cumprod(ok).sum())
            if m:
                line = np.vstack((line, q[:m]))
                signals.append(np.stack([spread, disagreement, outside], axis=1)[:m])
            if m < len(q):
                break
        arc = distances(line[1:])
        signal = np.vstack(signals)
        if len(signal) > 1:
            signal[0] = signal[1]
        tracks[i] = interpolate(np.hstack((line[1:], signal)), arc, samples)
        valid[i] = min(arc[-1], float(samples[-1]))
    return tracks, valid
