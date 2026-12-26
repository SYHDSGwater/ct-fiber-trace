"""Compatibility of two opposing rollouts in the same 3D coordinates.

Tasks can use a common cut plane or two unstructured lists of ends. No volume
axis or manual references enter these routines. For each candidate, look along
the chord and compare the first arrival at each of 17 transverse stations.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from ctfiber.geometry import unit

AT = np.linspace(0, 1, 17, dtype=np.float64)


def norm(a):
    return np.linalg.norm(a, axis=-1)


def stations(track, tip, direction, distance):
    """First arrivals. A missed plane uses the furthest achieved progress."""
    progress = np.einsum("ijk,ik->ij", track[:, :, :3] - tip[:, None], direction)
    progress[:, 0] = 0.
    furthest = np.argmax(progress, axis=1)
    row = np.arange(len(track))
    cap = progress[row, furthest]
    # Use the first segment bracket of each requested station, including
    # nonmonotone trajectories. Ignore tiny negative values at the seed.
    t = distance[:, None] * AT
    indices = np.empty((len(track), len(AT)), int)
    for i in range(len(AT)):
        indices[:, i] = (progress >= t[:, i:i+1]).argmax(1)
    missed = t > cap[:, None]
    upper = np.where(missed, furthest[:, None], indices)
    lower = np.maximum(upper-1, 0)
    r = row[:, None]
    s, e = progress[r, lower], progress[r, upper]
    fraction = np.clip((t - s) / np.maximum(e - s, 1.e-9), 0., 1.)
    fraction[missed] = 1.
    data = track[r, lower] * (1-fraction[..., None]) + track[r, upper] * fraction[..., None]
    data[:, 0, :3] = tip
    arc = 2*(lower + fraction * (upper-lower))
    return data, arc, np.clip(cap / distance, 0, 1)


def couple(left, right, track_a, track_b):
    p, q = left[:, 1], right[:, 1]
    h, k = unit(p-left[:, 0]), unit(right[:, 0]-q)
    chord = q - p
    distance = norm(chord)
    direction = unit(chord)
    a, sa, ra = stations(track_a, p, direction, distance)
    b, sb, rb = stations(track_b, q, -direction, distance)
    return (a, b[:, ::-1], sa, sb[:, ::-1], ra, rb, h, k, direction, distance)


def measurements(left, right, track_a, track_b):
    a, b, sa, sb, ra, rb, h, k, d, l = couple(left, right, track_a, track_b)
    x = a[:, :, :3]
    y = b[:, :, :3]
    diff = norm(x - y)
    ang_a, ang_b = norm(h-d), norm(k-d)
    dx = unit(x[:, 4:]-x[:, :-4])
    dy = unit(y[:, 4:]-y[:, :-4])
    slopes = norm(dx-dy)
    dip = np.abs(sa+sb-l[:, None])
    wa = a[:, :, 3] + a[:, :, 4] + 15*a[:, :, 5]
    wb = b[:, :, 3] + b[:, :, 4] + 15*b[:, :, 5]
    ua, ub = wa[:, :9], wb[:, 8:]
    bend = norm(h-k)
    # Energy surrogate of a cubic Hermite curve with fixed unit edge tangents.
    def summarize(c):
        return c.mean(1)
    def best(c):
        return c.min(1)
    def worst(c):
        return c.max(1)
    return {
        "distance": l,
        "deflection": np.sqrt(3 * norm(h+k-2*d)**2 + bend**2),
        "bend": bend,
        "easy_angle": np.minimum(ang_a, ang_b),
        "hard_angle": np.maximum(ang_a, ang_b),
        "reach_min": np.minimum(ra, rb),
        "reach_max": np.maximum(ra, rb),
        "lo_tip": np.minimum(diff[:, 0], diff[:, -1]),
        "hi_tip": np.maximum(diff[:, 0], diff[:, -1]),
        "left_tip": diff[:, -1],
        "right_tip": diff[:, 0],
        "avg": summarize(diff),
        "mid": diff[:, 8],
        "near": best(diff[:, 4:13]),
        "peak": worst(diff),
        "inner": summarize(diff[:, 4:13]),
        "side_min": np.minimum(summarize(diff[:, :9]), summarize(diff[:, 8:])),
        "side_max": np.maximum(summarize(diff[:, :9]), summarize(diff[:, 8:])),
        "angle_min": best(slopes[:, 3:-3]),
        "angle_max": worst(slopes[:, 3:-3]),
        "angle_avg": summarize(slopes),
        "arc": summarize(dip) / l,
        "arc_max": worst(dip) / l,
        "heat_low": np.minimum(summarize(ua), summarize(ub)),
        "heat_high": np.maximum(summarize(ua), summarize(ub)),
        "heat_worst": np.maximum(worst(ua), worst(ub)),
        "heat_early": (summarize(wa[:, :4])+summarize(wb[:, -4:]))/2,
        "heat_all": (summarize(wa)+summarize(wb))/2,
        "start_turn": norm(unit(x[:, 3]-x[:, 0])-h) + norm(unit(y[:, -1]-y[:, -4])-k),
        "end_turn": norm(unit(x[:, -1]-x[:, -4])-k) + norm(unit(y[:, 3]-y[:, 0])-h),
    }


def features(left, right, track, max_distance, chunk=512):
    """Dense matrices indexed by open ends. +inf means outside the candidate set."""
    if len(track) != len(left) + len(right):
        raise ValueError("Expected one rollout per stub, left bank first")
    length = cdist(left[:, 1], right[:, 1])
    ii, jj = np.nonzero((length >= 1.0) & (length <= max_distance))
    out = {}
    for start in range(0, max(1, len(ii)), chunk):
        i, j = ii[start:start+chunk], jj[start:start+chunk]
        values = measurements(left[i], right[j], track[i], track[len(left)+j])
        for name, v in values.items():
            if name not in out:
                out[name] = np.full(length.shape, np.inf)
            out[name][i, j] = v
    return out
