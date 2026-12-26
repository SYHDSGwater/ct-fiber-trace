"""Prototype compatibility functions for development."""
from __future__ import annotations
import numpy as np

from ctfiber.geometry import resample, interpolate, distances
from .profiles import couple, AT, features, norm


def cost(f, version="avg"):
    with np.errstate(invalid="ignore", divide="ignore"):
        d = f["distance"]
        unit = np.sqrt((d + 20) / 84)
        if version == "average":
            return f["avg"] / unit
        if version == "tips":
            return (f["lo_tip"] + f["hi_tip"]) / (2 * unit)
        if version == "core":
            return (f["avg"] + f["lo_tip"] + f["inner"]) / (3 * unit)
        if version == "agreement":
            return (0.4*f["avg"] + 0.25*f["lo_tip"] + 0.2*f["inner"] + 0.15*f["peak"]
                    + 4*f["angle_avg"] + 1.25*f["end_turn"]) / unit
        if version == "tangent":
            return f["deflection"]*6.
        if version == "one":
            return f["left_tip"] / unit
        if version == "mean":
            return f["avg"]
        return f[version]


def weights(f, version="average", radius=2.8, strength=9., sharpness=4.2):
    x = cost(f, version)
    w = np.zeros_like(x)
    ok = np.isfinite(x)
    w[ok] = np.exp(strength - sharpness * np.log1p((x[ok]/radius)**2))
    return w


def interpolate_pair(left, right, track_a, track_b):
    a, b, _, _, ra, rb, *_ = couple(left, right, track_a, track_b)
    x, y = a[:, :, :3], b[:, :, :3]
    k = AT[None, :, None]
    linear = x[:, :1] * (1-k) + y[:, -1:] * k
    shape = x * (1-k) + y * k
    smooth = 3*k**2-2*k**3
    cubic = x * (1-smooth) + y * smooth
    correct_a = x + k * (y[:, -1:] - x[:, -1:])
    correct_b = y + (1-k) * (x[:, :1] - y[:, :1])
    corrected = (correct_a + correct_b) / 2
    wa = 1. / (0.6+a[:, :, 3] + a[:, :, 4] + 10*a[:, :, 5])
    wb = 1. / (0.6+b[:, :, 3] + b[:, :, 4] + 10*b[:, :, 5])
    ca, cb = wa[...,None] * (1-k), wb[...,None] * k
    quality = (ca*x + cb*y) / (ca+cb)
    return {"chord":linear, "blend":shape, "cubic":cubic, "corrected":corrected, "heat":quality}


def paths(p, track, i, j):
    return interpolate_pair(p.left[i], p.right[j], track[i], track[len(p.left)+j])


def quick_errors(estimate, targets):
    # Screening at 65 stations for exploration only.
    def sample(a):
        return resample(a, 65)
    ref = np.stack([sample(q) for q in targets])
    dev = norm(np.stack([sample(q) for q in estimate])-ref)
    return np.stack([dev.mean(1), dev.max(1)], 1)
