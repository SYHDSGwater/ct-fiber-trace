"""Optional CT crop network and registration-guided review metrics."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import softmax

from .geometry import axes, interpolate
from .portable import Network
from .registration import Prediction, estimate

WEIGHTS = Path(__file__).with_name("bridge.npz")
DIGEST = "1329408e0dc30614602cd78ce4bd6c32b1c3ebffd7879eecb79abc3fa76f21d4"
PAD = 4


def crop(image, p, q, *, depth=32, width=24, theta=0.0, mirror=False, jitter=1.0):
    """A standardized CT crop including four additional planes beyond each click."""
    direction = q - p
    frame = axes(direction)
    co, si = math.cos(theta), math.sin(theta)
    frame[1:] = np.array([[co, si], [-si, co]]) @ frame[1:]
    if mirror:
        frame[1] *= -1
    scale = (10 + 0.09375 * np.linalg.norm(direction)) * jitter
    basis = frame[1:] * scale
    t = np.arange(-PAD, depth + PAD, dtype=np.float32) / (depth - 1)
    side = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    base = p + t[:, None] * direction
    # Keep the ROI small even for a multi-terabyte, lazily chunked volume.
    extent = np.abs(basis).sum(axis=0)
    a = np.maximum(0, np.floor(base.min(axis=0) - extent).astype(int))
    b = np.minimum(image.shape, np.ceil(base.max(axis=0) + extent).astype(int) + 1)
    roi = np.asarray(image[tuple(slice(start, stop) for start, stop in zip(a, b))])
    coords = (
        (base - a).astype(np.float32)[:, None, None, :]
        + side[None, :, None, None] * basis[0].astype(np.float32)
        + side[None, None, :, None] * basis[1].astype(np.float32)
    )
    z = map_coordinates(roi, np.moveaxis(coords, -1, 0), mode="nearest", order=1, output=np.float32)
    if not np.all(np.isfinite(z)):
        raise ValueError("Nonfinite CT values near the candidate link")
    z = (z - z.mean()) / max(z.std(), 1e-4)
    return np.clip(z, -3.0, 3.0), base[PAD:-PAD], basis


def portable(path):
    """Read a local tensor archive, never a Python pickle."""
    with np.load(path, allow_pickle=False) as weights:
        params = {name: weights[name] for name in weights.files}
    if any(p.dtype.kind not in "fiu" or not np.isfinite(p).all() for p in params.values()):
        raise ValueError("Unexpected tensor in model")
    return Network(params)


@lru_cache(maxsize=1)
def bundled():
    if not DIGEST or hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Missing or unrecognized CT Fiber Trace weights")
    return portable(WEIGHTS)


def model_estimate(image, p, q, net):
    """Two rolls and a paired reversal at each roll. Return coordinates in ZYX."""
    rev = tuple(p) > tuple(q)
    if rev:
        p, q = q, p
    crops = []
    bases = []
    for angle in (0.0, math.pi / 4):
        z, line, frame = crop(image, p, q, theta=angle)
        crops.extend((z, z[::-1, ::-1, ::-1]))
        bases.extend((frame, -frame))
    basis = np.stack(bases)
    logits, score = net(np.stack(crops))
    prob = softmax(logits / 0.8, axis=-1)
    mean = prob @ net.plane
    var = np.maximum(0.0, prob @ (net.plane**2).sum(-1) - (mean**2).sum(-1))
    displacement = mean @ basis
    within = np.sqrt(var) * np.linalg.norm(basis[:, 0], axis=1)[:, None]
    displacement[1::2] = displacement[1::2, ::-1].copy()
    within[1::2] = within[1::2, ::-1].copy()
    curve = np.clip(line + displacement.mean(axis=0), 0.0, np.asarray(image.shape) - 1)
    curve[[0, -1]] = p, q
    between = np.sqrt(displacement.var(axis=0).sum(axis=-1))
    spread = within.mean(axis=0) + between
    spread[[0, -1]] = 0.0
    if rev:
        curve, spread = curve[::-1].copy(), spread[::-1].copy()
    return curve, spread, float(score.mean())


def combine(image, p, q, registration, net):
    """Use the learned curve only within its supported chord range."""
    if registration.fallback or not 32.0 <= np.linalg.norm(q - p) <= 154.0:
        return registration
    curve, spread, judge = model_estimate(image, p, q, net)
    t = np.linspace(0.0, 1.0, len(curve))
    a = np.linspace(0.0, 1.0, len(registration.points))
    reg = interpolate(registration.points, a, t)
    discrepancy = np.linalg.norm(curve - reg, axis=1)
    priority = spread + 0.25 * discrepancy
    return Prediction(
        curve,
        spread,
        np.interp(t, a, registration.edge_mass),
        log_support=registration.log_support,
        learned_score=judge,
        priority=priority,
    )


def solve(image, p, q, config):
    baseline = estimate(image, p, q, config)
    return combine(image, p, q, baseline, bundled())
