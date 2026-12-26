"""Generate a proposed continuation using two points in the observed prefix."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.special import expit, logsumexp, softmax
from ctfiber.geometry import distances, interpolate, unit
from .bounds import outside, pair, stop
from .cap import view, SCALE, SEED, AHEAD, RANGE
from .runtime import load

STRIDE = 24
THRESHOLD = 3.5


def heads(net, ct, a, p, k=4):
    # Counter-rotations, including reflected examples.
    choices = [
        (0.0, False),
        (np.pi / 4, True),
        (-np.pi / 2, True),
        (np.pi * 0.75, False),
        (np.pi, True),
        (-np.pi * 0.75, False),
        (np.pi * 0.5, False),
        (-np.pi * 0.25, True),
    ]
    crops, frames, stdev = zip(*(view(ct, a, p, phi, mir) for phi, mir in choices[:k]))
    score = net(np.stack(crops))
    return score, np.stack(frames), net.plane, p, stdev


def readout(data, k=4, *, temp=0.7):
    score, basis, plane, p, _ = data
    score = score[:k]
    basis = basis[:k]
    lost = expit(-logsumexp(score, axis=2))
    probs = softmax(score / temp, axis=2)
    mean = probs @ plane
    sc = SCALE[SEED + 1 : SEED + 1 + AHEAD]
    spread = np.sqrt(np.maximum(0.0, probs @ (plane**2).sum(-1) - (mean**2).sum(-1))) * sc
    offset = (mean @ basis[:, 1:]) * sc[:, None]
    disp = offset.mean(0)
    between = np.sqrt(offset.var(0).sum(1))
    magnitude = np.linalg.norm(disp, axis=1)
    disp *= np.minimum(1.0, 0.93 * RANGE / np.maximum(0.001, magnitude))[:, None]
    forward = np.sqrt(np.maximum(0.0, RANGE**2 - (disp**2).sum(-1)))
    curve = np.vstack([p, p + disp + forward[:, None] * basis[0, 0]])
    return curve, spread.mean(0), between, lost.mean(0), magnitude / RANGE


@dataclass
class Forecast:
    points: np.ndarray
    previous: np.ndarray
    radius: float
    uncertainty: np.ndarray
    spread: np.ndarray
    disagreement: np.ndarray
    off_axis: np.ndarray
    risk: float
    reached: bool
    outside: bool
    low_contrast: bool

    @property
    def eligible(self):
        return self.reached and not self.outside and not self.low_contrast

    @property
    def suggested(self):
        return self.eligible and self.risk <= THRESHOLD

    @property
    def reason(self):
        if self.low_contrast:
            return "No CT contrast"
        if self.outside:
            return "Leaves the CT volume"
        if not self.reached:
            return "Radius was not reached"
        if not self.suggested:
            return "Uncertain continuation"
        return ""

    @property
    def inspect(self):
        return 1 + int(np.argmax(self.uncertainty[1:]))


def rollout(im, a, p, max_radius, net, stride):
    """Re-center the next chart on the prediction. Never use the reference path."""
    trail = np.array([a, p], float)
    stats = np.zeros((1, 4))
    blank = np.zeros(1, bool)
    origin = p.copy()
    for step in range(int(np.ceil((max_radius + 32) / stride))):
        data = heads(net, im, a, p)
        if min(data[-1]) <= 1.0e-5:
            # A straight placeholder can be visualized. Always force review.
            dest = p + unit(p - a) * (max_radius * 2.0 + 1.0)
            trail = np.vstack([trail, dest])
            stats = np.vstack([stats, [100.0, 0.0, 0.0, 1.0]])
            blank = np.r_[blank, True]
            break
        curve, s, g, b, _ = readout(data)
        n = stride // 2
        trail = np.vstack([trail, curve[1 : n + 1]])
        score = s + g + 15.0 * b
        stats = np.vstack([stats, np.column_stack([score, s, g, b])[:n]])
        blank = np.r_[blank, np.zeros(n, bool)]
        if np.linalg.norm(trail[1:] - origin, axis=1).max() >= max_radius - 1.0e-8 or outside(
            im, trail
        ):
            break
        p = trail[-1]
        arc = distances(trail)
        a = interpolate(trail, arc, arc[-1] - 24.0)
    return trail[1:], stats, blank


def section(im, old, raw, radius, stride):
    path, values, blank = raw
    # Truncate each query at its own compute budget, even in a batch.
    cap = 1 + math.ceil((radius + 32) / stride) * (stride // 2)
    path = path[:cap]
    cut = stop(path, path[0], radius)
    reached = cut is not None
    if not reached:
        cut = path
    n = len(cut)
    risk, s, g, b = values[:n].T
    # Use the outer bracketing sample for the fractional final step.
    gate = float(risk[1:].mean() + 0.45 * risk[1:].max())
    return Forecast(
        cut, old, radius, risk, s, g, b, gate, reached, outside(im, cut), bool(blank[:n].any())
    )


def forecasts(im, previous, current, radii=(32, 64, 96, 128), *, backend="numpy", stride=STRIDE):
    """Generate nested proposals with bounded sampling cost on a lazy ZYX volume."""
    a, p, _ = pair(im, previous, current)
    rr = tuple(float(r) for r in radii)
    if not rr or not all(1.0 <= r <= 128.0 for r in rr):
        raise ValueError("Use radii between 1 and 128 voxels")
    if stride not in (16, 24, 32, 48, 64):
        raise ValueError("Unsupported step size")
    if type(stride) is not int:
        raise ValueError("Expected an integer step size")
    raw = rollout(im, a, p, max(rr), load("aim", backend), stride)
    return {r: section(im, a, raw, r, stride) for r in rr}


def forecast(im, previous, current, radius=64, *, backend="numpy"):
    """Two prefix clicks are used. No target point or target direction is supplied."""
    return forecasts(im, previous, current, [radius], backend=backend)[float(radius)]
