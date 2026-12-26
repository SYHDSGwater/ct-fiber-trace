"""Second image check. Compute a corridor about each plausible agreement."""

from __future__ import annotations
import numpy as np

from ctfiber.geometry import resample, distances
from filament.link import tube, FlatImage
from filament.runtime import load

from .profiles import norm
from .scores import cost, interpolate_pair


def shortlist(f):
    return (cost(f, "average") <= 12.0) & (f["reach_min"] >= 0.55) & (f["distance"] <= 384.)


def corridor(image, base, backend="numpy", *, theta=0., r=6, smooth=9.0):
    """Endpoint-conditioned marginal path in a narrow transported chart."""
    reverse = tuple(base[0]) > tuple(base[-1])
    seed = base[::-1].copy() if reverse else base
    net = load("field", backend)
    if not np.all(np.isfinite(seed)) or distances(seed)[-1] > 640.:
        return None
    try:
        fit = tube(image, seed, net, theta=theta, r=r, smooth=smooth)
    except FlatImage:
        return None
    except ValueError as e:
        if str(e) != "curve folded":
            raise
        return None
    if reverse:
        fit.points = fit.points[::-1].copy()
        fit.spread = fit.spread[::-1].copy()
    return fit


def assess(image, starts, ends, tracks, f, backend="numpy", mask=None):
    """Return one row per plausible candidate. Selected without reference labels."""
    i, j = np.nonzero(shortlist(f) if mask is None else mask)
    curves = interpolate_pair(starts[i], ends[j], tracks[i], tracks[len(starts)+j])
    for k, (a, b) in enumerate(zip(i, j)):
        base = curves["blend"][k]
        fit = corridor(image, base, backend)
        seed = resample(base, 65)
        if fit is None:
            yield a, b, seed, np.array([999.,999.,999.,999.,999.,999.,1.])
            continue
        other = resample(fit.points, 65)
        diff = norm(seed - other)
        yield a, b, other, np.array([
            -fit.log_support, np.mean(fit.spread), np.max(fit.spread),
            np.mean(diff), np.max(diff), np.max(fit.edge_mass), 0.
        ])
