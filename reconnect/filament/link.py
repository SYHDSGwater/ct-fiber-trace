"""Connect two known locations, comparing straight and transported section grids."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import softmax, log_softmax, logsumexp
from scipy.ndimage import map_coordinates, gaussian_filter1d
from ctfiber import registration as reg
from ctfiber.geometry import axes, distances, interpolate, unit, resample
from .bounds import pair
from .lattice import K, P, PX, raster, neighbor
from .runtime import load


class FlatImage(ValueError):
    """No evidence is available from this CT crop."""


def pullback(im, xyz):
    """Read only local slabs, including on a lazy chunked volume."""
    out = np.empty(xyz.shape[:-1], np.float32)
    for start in range(0, len(xyz), 24):
        region = slice(start, start + 24)
        query = xyz[region]
        lo = np.clip(np.floor(query.min((0, 1, 2))).astype(int) - 1, 0, np.asarray(im.shape) - 1)
        hi = np.clip(np.ceil(query.max((0, 1, 2))).astype(int) + 2, lo + 1, im.shape)
        piece = np.asarray(im[tuple(slice(i, j) for i, j in zip(lo, hi))])
        map_coordinates(
            piece, np.moveaxis(query - lo, -1, 0), order=1, mode="nearest", output=out[region]
        )
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite CT values")
    return out


@lru_cache(maxsize=10)
def ids(width):
    g, j, m, n = neighbor(width)
    rev = (K - 1 - np.arange(K))[:, None] * len(g) + n
    return g - width // 2, j, m, n, rev


def potentials(outputs, width, weight=1.0, valid=None):
    a, b, u = np.split(outputs, [K, 2 * K], axis=1)
    g, j, m, src, rev = ids(width)
    prior = -0.55 * (j**2).sum(-1, keepdims=True).astype(np.float32)
    af = log_softmax(8 * np.tanh(a / 8) + prior, axis=1)
    bf = log_softmax(8 * np.tanh(b / 8) + prior, axis=1)
    node = weight * 1.5 * np.tanh(u / 3.0)
    if valid is not None:
        node = np.where(valid[:, None], node, np.float32(-1e9))
    fwd = (af[:-1] + node[:-1]).reshape(len(a) - 1, -1)[:, rev]
    links = (fwd + bf[1:] + node[1:]) * 0.5
    links[:, ~m] = -1.0e9
    return links


def posterior(phi, width, temp=1.0):
    g, j, m, src, rev = ids(width)
    n, h = len(phi) + 1, width * width
    fwd = np.full((n, h), -1e10)
    bwd = fwd.copy()
    fwd[0, h // 2] = 0.0
    bwd[-1, h // 2] = 0.0

    def step(logit):
        top = logit.max(0)
        return top + np.log(np.exp(logit - top).sum(0))

    for t in range(n - 1):
        fwd[t + 1] = step(phi[t] / temp + fwd[t, src])
    for t in range(n - 2, -1, -1):
        scores = phi[t].ravel()[rev] / temp + bwd[t + 1, src]
        scores[~m] = -1e9
        bwd[t] = step(scores)
    p = softmax(fwd + bwd, axis=1)
    mean = p @ g
    var = p @ (g**2).sum(-1) - (mean**2).sum(1)
    spread = np.sqrt(np.maximum(var, 0.0))
    support = fwd[-1, h // 2] - 0.5 * (logsumexp(fwd[-1]) + logsumexp(bwd[0]))
    edge = p[:, np.abs(g).max(1) == width // 2].sum(1)
    if not abs(bwd[0, h // 2] - fwd[-1, h // 2]) < 0.001:
        raise ArithmeticError("Inconsistent chain partition functions")
    return mean, spread, float(support), edge


def state(im, p, q, net, pitch=4.0, px=PX, theta=0.0, window=None, reverse=False):
    if reverse:
        p, q = q, p
    length = np.linalg.norm(q - p)
    n = max(3, int(round(length / pitch)) + 1)
    c, s = np.cos(theta), np.sin(theta)
    frame = np.array([[c, s], [-s, c]]) @ axes(q - p)[1:] * px
    if window is None:
        window = int(np.clip(round((length * 0.126 + 6) / px), 7, 26))
    width = 2 * window + 1
    xyz = np.linspace(p, q, n)
    grid = ids(width)[0] @ frame
    domain = xyz[:, None, :] + grid
    valid = np.all((domain >= 0) & (domain <= np.asarray(im.shape) - 1), axis=-1)
    valid[:, width**2 // 2] = True
    z = raster(im, p, q, n, width, frame)
    if z.max() == z.min():
        raise FlatImage("No CT contrast")
    out = net(z)
    return out, width, xyz, frame, valid


def trace(state, weight=1.0, temp=1.0):
    out, width, xyz, frame, valid = state
    phi = potentials(out, width, weight, valid)
    mean, sd, log_support, edge = posterior(phi, width, temp)
    points = xyz + mean @ frame
    points[[0, -1]] = xyz[[0, -1]]
    return reg.Prediction(
        points=points, spread=sd * np.linalg.norm(frame[0]), log_support=log_support, edge_mass=edge
    )


def transported(tangents, theta):
    tangent = tangents[0]
    c, s = np.cos(theta), np.sin(theta)
    b = np.array([[c, s], [-s, c]]) @ axes(tangent)[1:]
    bases = [b]
    for t in tangents[1:]:
        if np.dot(tangent, t) < -0.98:
            raise ValueError("curve folded")
        # Parallel transport along the shorter great-circle arc.
        b = b - np.outer(b @ t, (tangent + t) / (1.0 + tangent @ t))
        tangent = t
        bases.append(b)
    return np.array(bases)


def tube(im, points, net, pitch=4.0, px=PX, theta=np.pi / 4, r=9, smooth=15.0):
    arc = distances(points)
    length = arc[-1]
    n = int(max(3, round(length / pitch) + 1))
    ds = length / (n - 1)
    target = np.linspace(0, length, 2 * n - 1)
    line = interpolate(points, arc, target)
    # Linear padding preserves both endpoints under smoothing.
    k = max(2 * P, 1 + int(4 * smooth / ds * 2))
    extended = np.pad(line, ((k, k), (0, 0)), mode="reflect", reflect_type="odd")
    filtered = gaussian_filter1d(extended, smooth / ds * 2, axis=0, truncate=4.0)
    baseline = filtered[k : k + len(target)].copy()
    # Denoise along arc length, then equalize sampling in the smoothed chart.
    baseline[[0, -1]] = points[[0, -1]]
    length = distances(baseline)[-1]
    n = int(max(3, round(length / pitch) + 1))
    centers = resample(baseline, 2 * n - 1)
    charts = np.pad(centers, ((2 * P, 2 * P), (0, 0)), mode="reflect", reflect_type="odd")
    tangents = unit(np.gradient(charts, axis=0))
    frames = transported(tangents, theta) * px
    gr = ids(2 * r + 1)[0]
    coarse = centers[::2]
    planes = frames[2 * P : -2 * P : 2]
    coords = coarse[:, None, :] + gr @ planes
    valid = np.all((coords >= 0) & (coords <= np.asarray(im.shape) - 1), axis=-1)
    valid[:, len(gr) // 2] = True
    side = np.arange(-2 * (r + P), 2 * (r + P) + 1) / 2
    grid = np.stack(np.meshgrid(side, side, indexing="ij"), axis=-1)
    xyz = charts[:, None, None, :] + np.einsum("ijk,lkm->lijm", grid, frames)
    ct = pullback(im, xyz)
    if ct.max() == ct.min():
        raise FlatImage("No CT contrast in refined crop")
    ct = np.clip((ct - ct.mean()) / max(ct.std(), 1e-5), -3.0, 3.0)
    raw = net(ct)
    phi = potentials(raw, r * 2 + 1, 1.0, valid)
    mean, sd, score, mass = posterior(phi, r * 2 + 1)
    curve = coarse + np.einsum("ni,nij->nj", mean, planes)
    curve = np.clip(curve, 0, np.asarray(im.shape) - 1)
    curve[[0, -1]] = points[[0, -1]]
    return reg.Prediction(curve, sd * px, mass, log_support=score)


@dataclass
class Link:
    points: np.ndarray
    first: np.ndarray
    initial_spread: np.ndarray
    spread: np.ndarray
    difference: np.ndarray
    priority: np.ndarray
    risk: float
    support: float | None
    outer_mass: float
    reason: str

    @property
    def inspect(self):
        return 1 + int(np.argmax(self.priority[1:-1]))

    @property
    def suggested(self):
        return not self.reason and self.risk <= 5.5


def diagnostic(a, b, fallback=""):
    q, r = a.points, b.points
    gap = np.linalg.norm(resample(q, 65) - resample(r, 65), axis=1)
    ticks = distances(r)
    ticks /= ticks[-1]
    sigma = np.interp(ticks, distances(q) / distances(q)[-1], a.spread)
    difference = np.interp(ticks, np.linspace(0.0, 1.0, 65), gap)
    # A local guide to the most uncertain part. Kept separate from the
    # scalar whole-link gate for reporting the review budget.
    priority = b.spread + sigma + 0.5 * difference
    risk = float(a.spread.mean() + b.spread.mean() + 0.5 * gap.mean())
    outer = float(max(a.edge_mass.max(), b.edge_mass.max()))
    return Link(
        r, q, a.spread, b.spread, difference, priority, risk, a.log_support, outer, fallback
    )


def bridge(im, p, q, *, backend="numpy"):
    """Propose a reviewable path between two known points in ZYX coordinates."""
    p, q, chord = pair(im, p, q)
    if chord > 384.0 + 1.0e-6:
        raise ValueError("Add a click for gaps larger than 384 voxels")
    rev = tuple(p) > tuple(q)
    if rev:
        p, q = q, p
    net = load("field", backend)
    a = None
    try:
        a = trace(state(im, p, q, net))
        a.points = np.clip(a.points, 0, np.asarray(im.shape) - 1)
        b = tube(im, a.points, net)
        info = diagnostic(a, b)
    except FlatImage as exc:
        if a is None:
            a = reg.Prediction(np.linspace(p, q, 3), np.zeros(3), np.ones(3))
        info = diagnostic(a, a, str(exc))
    if rev:
        for name in ("points", "first", "initial_spread", "spread", "difference", "priority"):
            setattr(info, name, getattr(info, name)[::-1].copy())
    return info
