"""Match parallel CT sections with a fixed endpoint at each end of a chain."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .geometry import axes


@dataclass(frozen=True)
class Settings:
    pitch: float = 4.0
    pixel: float = 1.0
    radius: int = 3
    patch: float = 4.0
    blur: float = 0.4
    flow: float = 150.0
    regularization: float = 0.4
    compensation: float = 1.0
    subtract_dc: float = 0.2
    ridge: float = 1.2
    surround: float = 0.75
    tether: float = 0.0

    def __post_init__(self):
        if (
            type(self.radius) is not int
            or self.radius < 1
            or not np.isfinite(list(vars(self).values())).all()
            or min(self.pitch, self.pixel, self.patch) <= 0
            or min(self.blur, self.flow, self.regularization, self.tether) < 0
            or not 0 <= self.compensation <= 1
            or not 0 <= self.subtract_dc <= 1
        ):
            raise ValueError("Invalid CT sampling or registration settings")


@dataclass
class Prediction:
    points: np.ndarray
    spread: np.ndarray
    edge_mass: np.ndarray
    fallback: str = ""
    log_support: float | None = None
    learned_score: float | None = None
    priority: np.ndarray | None = None

    @property
    def score(self):
        """Relative association score for spans of comparable length."""
        if self.learned_score is None or self.log_support is None:
            return self.log_support
        return self.log_support + 1.5 * self.learned_score

    @property
    def review(self):
        return self.spread if self.priority is None else self.priority


def sample_section_stack(volume, p, q, radius, pitch=4.0, pixel=1.0):
    """Trilinear pullback of a local 3D neighborhood. Works on lazy array slices."""
    frame = axes(q - p)
    n = max(3, round(np.linalg.norm(q - p) / pitch) + 1)
    centers = np.linspace(p, q, n)
    shifts = np.arange(-radius, radius + 1) * pixel
    grid = shifts[:, None, None] * frame[1] + shifts[None, :, None] * frame[2]
    size = np.asarray(volume.shape)
    extent = np.max(np.abs(grid), axis=(0, 1))
    a = np.maximum(0, np.floor(np.minimum(p, q) - extent).astype(int))
    b = np.minimum(size, np.ceil(np.maximum(p, q) + extent).astype(int) + 1)
    roi = np.asarray(volume[tuple(slice(i, j) for i, j in zip(a, b))])
    if roi.dtype.kind == "f" and not np.isfinite(roi).all():
        raise ValueError("Nonfinite CT intensity in local volume")
    coordinates = centers[:, None, None, :] + grid[None]
    inside = ((coordinates >= 0) & (coordinates <= size - 1)).all(axis=-1)
    inside[:, radius, radius] = True
    im = map_coordinates(
        roi, np.moveaxis(coordinates - a, -1, 0), order=1, output=np.float32, mode="nearest"
    )
    if not np.isfinite(im).all():
        raise ValueError("Nonfinite CT intensity in sampled neighborhood")
    lo, hi = np.percentile(im, (10, 90))
    if hi <= lo:
        lo, hi = float(im.min()), float(im.max())
    if hi <= lo:
        im.fill(0.0)
    else:
        im = np.clip((im - lo) / (hi - lo), -0.6, 1.6)
    return im, centers, grid, inside


@lru_cache(maxsize=16)
def graph(width, radius):
    """A bounded square grid. The extra sink index masks invalid transitions."""
    idx = np.arange(-radius, radius + 1)
    offsets = np.array([(i, j) for i in idx for j in idx if i * i + j * j <= radius * radius + 1])
    y, x = np.mgrid[:width, :width]
    iy = y[None] + offsets[:, 0, None, None]
    ix = x[None] + offsets[:, 1, None, None]
    ok = (iy >= 0) & (iy < width) & (ix >= 0) & (ix < width)
    trans = np.where(ok, iy * width + ix, width * width).reshape(len(offsets), -1)
    return offsets, trans


def gaussian_xy(z, sigma):
    return gaussian_filter(z, (0, sigma, sigma), truncate=2.5, mode="reflect")


def potentials(z, width, cfg):
    """Local transition costs for the displacement of a small texture patch."""
    offsets, trans = graph(width, cfg.radius)
    n = len(z)
    pad = (z.shape[-1] - width) // 2
    sl = slice(pad, pad + width)
    filtered = gaussian_xy(z, cfg.blur)
    base = gaussian_xy(filtered, cfg.patch)
    center = gaussian_xy(filtered, 1.6)[:, sl, sl]
    broad = gaussian_xy(filtered, 5.0)[:, sl, sl]
    edge = np.empty((n - 1, len(offsets), width * width), dtype=np.float32)
    penalty = (offsets**2).sum(axis=1).astype(np.float32)
    # Process each displacement separately so peak memory is bounded.
    a = cfg.radius
    k = pad - a
    mid = slice(k, k + width)
    first = filtered[:-1, a:-a, a:-a]
    for i, (dy, dx) in enumerate(offsets):
        ys = slice(a + dy, a + dy + first.shape[1])
        xs = slice(a + dx, a + dx + first.shape[2])
        diff = filtered[1:, ys, xs] - first
        error = gaussian_xy(diff * diff, cfg.patch)[:, mid, mid]
        if cfg.subtract_dc:
            mean_change = (
                base[1:, pad + dy : pad + width + dy, pad + dx : pad + width + dx]
                - base[:-1, sl, sl]
            )
            error = error - cfg.subtract_dc * mean_change**2
        edge[:, i] = error.reshape(n - 1, -1) * cfg.flow + cfg.regularization * penalty[i]
    node = (cfg.surround * broad - cfg.ridge * center).reshape(n, -1)
    return edge, node, trans


def smooth_chain(edge, node, trans, offsets, inside, compensation, diagnostics=None):
    """Return all marginal means and radial standard deviations, in voxel units.

    Edge k of state i leads to trans[k,i]. Normalize each transition by its
    local alternatives at both ends, to avoid favoring textureless backgrounds.
    Backward messages are in the log domain. Forward probabilities follow the
    resulting normalized conditionals, starting at the known first click.
    """
    n, states = node.shape
    center = states // 2
    sentinel = np.float32(1e7)
    valid = inside.reshape(n, -1)
    node = node.copy()
    if compensation:
        incoming = np.full((n - 1, states + 1), sentinel, np.float32)
        outgoing = np.full((n - 1, states), sentinel, np.float32)
        for i, targets in enumerate(trans):
            # Translation is injective on the valid subset.
            ok = targets != states
            target = targets[ok]
            cost = edge[:, i, ok]
            incoming[:, target] = np.minimum(
                incoming[:, target], np.where(valid[:-1, ok], cost, sentinel)
            )
            outgoing[:, ok] = np.minimum(
                outgoing[:, ok], np.where(valid[1:, target], cost, sentinel)
            )
        # A state separated from the next section by the volume boundary
        # cannot carry a path. It must not earn an infinite adjustment.
        outgoing[outgoing == sentinel] = 0.0
        incoming[incoming == sentinel] = 0.0
        node[:-1] -= 0.5 * compensation * outgoing
        node[1:] -= 0.5 * compensation * incoming[:, :-1]
    node[~valid] = sentinel
    suffix = np.full(states + 1, sentinel, dtype=np.float32)
    suffix[center] = node[-1, center]
    if diagnostics is not None:
        free = suffix.copy()
        free[:-1] = node[-1]
    conditional = np.empty_like(edge)
    for j in range(n - 2, -1, -1):
        energy = edge[j] + suffix[trans]
        minimum = energy.min(axis=0)
        probs = np.exp(minimum - energy)
        norm = probs.sum(axis=0)
        conditional[j] = probs / norm
        suffix[:-1] = np.minimum(sentinel, node[j] + minimum - np.log(norm))
        if diagnostics is not None:
            unconstrained = edge[j] + free[trans]
            low = unconstrained.min(axis=0)
            free[:-1] = np.minimum(
                sentinel, node[j] + low - np.log(np.exp(low - unconstrained).sum(axis=0))
            )

    if diagnostics is not None:
        # Log geometric mean of the probabilities of each endpoint when
        # conditioning only on the other. These are grid probabilities,
        # not a probability that two clicks are on the same physical fiber.
        joint = -float(suffix[center])
        end = float(np.logaddexp.reduce(-suffix[:-1].astype(float)))
        start = -float(free[center])
        diagnostics["log_support"] = min(0.0, joint - 0.5 * (start + end))
        diagnostics["log_lift"] = (
            joint + float(np.logaddexp.reduce(-free[:-1].astype(float))) - start - end
        )
        diagnostics["energetic_gap"] = joint + float(suffix[:-1].min())

    p = np.zeros(states)
    p[center] = 1.0
    mean = np.zeros((n, 3))
    width = int(np.sqrt(states))
    boundary = np.ones((width, width), bool)
    boundary[1:-1, 1:-1] = False
    boundary = boundary.ravel()
    spread = np.zeros(n)
    edge_mass = np.zeros(n)
    norm_sq = (offsets * offsets).sum(axis=1)
    for j in range(1, n):
        p = np.bincount(
            trans.ravel(), weights=(conditional[j - 1] * p).ravel(), minlength=states + 1
        )[:states]
        p /= p.sum()
        mean[j] = p @ offsets
        spread[j] = np.sqrt(max(0.0, p @ norm_sq - mean[j] @ mean[j]))
        edge_mass[j] = p[boundary].sum()
    return mean, spread, edge_mass


def estimate(volume, p, q, cfg=Settings(), window=None):
    length = np.linalg.norm(q - p)
    if window is None:
        window = int(np.clip(round(0.11 * length / cfg.pixel) + 4, 6, 24))
    pad = max(8, cfg.radius + round(2.5 * cfg.patch))
    z, centers, grid, inside = sample_section_stack(
        volume, p, q, window + pad, cfg.pitch, cfg.pixel
    )
    if z.max() <= z.min():
        return Prediction(centers, np.zeros(len(z)), np.zeros(len(z)), "flat CT")
    offsets = grid[pad:-pad, pad:-pad].reshape(-1, 3)
    valid = inside[:, pad:-pad, pad:-pad]
    edge, node, trans = potentials(z, 2 * window + 1, cfg)
    if cfg.tether:
        node += cfg.tether * (offsets**2).sum(axis=1)
    info = {}
    shifts, spread, mass = smooth_chain(edge, node, trans, offsets, valid, cfg.compensation, info)
    points = np.clip(centers + shifts, 0, np.asarray(volume.shape) - 1)
    points[[0, -1]] = p, q
    return Prediction(points, spread, mass, log_support=info["log_support"])
