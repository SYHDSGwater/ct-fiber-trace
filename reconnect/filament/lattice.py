"""Grid and connectivity for a path orthogonal to the seed chord."""

import numpy as np
from scipy.ndimage import map_coordinates

# Input includes a half-step image plane and four cells of context on every side.
P = 4
K = 25
PX = 1.9


def raster(im, p, q, steps, width, frame, shift=(0.0, 0.0), *, pad=P):
    """Sample local CT on a grid twice as fine as the state lattice."""
    t = np.arange(-2 * pad, 2 * (steps - 1 + pad) + 1, dtype=np.float32) / (2 * (steps - 1))
    r = np.arange(-(width - 1) - 2 * pad, width + 2 * pad, dtype=np.float32) * 0.5
    pos = (r[:, None, None] - shift[0]) * frame[0] + (r[None, :, None] - shift[1]) * frame[1]
    line = p[None] + t[:, None] * (q - p)
    # Read in longitudinal blocks for chunked scans.
    out = np.empty((len(t), len(r), len(r)), np.float32)
    for start in range(0, len(t), 24):
        region = slice(start, start + 24)
        linepart = line[region]
        lo = np.maximum(0, np.floor(linepart.min(0) + pos.min((0, 1))).astype(int))
        hi = np.minimum(im.shape, np.ceil(linepart.max(0) + pos.max((0, 1))).astype(int) + 1)
        lo = np.minimum(lo, np.asarray(im.shape) - 1)
        hi = np.maximum(hi, lo + 1)
        cut = np.asarray(im[tuple(slice(a, b) for a, b in zip(lo, hi))])
        grid = (linepart - lo).astype(np.float32)[:, None, None, :] + pos.astype(np.float32)
        map_coordinates(cut, np.moveaxis(grid, -1, 0), output=out[region], mode="nearest", order=1)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite image")
    scale = out.std()
    out -= out.mean()
    out /= max(1e-5, scale)
    return np.clip(out, -3.0, 3.0, out=out)


def neighbor(width):
    grid = np.indices((width, width)).reshape(2, -1).T
    jump = np.indices((5, 5)).reshape(2, -1).T - 2
    res = grid[None] + jump[:, None]
    valid = np.all((res >= 0) & (res < width), axis=-1)
    tar = (res[:, :, 0] * width + res[:, :, 1]).clip(0, width**2 - 1)
    return grid, jump, valid, tar
