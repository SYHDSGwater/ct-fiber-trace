"""Pull back an isotropic CT image onto a forward-facing cap at each radius."""

import numpy as np
from scipy.ndimage import map_coordinates
from ctfiber.geometry import axes

D = 48
W = 32
SEED = 11
AHEAD = 32
PITCH = 2.0
TIME = (np.arange(D, dtype=np.float32) - SEED) * PITCH
RANGE = np.arange(1, AHEAD + 1, dtype=np.float32) * PITCH
SCALE = 10.5 + 0.46 * np.maximum(TIME, 0.0)
SIDE = np.linspace(-1.0, 1.0, W, dtype=np.float32)
Y, X = np.meshgrid(SIDE, SIDE, indexing="ij")
OFFSETS = np.stack([Y, X], -1)[None] * SCALE[:, None, None, None]
# Positive rings map a forward cap to a square grid. Continue beyond
# the cap with the axial coordinate held fixed, to supply context.
RR = (OFFSETS**2).sum(-1)
denom = np.maximum(16.0, TIME) ** 2
AXIAL = np.where(
    TIME[:, None, None] > 0,
    TIME[:, None, None] * np.sqrt(1.0 - np.minimum(0.84, RR / denom[:, None, None])),
    TIME[:, None, None],
)
TEMPLATE = np.concatenate([AXIAL[..., None], OFFSETS], -1).astype(np.float32)


def view(im, old, p, angle=0.0, mirror=False, zoom=1.0):
    basis = axes(p - old)
    c, s = np.cos(angle), np.sin(angle)
    basis[1:] = np.array([[c, s], [-s, c]]) @ basis[1:]
    if mirror:
        basis[1] *= -1
    basis *= zoom
    rel = TEMPLATE @ basis.astype(np.float32)
    lo = np.maximum(0, np.floor(rel.min((0, 1, 2)) + p).astype(int) - 1)
    hi = np.minimum(im.shape, np.ceil(rel.max((0, 1, 2)) + p).astype(int) + 2)
    local = np.asarray(im[tuple(slice(i, j) for i, j in zip(lo, hi))])
    coords = rel + (p - lo).astype(np.float32)
    patch = map_coordinates(
        local, np.moveaxis(coords, -1, 0), order=1, mode="nearest", output=np.float32
    )
    if not np.isfinite(patch).all():
        raise ValueError("Invalid CT sample")
    std = patch.std()
    patch -= patch.mean()
    patch /= max(1.0e-5, std)
    return np.clip(patch, -3.0, 3.0, out=patch), basis, std
