"""Matched geometry and image sampling for private review pages."""

from __future__ import annotations
import base64
from io import BytesIO
from dataclasses import dataclass
import numpy as np
from PIL import Image

SIZE = 160
PPQ = 20


@dataclass
class Crop:
    row: int
    col: int
    iy: np.ndarray
    ix: np.ndarray
    samples: np.ndarray
    xy: np.ndarray
    x0: float
    y0: float
    level: float


def crop(g, spot):
    # 15 by 11 original quads. Render exactly the same points for all masks.
    v, u = map(int, spot)
    h, w = g.ok.shape
    i = max(0, min(v - 5, h - 11))
    j = max(0, min(u - 7, w - 15))
    iy, ix = np.indices((min(11, h) * PPQ, min(15, w) * PPQ))
    y = i + iy // PPQ
    x = j + ix // PPQ
    good = g.ok[y, x]
    r, c = y[good], x[good]
    a = (iy[good] % PPQ + 0.5) / PPQ
    b = (ix[good] % PPQ + 0.5) / PPQ
    corners = np.stack((g.xyz[r, c], g.xyz[r, c + 1], g.xyz[r + 1, c], g.xyz[r + 1, c + 1]), axis=1)
    weights = np.stack(
        [1.0 - np.maximum(a, b), np.maximum(b - a, 0.0), np.maximum(a - b, 0.0), np.minimum(a, b)],
        axis=1,
    )
    samples = np.einsum("ij,ijk->ik", weights, corners.astype(float))
    cx, cy, cz = (g.xyz[v, u].astype(float) + g.xyz[v + 1, u + 1]) * 0.5
    x0, y0 = cx - (SIZE - 1) / 2.0, cy - (SIZE - 1) / 2.0
    z, Y, X = np.mgrid[-1:2, :SIZE, :SIZE]
    xy = np.column_stack((X.ravel() + x0, Y.ravel() + y0, z.ravel() * 3 + cz))
    return Crop(v, u, y, x, samples, xy, float(x0), float(y0), float(cz))


def cuts(g, view, masks, z):
    y, x = np.nonzero(g.ok)
    p = np.stack(
        (g.xyz[y, x], g.xyz[y, x + 1], g.xyz[y + 1, x + 1], g.xyz[y + 1, x]), axis=1
    ).astype(float)
    lo, hi = p.min(1), p.max(1)
    low = np.array([view.x0, view.y0, z])
    keep = np.all(hi >= low, axis=1) & np.all(lo <= (low + [SIZE, SIZE, 0]), axis=1)
    p = p[keep]
    support = np.stack([m[y[keep], x[keep]] for m in masks], axis=1)
    out = [[] for _ in masks]
    for ids in ((0, 1, 2), (0, 2, 3)):
        tri = p[:, ids]
        side = tri[..., 2] <= z
        use = side.any(1) & ~side.all(1)
        a = tri[use]
        c = np.roll(a, -1, axis=1)
        cross = side[use] != np.roll(side[use], -1, axis=1)
        a, b = a[cross], c[cross]
        ratio = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
        uv = a[:, :2] + ratio[:, None] * (b[:, :2] - a[:, :2]) - low[:2] + 0.5
        uv = uv.reshape(-1, 2, 2)
        visible = (uv.max(1) >= 0).all(1) & (uv.min(1) <= SIZE).all(1)
        for k in range(len(out)):
            out[k].extend(np.round(uv[visible & support[use, k]], 3).tolist())
    return out


def png(array):
    b = BytesIO()
    Image.fromarray(np.ascontiguousarray(array)).save(b, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode("ascii")


def overview(g, masks):
    raw, old, new = masks
    rgb = np.zeros((*g.ok.shape, 3), np.uint8)
    rgb[:] = [10, 30, 37]
    rgb[raw] = [144, 166, 169]
    rgb[raw & ~old & ~new] = [79, 97, 105]
    rgb[new & ~old] = [64, 246, 188]
    rgb[old & ~new] = [255, 128, 90]
    return png(rgb)
