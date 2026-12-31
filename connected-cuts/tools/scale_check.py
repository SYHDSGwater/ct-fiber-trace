"""Local area and scale on the delivered raster of a flattened surface."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from grid import read

RATIOS = (1.05, 1.1, 1.25, 1.5, 2.0)


@njit
def _metrics(x, ok, sx, sy):
    # Columns of d(X,Y,Z)/d(u,v) on the two diagonals, at four corners.
    # Orient u to the right and v down on every triangle.
    worst = np.full(ok.shape, np.inf, np.float64)
    normal = np.zeros_like(ok)
    dx = np.zeros((2, 3), np.float64)
    dy = np.zeros((2, 3), np.float64)
    n = np.zeros((4, 3), np.float64)
    for r in range(ok.shape[0]):
        for c in range(ok.shape[1]):
            if not ok[r, c]:
                continue
            for off in range(2):
                for k in range(3):
                    dx[off, k] = (
                        np.float64(x[r + off, c + 1, k]) - np.float64(x[r + off, c, k])
                    ) * sx
                    dy[off, k] = (
                        np.float64(x[r + 1, c + off, k]) - np.float64(x[r, c + off, k])
                    ) * sy
            bad = 1.0
            for j in range(4):
                u = dx[j // 2]
                v = dy[j % 2]
                a = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
                b = u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
                d = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
                disc = np.sqrt((a - d) * (a - d) + 4.0 * b * b)
                big = 0.5 * (a + d + disc)
                small = 0.5 * (a + d - disc)
                if small <= 0.0:
                    bad = np.inf
                else:
                    bad = max(bad, big, 1.0 / small)
                n[j, 0] = u[1] * v[2] - u[2] * v[1]
                n[j, 1] = u[2] * v[0] - u[0] * v[2]
                n[j, 2] = u[0] * v[1] - u[1] * v[0]
            aligned = True
            for j in (0, 1):
                if n[j, 0] * n[3 - j, 0] + n[j, 1] * n[3 - j, 1] + n[j, 2] * n[3 - j, 2] <= 0.0:
                    aligned = False
            worst[r, c] = np.sqrt(bad)
            normal[r, c] = aligned
    return worst, normal


def measure_output(g, scale):
    if len(scale) != 2 or not all(np.isfinite(x) and x > 0 for x in scale):
        raise ValueError("Expected two positive scale values")
    sx, sy = map(float, scale)
    if sx != sy:
        raise ValueError("This study assumes equal scale in both directions")
    worst, normal = _metrics(g.xyz, g.ok, sx, sy)

    def row(mask):
        count = int(mask.sum())
        return dict(quads=count, area=float(g.area[mask].sum()), nominal_area=count / (sx * sy))

    groups = {str(q): row((worst <= q) & normal) for q in RATIOS}
    return dict(
        original=row(g.ok), normal_agreement=row(normal), scale=[sx, sy], within_scale_ratio=groups
    )


def profile(src):
    src = Path(src)
    s = read(src)
    meta = json.loads((src / "meta.json").read_bytes())
    return measure_output(s, meta["scale"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    result = profile(args.src)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result)
