"""Two synthetic rectangular charts with an analytically known crossing."""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import tifffile
from grid import from_arrays, unique_pairs


def bridge(span=15, step=3.0, offset=0.37):
    if not 5 <= span <= 29 or not 2.5 <= step <= 5.0 or not 0.0 < offset < 1.0:
        raise ValueError("Outside the designed bridge family")
    # Both charts are planar. The first has a narrow neck centered on X=200.
    # The other is a much taller tilted plane extending past the neck.
    h, w = 120, 232
    slot = 181
    cut = 80
    upper = 15
    side = 40
    xyz = np.full((h, w, 3), -1.0, np.float32)
    rows, cols = np.indices((91, 161))
    allowed = (
        (cols <= cut - 9)
        | (cols >= cut + 9)
        | ((rows >= 45 - span // 2) & (rows <= 45 - span // 2 + span))
    )
    patch = xyz[upper : upper + 91, :161]
    patch[allowed] = np.stack(
        [40.0 + 2.0 * cols, 15.0 + 2.0 * (rows + upper), np.full_like(cols, 150.0)], axis=-1
    )[allowed]
    r, c = np.indices((h, side + 1))
    # X and Z cross the fixed first plane strictly inside column 20.
    left = 20
    xmid = 40.0 + 2.0 * (cut + offset)
    xyz[:, slot : slot + side + 1] = np.stack(
        [xmid + (c - left - 0.41) * step, 15.0 + r * 2.0 + 0.29, 150.0 + (c - left - 0.41) * 2.45],
        axis=-1,
    )
    g = from_arrays(xyz, np.any(xyz != -1, axis=-1))
    hits = []
    for i in range(h - 1):
        if not g.ok[i, cut]:
            continue
        # The physical overlap is a positive-length interval along Y.
        for j in range(h - 1):
            y0 = max(xyz[i, cut, 1], xyz[j, slot + left, 1])
            y1 = min(xyz[i + 1, cut, 1], xyz[j + 1, slot + left, 1])
            if y1 > y0:
                hits.append((i, cut, j, slot + left))
    return g, unique_pairs(g, *np.array(hits, dtype=np.int64).T)


def save_surface(dest, s):
    dest = Path(dest)
    dest.mkdir(exist_ok=False, parents=True)
    for idx, channel in enumerate("xyz"):
        with (dest / (channel + ".tif")).open("xb") as f:
            tifffile.imwrite(f, np.ascontiguousarray(s.xyz[..., idx]), metadata=None)
    with (dest / "meta.json").open("x") as f:
        json.dump(
            dict(
                type="seg",
                format="tifxyz",
                name="Two synthetic charts",
                uuid="synth-bridge",
                scale=[0.5, 0.5],
                synthetic=True,
            ),
            f,
            indent=2,
        )
    return dest
