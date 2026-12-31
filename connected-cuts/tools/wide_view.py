"""Local CT atlas of an unchanged input chart and two vertex omissions.

The instrument samples the same material coordinates for all three views.
No results from this script should be hosted alongside its source.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from acquire import get_case
from ct_examples import png
from review_sites import selected
from scan_tiles import SCANS, Tiles

NX = 64
NY = 44
PPQ = 16
SIZE = 448
NORMAL = (-4, 0, 4)
HEIGHT = (-96, -36, -12, -3, 0, 3, 12, 36, 96)
TRIANGLES = ((0, 1, 2), (0, 2, 3))
CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])


def surface_points(data, ok):
    """Points and oriented face normals on the NW-SE triangulation."""
    yy, xx = np.indices((NY * PPQ, NX * PPQ))
    good = ok[yy // PPQ, xx // PPQ]
    py, px = yy[good], xx[good]
    r, c = py // PPQ, px // PPQ
    u, v = (px % PPQ + 0.5) / PPQ, (py % PPQ + 0.5) / PPQ
    p = data[r, c].astype(float)
    e = data[r, c + 1] - p
    h = data[r + 1, c] - p
    d = data[r + 1, c + 1] - p
    p += (
        e * np.maximum(u - v, 0.0)[:, None]
        + h * np.maximum(v - u, 0.0)[:, None]
        + d * np.minimum(u, v)[:, None]
    )
    normal = np.where((u >= v)[:, None], np.cross(e, d), np.cross(d, h))
    distance = np.linalg.norm(normal, axis=1, keepdims=True)
    return good, p, np.divide(normal, distance, out=np.zeros_like(normal), where=distance > 1e-10)


def section_lines(coords, flags, level, origin):
    """Each line maps exactly between XY and this surface's chart frame."""
    y, x = np.nonzero(flags)
    q = np.stack((x, y), axis=1)[:, None, :] + CORNERS
    p = coords[q[:, :, 1], q[:, :, 0]].astype(float)
    result = []
    for ids in TRIANGLES:
        xyz = p[:, ids]
        side = xyz[..., 2] <= level
        ok = side.any(1) & ~side.all(1)
        edge = side[ok] != np.roll(side[ok], -1, axis=1)
        values = np.concatenate((xyz[ok], q[ok][:, ids]), axis=2)
        a, b = values[edge], np.roll(values, -1, axis=1)[edge]
        t = (level - a[:, 2]) / (b[:, 2] - a[:, 2])
        h = a + (b - a) * t[:, None]
        xy = (h[:, :2] - origin + 0.5).reshape(-1, 4)
        uv = (h[:, 3:] * PPQ).reshape(-1, 4)
        for state, left, right in zip(flags[y[ok], x[ok]], np.round(xy, 3), np.round(uv, 3)):
            if np.max(np.abs(left[:2] - left[2:])) > 1e-5:
                result.append([int(state), *left.tolist(), *right.tolist()])
    return result


def make(src, trace, result, case, tile_root, fetch, choice=0):
    scan = SCANS[case]
    s, raw, trim, scores, spots = selected(src, trace, result, case)
    if case == "cost":
        spots.reverse()
    if not 0 <= choice < len(spots):
        raise ValueError("No such review location")
    spot = spots[choice]
    y, x = spot["spot"]
    if s.ok.shape[0] < NY or s.ok.shape[1] < NX:
        raise ValueError("Insufficient chart size")
    i = min(max(0, y - NY // 2), s.ok.shape[0] - NY)
    j = min(max(0, x - NX // 2), s.ok.shape[1] - NX)
    rect = np.s_[i : i + NY, j : j + NX]
    flags = np.zeros((NY, NX), np.uint8)
    masks = raw + trim[1:]
    local = []
    for k, mask in enumerate(masks):
        flags[mask[rect]] |= 1 << k
        local.append(
            dict(
                quads=int(mask[rect].sum()),
                mm2=float(s.area[rect][mask[rect]].sum() * (scan.pitch * 0.001) ** 2),
            )
        )
    data = s.xyz[i : i + NY + 1, j : j + NX + 1].copy()
    middle = 0.5 * (s.xyz[y, x].astype(float) + s.xyz[y + 1, x + 1])
    origin = np.clip(middle[:2] - (SIZE - 1) / 2, 0, np.array(scan.shape[:0:-1]) - SIZE - 1)
    planes = [int(round(middle[2])) + z for z in HEIGHT]
    planes = [z for z in planes if 0 <= z < scan.shape[0] - 1]
    if not planes:
        raise ValueError("Review patch outside CT")
    xy = np.indices((SIZE, SIZE))[::-1].reshape(2, -1).T + origin

    def layer(z):
        return np.column_stack([xy, np.full(len(xy), z)])

    del s, raw, trim, masks, mask
    good, points, normals = surface_points(data, flags > 0)
    tiles = Tiles(scan, tile_root, fetch)
    # Validate bounds before downloading. Sample arrays and all images stay local.
    tiles.preload((points + u * normals for u in NORMAL), cap=360)
    tiles.preload((layer(z) for z in planes), cap=180)
    center = min(planes, key=lambda z: abs(z - middle[2]))
    limits = np.percentile(tiles.sample(layer(center)), [0.3, 99.7])
    if not np.isfinite(limits).all() or limits[1] <= limits[0]:
        raise ValueError("Insufficient dynamic range")

    def linear(values):
        values = np.nan_to_num(values, nan=limits[0])
        return np.clip((values - limits[0]) * (255.0 / (limits[1] - limits[0])), 0.0, 255.0).astype(
            np.uint8
        )

    pages = []
    for u in NORMAL:
        sig = tiles.sample(points + normals * u)
        plane = np.zeros_like(good, np.uint8)
        plane[good] = linear(sig)
        alpha = np.zeros_like(plane)
        alpha[good] = np.isfinite(sig).astype(np.uint8) * 255
        img = png(np.stack((plane, alpha), axis=2))
        pages.append(dict(depth=u, view=img, outside=int((~np.isfinite(sig)).sum())))
    sections = []
    for z in planes:
        level = linear(tiles.sample(layer(z))).reshape(SIZE, SIZE)
        sections.append(dict(z=z, view=png(level), lines=section_lines(data, flags, z, origin)))
    cohort = scores["total_area"]
    return dict(
        case=case,
        scan=scan.alias,
        stamp=scan.stamp,
        segment=src.name,
        pitch=scan.pitch,
        point=[int(x - j), int(y - i)],
        center=middle.tolist(),
        origin=origin.tolist(),
        u0=j,
        v0=i,
        study=spot["title"],
        phase=spot["phase"],
        method=spot["method"],
        linear=limits.tolist(),
        cols=NX,
        rows=NY,
        ppq=PPQ,
        size=SIZE,
        flags=flags.tolist(),
        levels=pages,
        slices=sections,
        selected_z=center,
        local=local,
        totals=[
            1.0,
            scores["reference"]["retained"],
            scores["proposed"]["retained"],
            scores["reference"]["strip_area"] / cohort,
            scores["proposed"]["strip_area"] / cohort,
        ],
        n_tiles=len(tiles.pages),
        n_bytes=sum(tiles.sizes.values()),
    ), tiles.digests


def deliver(data, checks, dest):
    dest = Path(dest)
    template = Path(__file__).with_name("wide_view.html").read_text("utf8")
    raw = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    if template.count("__PAYLOAD__") != 1:
        raise ValueError("Template mismatch")
    dest.mkdir(exist_ok=False, parents=True)
    with (dest / "atlas.html").open("x", encoding="utf-8") as f:
        f.write(template.replace("__PAYLOAD__", raw))
    rec = {k: v for k, v in data.items() if k not in ("flags", "slices", "levels")}
    rec.update(
        sha256=checks, levels=[dict(depth=x["depth"], outside=x["outside"]) for x in data["levels"]]
    )
    with (dest / "source.json").open("x", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, allow_nan=False)
    print(dest / "atlas.html")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=sorted(SCANS))
    p.add_argument("result", type=Path, help="Output of run_cut.py example for the same case")
    p.add_argument("dest", type=Path, help="New private output folder")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fetch", action="store_true", help="Access licensed data if authorized")
    p.add_argument("--site", type=int, default=0, help="Zero-based index within the review")
    a = p.parse_args()
    if a.dest.exists() or a.dest.resolve().is_relative_to(a.result.resolve()):
        raise ValueError("Use a fresh output folder outside your input")
    if a.fetch:
        print("Keep all scans and derivatives within the permitted environment.")
    src, trace = get_case(a.cache, a.case, a.fetch)
    data, log = make(src, trace, a.result, a.case, a.cache / "ct", a.fetch, a.site)
    deliver(data, log, a.dest)


if __name__ == "__main__":
    main()
