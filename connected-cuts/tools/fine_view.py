"""Side by side CT inspection of a frozen raster and its extension.

Use the matching named scan and the two outputs from fine_strip.py.
The page embeds real CT. Keep it local. No automatic screen identifies paper.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from ct_examples import png
from fine_guard import same_components
from grid import read
from late_cut import check_parent
from overlap import bounded
from scale_check import _metrics
from scan_tiles import Tiles, SCANS
from wide_view import NX, NY, PPQ, SIZE, NORMAL, HEIGHT, surface_points, section_lines


def choose(g, old, scan, mode, pitch):
    same_components(old.ok, g.ok)
    keep = bounded(g, scan.shape)
    add = keep & ~old.ok
    i, j = np.nonzero(add)
    if not len(i):
        raise ValueError("No new eligible quads inside the selected CT")
    mass = ndi.uniform_filter(add.astype(float), size=13, mode="constant")
    local = ndi.uniform_filter((old.ok & keep).astype(float), size=(NY, NX), mode="constant")
    weight = mass[i, j] * np.minimum(1.0, local[i, j] / 0.25)
    raw, nominal = _metrics(g.xyz, g.ok, float(pitch[0]), float(pitch[1]))
    if mode == "strain":
        merit = raw[i, j]
    else:
        merit = weight
    # Stable row-major selection on ties.
    best = np.argmax(merit.round(10))
    y, x = int(i[best]), int(j[best])
    z = float(raw[y, x])
    if not np.isfinite(z) or not nominal[y, x]:
        raise ValueError("Expected a checked raster")
    return y, x, z, keep


def prepare(before, after, case, cache, fetch, mode):
    old, g = read(before), read(after)
    drop = check_parent(g, old)
    scan = SCANS[case]
    a, b = [json.loads((q / "meta.json").read_bytes()) for q in [before, after]]
    for meta in (a, b):
        if meta.get("volume_uuid") and meta["volume_uuid"] != scan.stamp:
            raise ValueError("Wrong CT for this raster")
    pitch = b["scale"]
    if (
        a["scale"] != pitch
        or len(pitch) != 2
        or pitch[0] != pitch[1]
        or not np.all(np.isfinite(pitch))
        or pitch[0] <= 0
    ):
        raise ValueError("Bad raster scale")
    if g.ok.shape[0] < NY or g.ok.shape[1] < NX:
        raise ValueError("Too small for this atlas")
    y, x, ratio, inside = choose(g, old, scan, mode, pitch)
    i = min(max(0, y - NY // 2), g.ok.shape[0] - NY)
    j = min(max(0, x - NX // 2), g.ok.shape[1] - NX)
    box = np.s_[i : i + NY, j : j + NX]
    flags = np.where(inside[box], np.where(old.ok[box], 1, 2), 0).astype(np.uint8)
    data = g.xyz[i : i + NY + 1, j : j + NX + 1].copy()
    mid = 0.5 * (g.xyz[y, x].astype(float) + g.xyz[y + 1, x + 1])
    origin = np.clip(mid[:2] - (SIZE - 1) / 2, 0, np.array(scan.shape[:0:-1]) - SIZE - 1)
    planes = [int(round(mid[2])) + z for z in HEIGHT]
    planes = [z for z in planes if 0 <= z < scan.shape[0] - 1]
    center = min(planes, key=lambda t: abs(t - mid[2]))
    area = g.area[box].copy()
    n_added = int((g.ok & ~old.ok).sum())
    stats = dict(
        total_before=int(old.ok.sum()),
        total_added=n_added,
        total_new_vertices=int(drop.sum()),
        in_bounds_added=int((inside & ~old.ok).sum()),
        old_here=int((flags == 1).sum()),
        new_here=int((flags == 2).sum()),
        old_mm2=float(area[flags == 1].sum() * (scan.pitch / 1000.0) ** 2),
        new_mm2=float(area[flags == 2].sum() * (scan.pitch / 1000.0) ** 2),
        scale_ratio=ratio,
        choice=mode,
    )
    del old, g, drop, inside
    active, locations, normals = surface_points(data, flags > 0)
    xy = np.indices((SIZE, SIZE))[::-1].reshape(2, -1).T + origin

    def layer(z):
        return np.column_stack((xy, np.full(len(xy), z)))

    t = Tiles(scan, cache, fetch)
    t.preload((locations + v * normals for v in NORMAL), cap=420)
    t.preload((layer(z) for z in planes), cap=184)
    lo, hi = np.nanpercentile(t.sample(layer(center)), [0.3, 99.7])
    if not np.isfinite(lo + hi) or hi <= lo:
        raise ValueError("Insufficient dynamic range")

    def linear(arr):
        return np.clip((np.nan_to_num(arr, nan=lo) - lo) * (255.0 / (hi - lo)), 0, 255).astype(
            np.uint8
        )

    views = []
    for depth in NORMAL:
        v = t.sample(locations + depth * normals)
        pixels = np.zeros(active.shape + (2,), np.uint8)
        pixels[active, 0] = linear(v)
        pixels[active, 1] = np.isfinite(v).astype(np.uint8) * 255
        views.append(dict(offset=depth, view=png(pixels), missing=int((~np.isfinite(v)).sum())))
    frames = []
    for z in planes:
        image = linear(t.sample(layer(z))).reshape(SIZE, SIZE)
        frames.append(dict(z=z, view=png(image), lines=section_lines(data, flags, z, origin)))
    return dict(
        label=scan.alias,
        stamp=scan.stamp,
        pitch=scan.pitch,
        row=i,
        col=j,
        point=[x - j, y - i],
        center=mid.tolist(),
        mm_per_cell=float(scan.pitch / pitch[0] / 1000.0),
        cols=NX,
        rows=NY,
        ppq=PPQ,
        size=SIZE,
        stats=stats,
        shown_z=center,
        limits=[lo, hi],
        origin=origin.tolist(),
        flags=flags.tolist(),
        views=views,
        frames=frames,
        tiles=len(t.pages),
        received_bytes=sum(t.sizes.values()),
    ), t.digests


def run(case, before, after, dest, cache, fetch=False, mode="density"):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if any(dest.resolve().is_relative_to(p.resolve()) for p in (before, after, cache)):
        raise ValueError("Use a separate output folder")
    if any(cache.resolve().is_relative_to(p.resolve()) for p in (before, after, dest)):
        raise ValueError("Keep the CT cache separate")
    t, checks = prepare(before, after, case, cache, fetch, mode)
    template = Path(__file__).with_name("fine_view.html").read_text("utf8")
    text = json.dumps(t, separators=(",", ":"), ensure_ascii=True, allow_nan=False).replace(
        "<", r"\u003c"
    )
    if template.count("__DATA__") != 1:
        raise ValueError("Wrong viewer template")
    dest.mkdir(parents=True)
    public = {k: v for k, v in t.items() if k not in ["frames", "views", "flags"]}
    public.update(tile_sha256=checks, outside=[item["missing"] for item in t["views"]])
    with (dest / "source.json").open("x", encoding="utf8") as f:
        json.dump(public, f, indent=2, allow_nan=False)
    with (dest / "review.html").open("x", encoding="utf8") as f:
        f.write(template.replace("__DATA__", text))
    print(t["label"], t["stats"]["old_here"], t["stats"]["new_here"], dest / "review.html")
    return t


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=sorted(SCANS))
    for key in ("before", "after", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--cache", type=Path, required=True, help="Local tile directory")
    p.add_argument("--fetch", action="store_true", help="Only enable after checking the CT terms")
    p.add_argument("--mode", choices=("density", "strain"), default="density")
    run(**vars(p.parse_args()))
