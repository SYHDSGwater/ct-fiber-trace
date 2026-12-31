"""Prepare an offline, same-coordinate comparison. All CT stays local."""

from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import json
import numpy as np

from scan_tiles import SCANS, Tiles
from review_sites import selected
from ct_examples import SIZE, PPQ, crop, cuts, png, overview


def _nearby(g, c):
    # Every eligible side or diagonal is at most 60. Expand the display
    # box by this amount before fetching any triangle from the full mesh.
    pts = g.xyz[:-1, :-1]
    ok = g.ok.copy()
    for i, (lo, hi) in enumerate(
        ((c.x0, c.x0 + SIZE), (c.y0, c.y0 + SIZE), (c.level - 3, c.level + 3))
    ):
        ok &= (pts[..., i] >= lo - 61) & (pts[..., i] <= hi + 61)
    return replace(g, ok=ok)


def draw_site(g, masks, view, site, tiles):
    axial = tiles.sample(view.xy)
    if not np.isfinite(axial).all():
        raise ValueError("CT field of view crosses a scan boundary")
    intensity = tiles.sample(view.samples)
    # Keep a single linear display window across stages, offset depths and methods.
    low, high = np.percentile(axial, [0.5, 99.5])
    if high <= low:
        raise ValueError("No intensity range inside the chosen XY window")

    def gray(v):
        raw = np.nan_to_num(v, nan=low)
        return np.clip(255.0 * (raw - low) / (high - low), 0.0, 255.0).astype(np.uint8)

    y, x = view.iy, view.ix
    valid = g.ok[y, x]
    signal = np.zeros(y.shape, np.uint8)
    signal[valid] = gray(intensity)
    outside = np.zeros_like(valid)
    outside[valid] = ~np.isfinite(intensity)
    panels = []
    for mask in masks:
        rgb = np.repeat(signal[..., None], 3, axis=2)
        rgb[outside] = [48, 38, 56]
        rgb[~mask[y, x]] = [9, 27, 34]
        panels.append(png(rgb))
    origin = (view.col - int(x[0, 0]) + 0.5, view.row - int(y[0, 0]) + 0.5)
    texture = dict(frames=panels, center=[round(q * PPQ, 2) for q in origin], shape=list(y.shape))
    raw = gray(axial).reshape(3, SIZE, SIZE)
    small = _nearby(g, view)
    face = np.zeros_like(g.ok)
    face[y, x] = g.ok[y, x]
    patch = replace(g, ok=face)
    slices = []
    for k, dz in enumerate([-3, 0, 3]):
        z = view.level + dz
        slices.append(
            dict(
                image=png(raw[k]),
                level=round(z, 2),
                lines=cuts(small, view, masks, z),
                local=cuts(patch, view, masks, z),
            )
        )
    spot = site["spot"]
    return dict(
        **site,
        texture=texture,
        slices=slices,
        limit=[round(float(low), 2), round(float(high), 2)],
        outside=int(outside.sum()),
        present=[bool(x[spot]) for x in masks],
    )


def prepare_review(src, trace, output, case, cache, fetch=False):
    scan = SCANS[case]
    g, raw, strip, metrics, spots = selected(Path(src), Path(trace), Path(output), case)
    pages = [crop(g, s["spot"]) for s in spots]
    tiles = Tiles(scan, cache, fetch)
    tiles.preload([p for x in pages for p in (x.samples, x.xy)])
    masks = raw + strip[1:]
    gallery = [draw_site(g, masks, c, s, tiles) for s, c in zip(spots, pages)]
    if case == "cost":
        gallery.reverse()
    return dict(
        id=Path(trace).name,
        case=case,
        scan=scan.alias + " · " + scan.stamp,
        pitch=scan.pitch,
        shape=list(g.ok.shape),
        tile_bytes=sum(tiles.sizes.values()),
        metrics=metrics,
        size=SIZE,
        gallery=gallery,
        maps=[overview(g, raw), overview(g, [raw[0]] + strip[1:])],
        hashes=tiles.digests,
    )


def html(data):
    tpl = Path(__file__).with_name("strip_review.html").read_text("utf8")
    record = {k: v for k, v in data.items() if k != "hashes"}
    return tpl.replace(
        "__REVIEW_JSON__",
        json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


def deliver(data, out):
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    with (out / "review.html").open("x", encoding="utf8") as f:
        f.write(html(data))
    subset = {k: v for k, v in data.items() if k not in ("gallery", "maps")}
    subset["sites"] = [
        {k: s[k] for k in ("spot", "method", "phase", "present", "limit", "outside")}
        for s in data["gallery"]
    ]
    with (out / "source.json").open("x", encoding="utf8") as f:
        json.dump(subset, f, indent=2, allow_nan=False)
    return out / "review.html"
