"""Render a single, local side-by-side evidence sheet from registered CT samples.

The same two source images are shared by both columns. Only mask visibility
and the zero-depth intersections of retained faces differ between the methods.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from html import escape
from itertools import groupby
from operator import itemgetter
import math
import re

from acquire import get_case
from wide_view import make, deliver, SCANS


def _png(image):
    if not re.fullmatch(r"data:image/png;base64,[0-9a-zA-Z+/=]+", image):
        raise ValueError("Expected a locally encoded grayscale or intensity image")
    return image


def visible_rows(flags, bit, scale):
    pieces = []
    for y, seq in enumerate(flags):
        idx = [c for c, f in enumerate(seq) if f & bit]
        for key, run in groupby(enumerate(idx), lambda p: p[1] - p[0]):
            cols = list(map(itemgetter(1), run))
            pieces.append(
                f"M{cols[0] * scale} {y * scale}h{len(cols) * scale}v{scale}H{cols[0] * scale}Z"
            )
    return "".join(pieces)


def line_path(lines, bit, start):
    parts = []
    for entry in lines:
        if entry[0] & bit:
            x, y, u, v = entry[start : start + 4]
            if not all(math.isfinite(float(k)) for k in (x, y, u, v)):
                raise ValueError("Invalid segment")
            parts.append(f"M{x} {y}L{u} {v}")
    return "".join(parts)


def plot(d, profile="strip", phase=None):
    if phase is None:
        phase = d["phase"]
    if phase not in (0, 1) or profile not in ("area", "strip"):
        raise ValueError("Invalid display choice")
    index = [1 + 2 * phase, 2 + 2 * phase]
    z = d["selected_z"]
    base = next(r for r in d["levels"] if r["depth"] == 0)
    section = next(r for r in d["slices"] if r["z"] == z)
    surf = _png(base["view"])
    axis = _png(section["view"])
    w, h, axis_size = d["cols"] * d["ppq"], d["rows"] * d["ppq"], d["size"]
    sx, sy = [(n + 0.5) * d["ppq"] for n in d["point"]]
    ax, ay = [a - b + 0.5 for a, b in zip(d["center"][:2], d["origin"])]
    stroke = ["#ffb279", "#58ead0"]
    paper = "#0b2026"
    light = "#f1f7f4"
    muted = "#afc6c6"
    start = [
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="100%" viewBox="0 0 1240 1130" role="img">'
    ]
    start.append(
        "<title>" + escape(d["scan"]) + " · same CT locations on two alternative cuts</title>"
    )
    start.append(f'<rect width="1240" height="1130" rx="16" fill="{paper}"/><defs>')
    start.append(f'<image id="source" width="{w}" height="{h}" xlink:href="{surf}"/>')
    start.append(f'<image id="ct" width="{axis_size}" height="{axis_size}" xlink:href="{axis}"/>')
    for i in index:
        path = visible_rows(d["flags"], 1 << i, d["ppq"])
        if not path:
            path = "M0 0Z"
        start.append(f'<clipPath id="show{i}"><path d="{path}"/></clipPath>')
    start.append('</defs><g font-family="Arial,Helvetica,sans-serif">')

    def text(x, y, s, size=17, fill=light, bold=400, align="start"):
        start.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{align}" fill="{fill}">{escape(str(s))}</text>'
        )

    def overlay(key, paths, color):
        for width, style, opacity in ((key + 3, "#041114", 0.94), (key, color, 1.0)):
            start.append(
                f'<path d="{paths}" stroke="{style}" opacity="{opacity}" stroke-width="{width}" fill="none" stroke-linecap="round"/>'
            )

    def sight(x, y, r):
        for style, width in [("#041114", 4.5), ("#ffef9d", 2.3)]:
            start.append(
                f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="{style}" stroke-width="{width}"/>'
            )

    header = "After strip cleanup" if phase else "Before strip cleanup"
    text(
        38,
        39,
        d["scan"] + "   /   " + d["stamp"] + "    ·    " + str(d["pitch"]) + " µm per voxel",
        18,
        "#91cfc7",
        600,
    )
    text(1202, 39, "LOCAL REVIEW     /     CONNECTED CUTS", 15, muted, 600, "end")
    text(38, 90, header, 38, light, 700)
    text(1202, 86, "Chart window      64 × 44 quads", 19, muted, 400, "end")
    start.append('<path stroke="#395058" d="M38 112H1202M620 140V995"/>')
    for col, i in enumerate(index):
        bit = 1 << i
        anchor = 38 + col * 599
        title = "Windcheck reference" if col == 0 else "Connected Cuts · " + profile.title()
        color = stroke[col]
        text(anchor, 155, title, 25, color, 700)
        text(anchor + 565, 155, f"{d['local'][i]['mm2']:.2f} mm² in view", 19, light, 500, "end")
        start.append(
            f'<svg x="{anchor}" y="178" width="565" height="388.44" viewBox="0 0 {w} {h}" overflow="hidden">'
        )
        start.append(
            f'<rect width="{w}" height="{h}" fill="#041317"/><use xlink:href="#source" clip-path="url(#show{i})"/>'
        )
        overlay(3.0, line_path(section["lines"], bit, 5), color)
        sight(sx, sy, 14.0)
        start.append("</svg>")
        text(anchor, 598, "Sampled CT at the surface", 17, muted)
        text(
            anchor + 565,
            598,
            f"{100 * d['totals'][i]:.3f}% of original grid area",
            17,
            light,
            500,
            "end",
        )
        x = anchor + 70
        start.append(
            f'<svg x="{x}" y="632" width="425" height="425" viewBox="0 0 {axis_size} {axis_size}" overflow="hidden">'
        )
        start.append('<use xlink:href="#ct"/>')
        overlay(1.9, line_path(section["lines"], bit, 1), color)
        sight(ax, ay, 9.0)
        width = 500 / d["pitch"]
        start.append(
            f'<rect x="12" y="403" width="{width + 96}" height="34" rx="5" fill="#07161b" opacity=".88"/><path d="M23 420h{width}" stroke="white" stroke-width="3"/>'
        )
        text(32 + width, 426, "500 µm", 16, light, 700)
        start.append("</svg>")
        text(
            anchor + 282.5,
            1088,
            f"XY section at z = {z}   ·   retained intersections",
            17,
            muted,
            400,
            "middle",
        )
    text(
        620,
        1116,
        "Yellow rings mark corresponding locations. Only the XY panels use a physical scale bar. Review the surrounding layers in the atlas.",
        15,
        muted,
        400,
        "middle",
    )
    start.append("</g></svg>")
    return "".join(start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=sorted(SCANS))
    p.add_argument("result", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--fetch", action="store_true", help="Access only material you are permitted to use"
    )
    p.add_argument("--site", type=int, default=0)
    a = p.parse_args()
    if a.dest.exists() or any(
        a.dest.resolve().is_relative_to(x.resolve()) for x in (a.cache, a.result)
    ):
        raise ValueError("Use a new output folder outside the inputs")
    import json

    cmp = json.loads((a.result / "comparison.json").read_bytes())
    profile = cmp["profile"]
    src, trace = get_case(a.cache, a.case, a.fetch)
    d, hashes = make(src, trace, a.result, a.case, a.cache / "ct", a.fetch, a.site)
    picture = plot(d, profile)
    deliver(d, hashes, a.dest)
    with (a.dest / "plate.svg").open("x", encoding="utf8") as f:
        f.write(picture)
    print("Keep both local outputs in a permitted environment.")


if __name__ == "__main__":
    main()
