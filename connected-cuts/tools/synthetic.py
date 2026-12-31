"""Offline deterministic bridge demonstration. Only the two generated charts are used."""

from pathlib import Path
import hashlib
import json
import numpy as np
import tifffile

from grid import describe, retained
from cover import build, priced
from strip_solver import solve
from strip_cost import measure, cleanup, cells
from component_cut import export
from example_geometry import bridge, save_surface


def _paths(mask, color, x, y, k):
    rows = []
    for i, line in enumerate(mask):
        change = np.diff(np.r_[0, line.astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1)):
            rows.append(f"M{a},{i}h{b - a}v1H{a}Z")
    return (
        f'<path fill="{color}" transform="translate({x} {y}) scale({k})" '
        f'shape-rendering="crispEdges" d="{"".join(rows)}"/>'
    )


def figure(g, examples):
    """Each colored rectangle is computed from the exported quad masks."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 910" width="1240" height="910">',
        "<title>Connected Cuts on two intersecting synthetic charts</title>",
        "<desc>Shared-area greedy cutting bisects a narrow neck. Routing keeps the neck connected, and protecting a wider band helps it survive cleanup.</desc>",
        '<rect width="1240" height="910" fill="#f5f5f0"/>',
        '<rect width="1240" height="64" fill="#0b2429"/>',
    ]

    def label(x, y, s, size=17, color="#143330", bold=False):
        weight = 650 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}">{s}</text>'
        )

    label(34, 41, "CONNECTED CUTS", 20, "#68e6bf", True)
    label(1000, 41, "SYNTHETIC EXAMPLE", 17, "#dfe9e6")
    label(34, 116, "One narrow connection, three ways to cut", 36, bold=True)
    label(
        34,
        149,
        "Two planar charts intersect along a line. Every option clears the same 30 conflicting quad pairs.",
        19,
        "#486361",
    )
    titles = ["Area greedy", "Connected route", "Protected strip"]
    comments = [
        "A gap divides the main chart",
        "Connected before cleanup",
        "Operator protects seven rows",
    ]
    for i, ((cut, row), title, desc) in enumerate(zip(examples, titles, comments)):
        x = 34 + 398 * i
        svg.append(
            f'<rect x="{x}" y="181" width="376" height="613" rx="10" fill="white" stroke="#c5d5d0"/>'
        )
        label(x + 20, 223, title, 25, bold=True)
        label(x + 20, 251, desc, 16, "#486361")
        label(x + 20, 293, "Input area kept", 16)
        label(x + 225, 293, f"{100 * row['retained']:.3f}%", 19, bold=True)
        label(x + 20, 324, "Weakest core piece", 16)
        label(
            x + 225,
            324,
            f"{100 * row['min_core']:.2f}%",
            19,
            "#07674c" if row["core_pass"] else "#a4320b",
            True,
        )
        eligible = g.ok[15:105, :160]
        after = retained(g, cut)[15:105, :160]
        clean, _ = cleanup(g.valid & ~cut, 3)
        new = cells(clean)[15:105, :160] & eligible
        for j, (s, m) in enumerate(
            [("First chart after cut", after), ("First chart after strip cleanup", new)]
        ):
            y = 372 + 214 * j
            label(x + 20, y, s, 16, bold=True)
            svg.append(
                f'<rect x="{x + 19}" y="{y + 12}" width="338" height="186" rx="4" fill="#0a242a"/>'
            )
            svg.append(_paths(eligible, "#435d61", x + 28, y + 15, 2))
            svg.append(_paths(m, "#7ad6c2", x + 28, y + 15, 2))
            if j == 0:
                svg.append(_paths(eligible & ~after, "#ff7845", x + 28, y + 15, 2))
    for i, (c, s) in enumerate(
        [("#359980", "Kept"), ("#ff7845", "Cut away"), ("#435d61", "Lost after cleanup")]
    ):
        x = 34 + [0, 110, 240][i]
        svg.append(f'<rect x="{x}" y="818" width="16" height="16" rx="2" fill="{c}"/>')
        label(x + 24, 832, s, 16)
    label(
        34,
        866,
        "Statistics use both charts. Images show the first chart only. Cleanup erodes three rows of boundary vertices",
        17,
        "#3f5b59",
    )
    label(
        34,
        891,
        "and keeps the largest 4-connected vertex component. Real scrolls need separate inspection.",
        17,
        "#3f5b59",
    )
    svg.append("</svg>")
    return "\n".join(svg)


def demo(out, kernel=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    g, pairs = bridge()
    src = save_surface(out / "input.tifxyz", g)
    if kernel is not None:
        from fast_census import pairs_for

        observed, record = pairs_for(g, executable=kernel)
        if not np.array_equal(observed, pairs):
            raise ArithmeticError("Analytic and measured crossings differ")
    lk = np.zeros_like(g.valid)
    lk[57:64, 76:86] = True
    with (out / "keep.tif").open("xb") as f:
        tifffile.imwrite(f, lk.astype(np.uint8) * 255, metadata=None)
    basic = priced(g, build(g, pairs), g.area)
    examples = []
    result = {}
    for name, lock in (("greedy", None), ("route", None), ("protected", lk)):
        if name == "greedy":
            cut = basic
            info = dict(choice=dict(method=name, **describe(g, cut, pairs)))
        else:
            cut, info = solve(g, pairs, lock, mode="strip")
        row = info["choice"].copy()
        row["strip"] = measure(g, cut)
        row["sha256"] = hashlib.sha256(np.packbits(cut)).hexdigest()
        folder = export(src, out / name, g, cut, info)
        if kernel is not None:
            from grid import read

            post, _ = pairs_for(read(folder), executable=kernel)
            if len(post):
                raise ArithmeticError("Unresolved synthetic contact")
        if row["unresolved_pairs"]:
            raise ArithmeticError("Incomplete crossing cover")
        examples.append((cut, row))
        result[name] = row
    if (
        result["greedy"]["core_pass"]
        or not result["route"]["core_pass"]
        or not result["protected"]["core_pass"]
        or (lk & examples[2][0]).any()
        or result["protected"]["strip"]["area"] <= 1.8 * result["route"]["strip"]["area"]
    ):
        raise ArithmeticError("Illustrative case changed. Check versions and data.")
    with (out / "example.svg").open("x", encoding="utf8") as f:
        f.write(figure(g, examples))
    with (out / "comparison.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result
