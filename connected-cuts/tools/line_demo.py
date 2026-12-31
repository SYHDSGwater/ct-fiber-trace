"""A synthetic line through two offset flat sheets with analytically known conflicts."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from grid import from_arrays, unique_pairs, describe
from component_cut import export
from example_geometry import save_surface
from fiber_paths import links, TraceIndex
from trace_locks import request, reroute, base_support, supported
from run_cut import dump


def build_case(compact=False):
    width = 111 if compact else 161
    slot = width + 10
    xyz = np.full((86, slot + 91, 3), -1.0, np.float32)
    r, c = np.indices((86, width))
    xyz[:, :width] = np.stack([c + 10.0, r + 10.0, np.full_like(c, 70.0)], axis=-1)
    r, c = np.indices((86, 91))
    xyz[:, slot:] = np.stack([c * 0.0 + 60.43, r + 76.37, c + 29.62], axis=-1)
    s = from_arrays(xyz, np.any(xyz != -1.0, axis=-1))
    rows = []
    # The crossing is inside column 50 in the XY sheet and 40 in the YZ sheet.
    for i in range(85):
        for j in range(85):
            if max(10 + i, 76.37 + j) < min(11 + i, 77.37 + j):
                rows.append((i, 50, j, slot + 40))
    pairs = unique_pairs(s, *np.array(rows).T)
    prior = np.zeros_like(s.valid)
    prior[66:, 50] = True
    trace = np.array([[float(v), 85.32, 70.0] for v in np.linspace(36.25, 87.25, 52)])
    return s, pairs, prior, trace


def example_plot(grid, prior, new, trace, stats):
    """Display two masks on the same synthetic chart, with its indicated step path."""
    base = base_support(grid)
    valid = [supported(grid, base, m, "early") for m in (prior, new)]
    bg = "#092027"
    pale = "#d6e6e3"
    gold = "#ffe49c"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 1024 444">',
        "<title>One marked synthetic path before and after a change of cuts</title>",
        f'<rect width="1024" height="444" rx="18" fill="{bg}"/>',
        '<g font-family="Arial,Helvetica,sans-serif">',
    ]

    def label(x, y, text, size=16, color=pale, bold=400):
        parts.append(
            f'<text x="{x}" y="{y}" font-weight="{bold}" font-size="{size}" fill="{color}">{text}</text>'
        )

    label(32, 39, "SYNTHETIC EXAMPLE    /    CONNECTED CUTS", 13, "#76d2c0", 700)
    label(32, 83, "Keep an indicated line through cleanup", 32, "#f6fbfa", 700)
    label(32, 113, "The same two sheets intersect. The cut can move to the other sheet.", 18)
    row = 64
    col = 21
    delta = 7
    for k, survivors in enumerate(valid):
        x = 32 + 492 * k
        color = ["#ffad82", "#6be8ca"][k]
        number = stats["prior"] + k * stats["restored"]
        label(
            x,
            158,
            ("Prior" if k == 0 else "Protected") + f"     {number} / 51 steps",
            20,
            color,
            700,
        )
        seg = []
        for i, j in np.argwhere(survivors[row : row + 21, col : col + 66]):
            seg.append(f"M{x + int(j) * delta} {179 + int(i) * delta}h{delta}v{delta}h-{delta}Z")
        parts.append(f'<path d="{"".join(seg)}" fill="{color}" opacity=".6"/>')
        pts = (trace[:, :2] - [10 + col, 10 + row]) * delta + [x, 179]
        y = pts[0, 1]
        parts.append(
            f'<path d="M{pts[0, 0]} {y}H{pts[-1, 0]}" stroke="{gold}" stroke-width="3.3"/>'
        )
        for i, (u, v) in enumerate(pts):
            ok = survivors[int(trace[i, 1] - 10), int(trace[i, 0] - 10)]
            parts.append(
                f'<circle cx="{u}" cy="{v}" r="2.6" stroke="{gold}" fill="{gold if ok else bg}"/>'
            )
        label(x, 359, "Colored cells show surviving quads on the indicated sheet.", 15)
    label(
        32,
        405,
        "Gold rings mark unsupported points. The smaller chart in the control keeps its prior cut because of the area budget.",
        15,
        gold,
    )
    parts.append("</g></svg>")
    return "".join(parts)


def make(out, kernel=None):
    s, pairs, prior, trace = build_case()
    if out.exists():
        raise FileExistsError("Use an unused output")
    if kernel is not None:
        from fast_census import pairs_for

        found, _ = pairs_for(s, 2, kernel)
        if not np.array_equal(found, pairs):
            raise ArithmeticError("Unexpected synthetic conflicts")
    obs = TraceIndex(trace).assign(s.xyz.astype(float), s.ok)
    weight = links(trace, np.array([0, len(trace)]))
    base = base_support(s)
    ends, q = request(obs, weight, s, base, threshold=10.0)
    candidate, report = reroute(s, pairs, prior, q, weight[ends], "early")
    small, sp, first, mark = build_case(compact=True)
    alt = TraceIndex(mark).assign(small.xyz.astype(float), small.ok)
    e, r = request(alt, weight, small, base_support(small), threshold=10.0)
    unchanged, control = reroute(small, sp, first, r, weight[e], "early")
    if not np.array_equal(unchanged, first) or control["status"] != "raw area limit":
        raise ArithmeticError("A compact example exceeded its area budget")
    report["compact_status"] = control["status"]
    if not report["restored"] or report["final"]["unresolved_pairs"]:
        raise ArithmeticError("Failed to restore the demo")
    out.mkdir(parents=True)
    src = save_surface(out / "source", s)
    dump(out / "lines.json", dict(voxel_um=2.4, lines=[trace.tolist()]))
    for name, m in [("prior", prior), ("protected", candidate)]:
        f = export(src, out / name, s, m, dict(choice=describe(s, m, pairs)))
        if kernel is not None:
            from run_cut import check_written

            check_written(s, f, m, pairs, kernel, 2)
    with (out / "trace.svg").open("x", encoding="utf8") as f:
        f.write(example_plot(s, prior, candidate, trace, report))
    dump(out / "trial.json", report)
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--kernel", type=Path)
    data = make(**vars(p.parse_args()))
    print(
        "Supported steps",
        data["prior"],
        "to",
        data["prior"] + data["restored"],
        "of",
        data["requested"],
    )
