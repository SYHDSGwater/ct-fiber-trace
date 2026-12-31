"""Show why merely subdividing a flat approximation cannot recover a fold.

The default is a small, offline demonstration of the integer source test.
Pass a locally built extended checker for a complete write and replay.
"""

from pathlib import Path
import argparse
import json
import numpy as np

from chart_certificate import UNIT, MICRO, check_cells
from chart_patch import planar, pull, interpolate, comparison_bound, run
from fine_strip import write_surface
from run_cut import dump


def crest():
    v, u = np.indices((37, 37))
    z = 100 + np.maximum(0.0, 2.5 - 1.25 * np.abs(u - 18)) + 0.7 * np.cos((u + v) * 0.28)
    source = np.stack([100 + u * 6.25, 150 + v * 6.25, z], axis=-1).astype(np.float32)
    coarse = source[::4, ::4].copy()
    addresses = np.stack([u, v], axis=-1).astype(np.int64)[::4, ::4] * UNIT
    prior = np.ones(u.shape, dtype=bool)
    prior[:, 18:21] = False
    return source, coarse, addresses, prior


def measure(source, old, uv, xyz, k):
    present = np.ones_like(old[:-1, :-1])
    before = old[1:, 1:] & old[:-1, 1:] & old[1:, :-1] & old[:-1, :-1]
    existing = np.zeros(xyz.shape[:2], bool)
    existing[::k, ::k] = old[::4, ::4]
    ids = np.arange(existing.size, dtype=np.int64)
    area = np.ones((xyz.shape[0] - 1, xyz.shape[1] - 1), bool)
    error, ep = check_cells(source, before, present, xyz, existing, ids, uv.reshape(-1, 2), area)
    if np.any(error < 0) or (np.abs(ep) > 10000).any():
        raise ArithmeticError("The artificial chart has a missing correspondence")
    return dict(
        cells=len(error),
        maximum=float(error.max()) / MICRO,
        endpoint=float(ep.max()) / MICRO,
        above_one=int((error > MICRO).sum()),
    )


def figure(data, series):
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="966" height="395" viewBox="0 0 966 395" role="img" aria-label="Cross section of a synthetic crease at three sampling densities">',
        '<rect width="966" height="395" fill="#f6f4ef"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#142d3d">',
        '<text x="24" y="39" font-size="24" font-weight="bold">The crest between two samples</text>',
        '<text x="24" y="65" font-size="14">One synthetic cross section, height exaggerated. Error bounds below cover the entire patch.</text>',
    ]
    color = ["#b8462d", "#b8462d", "#047569"]

    def coords(x, y):
        return x * 16, 242 - 36 * (y - 100)

    def points(z):
        return [coords(u, h) for u, h in zip(np.linspace(0, 16, len(z)), z)]

    def path(p, c, width):
        line = " ".join(f"{x:.2f},{y:.2f}" for x, y in p)
        items.append(
            f'<polyline points="{line}" fill="none" stroke="{c}" stroke-width="{width}" stroke-linejoin="round"/>'
        )

    for i, (label, key) in enumerate(
        [("Coarse", "coarse"), ("Linear 2x", "linear"), ("Source 2x", "refined")]
    ):
        items.extend(
            [
                f'<g transform="translate({33 + i * 313},0)">',
                f'<text y="112" font-size="19" font-weight="bold">{label}</text>',
                '<path d="M0 283H256" stroke="#bdc9cb"/>',
            ]
        )
        path(points(series[0]), "#a9b7ba", 6)
        samples = points(series[i + 1])
        path(samples, color[i], 2.5)
        for x, y in samples:
            items.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.0" fill="{color[i]}" stroke="#f6f4ef"/>'
            )
        bound = data[key]["maximum"]
        items.extend(
            [
                f'<text y="316" font-size="22" font-weight="bold" fill="{color[i]}">{bound:.3f} voxels</text>',
                "</g>",
            ]
        )
    items.extend(
        [
            '<text x="25" y="366" font-size="14">Gray line = input triangles. Dots = raster samples. The original coarse points are identical in all three.</text>',
            "</g></svg>",
        ]
    )
    return "".join(items)


def example(dest, kernel=None):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a fresh directory")
    src, coarse, grid, prior = crest()
    addresses = interpolate(grid, 2)
    control = planar(coarse, 2)
    points = pull(src, addresses, coarse, 2)
    if not np.array_equal(points[::2, ::2], coarse):
        raise ValueError("Coarse points changed")
    report = dict(
        coarse=measure(src, prior, grid, coarse, 1),
        refined=measure(src, prior, addresses, points, 2),
        geometric_replay=False,
    )
    # The linear baseline itself can miss the source at new vertices.
    baseline = comparison_bound(src, addresses, control)
    report["linear"] = dict(
        maximum=baseline["worst_millionths"] / MICRO, endpoint=baseline["vertex_millionths"] / MICRO
    )
    if (
        not report["refined"]["maximum"]
        <= 1.0
        < min(report["coarse"]["maximum"], report["linear"]["maximum"])
    ):
        raise ArithmeticError("Unexpected profile")
    dest.mkdir(parents=True)
    if kernel:
        pair = dest / "pair"
        for key, x, mask, scale in [
            ("original/input", src, prior, 0.16),
            ("variant/input", src, np.ones_like(prior), 0.16),
            ("strict/review-cut", coarse, prior[::4, ::4], 0.04),
            ("delivery/margin", coarse, np.ones_like(prior[::4, ::4]), 0.04),
        ]:
            write_surface(pair / (key + ".tifxyz"), x, mask, [scale, scale])
        patch = dest / "local"
        a = run("make", pair, patch, 4, 4, kernel)
        b = run("check", pair, patch, 4, 4, kernel)
        if (
            a != b
            or not b["ok"]
            or b["max_millionths"] != round(report["refined"]["maximum"] * MICRO)
        ):
            raise ArithmeticError("Inconsistent checked result")
        report["geometric_replay"] = True
    series = [src[16, 12:29, 2], coarse[4, 3:8, 2], control[8, 6:15, 2], points[8, 6:15, 2]]
    with (dest / "crest.svg").open("x", encoding="utf8") as f:
        f.write(figure(report, series))
    dump(dest / "example.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--kernel", type=Path)
    print(json.dumps(example(**vars(parser.parse_args())), indent=2))
