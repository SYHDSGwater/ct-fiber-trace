"""Inspect a local refinement on real CT. Keep generated pages and scans private.

Use --case four --transform ... for a registered view in the high-resolution
PHerc1667 scan. Optional ink seeds are for inspection only.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from chart_certificate import (
    UNIT,
    integer_xyz,
    source_at,
    distance_squared,
    ceiling,
    edge_error,
    interior_error,
    bounds,
    EDGES,
)
from chart_patch import read_inputs, verify_saved, region, rectangular, interpolate, planar
from ct_examples import png
from fiber_paths import TraceIndex, PITCH
from grid import read, from_arrays
from ink_site import Native, SCAN, project
from label_space import mapper
from point_windows import codes
from resampled_traces import same_chart
from scan_tiles import SCANS, Tiles
from stos_points import CATEGORIES
from wide_view import section_lines, PPQ

SIZE = 512
DENSITY = 96
DEPTH = (-8, -4, 0, 4, 8)


def values(xyz, uv, mesh):
    """Reuse the verified chart domain for a like-for-like error map."""
    node = integer_xyz(xyz)
    vertex = integer_xyz(mesh)
    q = uv.tolist()
    grid = np.zeros((len(q) - 1, len(q[0]) - 1), np.int64)
    for i, j in np.ndindex(grid.shape):
        cells = [q[i][j], q[i][j + 1], q[i + 1][j], q[i + 1][j + 1]]
        p = [vertex(j, i), vertex(j + 1, i), vertex(j, i + 1), vertex(j + 1, i + 1)]
        bound = interior_error(node, cells, p, bounds(cells))
        for a, b in EDGES:
            bound = max(bound, edge_error(node, cells[a], cells[b], p[a], p[b]))
        for v, x in zip(cells, p):
            bound = max(bound, ceiling(distance_squared(source_at(node, *v, 1), x, UNIT), UNIT))
        grid[i, j] = bound
    return grid


def annotations(labels, anchor, width, base, full, refined, convert, scale):
    with np.load(labels / "PHerc1667.npz", allow_pickle=False) as f:
        if f["names"].tolist() != list(CATEGORIES):
            raise ValueError("Unexpected seed file")
        x = f["x"][f["tag"] == 0]
    before, after = same_chart(TraceIndex(x), convert(full), base.ok, full.ok)
    a, b = (codes(q, mask, len(x)) for q, mask in [(before, base.ok), (after, full.ok)])
    ids, q, d = after
    gain = (a[ids, 2] < 2) & (b[ids, 2] >= 2) & (q == anchor).any(1)
    if not gain.any():
        return [], None
    pts = x[ids[gain]]
    positions = convert(refined)
    valid, cell, dist = TraceIndex(pts).assign(positions, refined.ok)
    keep = dist.max(1) <= 40
    if not keep.any():
        return [], None
    ordered = valid[keep]
    focus = int(np.argmin(d[gain][ordered].max(1)))
    marks = []
    for step, (n, ind) in enumerate(zip(ordered, cell[keep, 0])):
        r, c = divmod(int(ind), refined.ok.shape[1])
        tri = positions[r : r + 2, c : c + 2].reshape(4, 3)
        delta, at, _, _ = project(pts[n], tri)
        marks.append(
            [
                float(at[0] + c) / width,
                float(at[1] + r) / width,
                *map(float, pts[n] * scale),
                float(delta * PITCH),
                int(step == focus),
            ]
        )
    return marks, pts[ordered[focus]] * scale


def inspect(fine, patch, kernel, workers, case, transform=None, labels=None):
    info = json.loads((patch / "report.json").read_bytes())
    k = info["chosen"]
    row, col = info["row"], info["col"]
    if info["radius"] != 4:
        raise ValueError("This viewer uses nine-by-nine patches")
    src, a, b, prior, candidate, pitch = read_inputs(fine)
    roi = region(candidate.ok.shape, row, col, 4)
    check = verify_saved(
        patch, src, a, b, prior, candidate, roi, pitch, kernel, workers, adjust=True
    )
    refined = read(patch / "patch.tifxyz")
    uv = np.load(patch / "addresses.npy", allow_pickle=False)
    chart = uv[::k, ::k]
    expanded = interpolate(chart, k)
    coarse = candidate.xyz[rectangular(roi)]
    control = planar(coarse, k)
    surfaces = [coarse, control, refined.xyz]
    maps = [values(src, t, x) for t, x in zip((chart, expanded, uv), surfaces)]
    if int(maps[-1].max()) != check["max_millionths"]:
        raise ArithmeticError("Wrong maximum error")
    previous = prior.ok[roi]
    marks = []
    focus = None
    if transform:
        if case != "four":
            raise ValueError("This registration applies only to PHerc1667")
        scan = SCAN
        factor = PITCH / SCAN.pitch
        convert = mapper(transform, "1667")
        if labels:
            marks, focus = annotations(
                labels,
                row * candidate.ok.shape[1] + col,
                k,
                prior,
                candidate,
                refined,
                convert,
                factor,
            )
        surfaces = [convert(from_arrays(q, np.ones(q.shape[:2], bool))) * factor for q in surfaces]
    else:
        if labels:
            raise ValueError("Specify the matching registration first")
        scan = SCANS[case]
        surfaces = [v.astype(float) for v in surfaces]
    if focus is None:
        focus = surfaces[0][4:6, 4:6].mean(axis=(0, 1))
    stats = dict(
        row=row,
        col=col,
        factor=k,
        shape=9,
        kept=int(previous.sum()),
        marks=marks,
        errors=[q.tolist() for q in maps],
        source_pitch=SCANS[case].pitch,
        stamp=scan.stamp,
        name=scan.alias,
        pitch=scan.pitch,
        old=previous.tolist(),
        extent=DENSITY * 9,
        size=SIZE,
        point=focus.tolist(),
        max_stretch=check["worst_scale"],
        adjusted=info.get("adjusted", False),
    )
    return stats, surfaces, scan


def evaluate_points(x):
    n = len(x) - 1
    step = 9 * DENSITY // n
    if n * step != 9 * DENSITY:
        raise ValueError("Unsupported grid scale")
    y, x0 = np.indices((step * n, step * n), np.int32)
    i, j = y.ravel() // step, x0.ravel() // step
    h = ((x0.ravel() % step) + 0.5) / step
    v = ((y.ravel() % step) + 0.5) / step
    a = x[i, j]
    b = x[i, j + 1] - a
    c = x[i + 1, j] - a
    d = x[i + 1, j + 1] - a
    p = (
        a
        + b * np.maximum(h - v, 0.0)[:, None]
        + c * np.maximum(v - h, 0.0)[:, None]
        + d * np.minimum(v, h)[:, None]
    )
    normal = np.where((h >= v)[:, None], np.cross(b, d), np.cross(d, c))
    mag = np.linalg.norm(normal, axis=1, keepdims=True)
    if (mag <= 1.0e-9).any():
        raise ValueError("A triangle cannot support a CT normal")
    return p, normal / mag


def sample(stats, surfaces, scan, cache, fetch):
    point = np.asarray(stats["point"], float)
    low = np.clip(point[:2] - (SIZE - 1) * 0.5, 0, np.array(scan.shape[:0:-1]) - SIZE - 1)
    xy = np.indices((SIZE, SIZE))[::-1].reshape(2, -1).T + low
    center = int(round(point[2]))
    z = [
        center + t
        for t in (-48, -16, -8, -2, 0, 2, 8, 16, 48)
        if 0 <= center + t < scan.shape[0] - 1
    ]
    if center not in z:
        raise ValueError("The patch is outside this CT volume")

    def plane(h):
        return np.column_stack([xy, np.full(len(xy), h)])

    t = Native(cache, fetch) if scan == SCAN else Tiles(scan, cache, fetch)
    t.preload((plane(h) for h in z), cap=100)
    left, right = np.nanpercentile(t.sample(plane(center)), [0.3, 99.7])
    if not np.isfinite([left, right]).all() or right <= left:
        raise ValueError("No usable CT contrast")

    def scale(x):
        return np.clip((np.nan_to_num(x, nan=left) - left) * 255.0 / (right - left), 0, 255).astype(
            np.uint8
        )

    sections = [
        dict(z=h, view=png(scale(t.sample(plane(h))).reshape(SIZE, SIZE)), lines=[]) for h in z
    ]
    layers = []
    for m in surfaces:
        xyz, normal = evaluate_points(m)
        views = []
        t.preload((xyz + normal * j for j in DEPTH), cap=250)
        for offset in DEPTH:
            pix = t.sample(xyz + normal * offset)
            shape = (stats["extent"], stats["extent"])
            img = np.stack((scale(pix), np.isfinite(pix).astype(np.uint8) * 255), axis=1).reshape(
                *shape, 2
            )
            views.append(png(img))
        layers.append(views)
        for item in sections:
            labels = np.ones((len(m) - 1, len(m) - 1), np.uint8)
            lines = section_lines(m, labels, item["z"], low)
            for line in lines:
                for j in range(5, 9):
                    line[j] *= stats["extent"] / ((len(m) - 1) * PPQ)
            item["lines"].append(lines)
        del xyz, normal
    return dict(
        stats,
        depth=DEPTH,
        center=center,
        origin=low.tolist(),
        layers=layers,
        sections=sections,
        chunks=len(t.digests),
    ), t.digests


def deliver(dest, report, hashes):
    template = Path(__file__).with_name("patch_view.html").read_text("utf8")
    body = json.dumps(report, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    if template.count("__DATA__") != 1:
        raise ValueError("Template mismatch")
    dest.mkdir(parents=True)
    with (dest / "review.html").open("x", encoding="utf8") as f:
        f.write(template.replace("__DATA__", body))
    with (dest / "sources.json").open("x", encoding="utf8") as f:
        json.dump(
            dict(
                tile_sha256=hashes,
                report={k: v for k, v in report.items() if k not in ("layers", "sections")},
            ),
            f,
            indent=2,
            allow_nan=False,
        )


def run(fine, patch, dest, kernel, workers, case, cache, fetch, transform, labels):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    paths = [fine, patch, transform, labels]
    if (
        any(d.resolve().is_relative_to(p.resolve()) for d in (dest, cache) for p in paths if p)
        or dest.resolve().is_relative_to(cache.resolve())
        or cache.resolve().is_relative_to(dest.resolve())
    ):
        raise ValueError("Use separate input, output and cache paths")
    stats, surfaces, scan = inspect(fine, patch, kernel, workers, case, transform, labels)
    report, hashes = sample(stats, surfaces, scan, cache, fetch)
    deliver(dest, report, hashes)
    print("Keep the generated page local", dest / "review.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fine", "patch", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--case", choices=sorted(SCANS), required=True)
    p.add_argument("--kernel", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--transform", type=Path, help="Use the high-resolution PHerc1667 registration")
    p.add_argument("--labels", type=Path, help="Optional local STOS seed directory for PHerc1667")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch the public CT tiles for this case when authorized",
    )
    run(**vars(p.parse_args()))
