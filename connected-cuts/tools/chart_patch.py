"""Refine a local raster window on the input surface, preserving coarse landmarks.

A standalone patch has a new scale. It does not replace a whole chart. Any
other charts and any assembly still need a separate intersection check.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from chart_certificate import (
    UNIT,
    XYZ,
    MICRO,
    check_cells,
    oriented,
    integer_xyz,
    source_at,
    distance_squared,
    ceiling,
    edge_error,
    interior_error,
    bounds,
    EDGES,
)
from chart_lift import domain, witness
from depth_cut import census
from fine_guard import bad_bends, close_sites
from fine_strip import scale, write_surface
from grid import from_arrays, read
from late_cut import check_parent
from run_cut import dump
from scale_check import _metrics

FACTORS = (1, 2, 4)


def interpolate(uv, factor):
    """Sample the shared bilinear address map with half-up fixed-point rounding."""
    if (
        factor not in FACTORS
        or uv.dtype != np.int64
        or uv.ndim != 3
        or uv.shape[-1] != 2
        or (uv < 0).any()
        or (uv > 2**48).any()
    ):
        raise ValueError("Expected finite source addresses")
    h, w = uv.shape[0] - 1, uv.shape[1] - 1
    i, j = np.indices((h * factor + 1, w * factor + 1), np.int64)
    y = np.minimum(i // factor, h - 1)
    x = np.minimum(j // factor, w - 1)
    u = (j - factor * x)[..., None]
    v = (i - factor * y)[..., None]
    z = (uv[y, x] * (factor - u) + uv[y, x + 1] * u) * (factor - v)
    z += (uv[y + 1, x] * (factor - u) + uv[y + 1, x + 1] * u) * v
    return (z + (factor * factor) // 2) // (factor * factor)


def hits(a, b, c, d):
    for i in (0, 1):
        if max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i]):
            return False
    return oriented(a, b, c) * oriented(a, b, d) <= 0 and oriented(c, d, a) * oriented(c, d, b) <= 0


def boundary_is_simple(uv):
    path = np.concatenate([uv[0, :-1], uv[:-1, -1], uv[-1, :0:-1], uv[:0:-1, 0]])
    p = list(map(tuple, path.tolist()))
    n = len(p)
    if len(set(p)) != n:
        return False
    for i, a in enumerate(p):
        b = p[(i + 1) % n]
        c = p[(i + 2) % n]
        if oriented(a, b, c) == 0 and sum((a[h] - b[h]) * (c[h] - b[h]) for h in [0, 1]) >= 0:
            return False
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if hits(a, b, p[j], p[(j + 1) % n]):
                return False
    return True


def pull(source, uv, coarse, factor):
    """Sample the actual source triangles. Keep the old raster at all old nodes."""
    node = integer_xyz(source)
    values = [source_at(node, u, v, 1) for u, v in uv.reshape(-1, 2).tolist()]
    out = np.asarray([[x / (XYZ * UNIT) for x in a] for a in values], np.float32).reshape(
        uv.shape[:2] + (3,)
    )
    out[::factor, ::factor] = coarse
    return out


def planar(coarse, factor):
    """Resample the existing NE-SW triangulation at the same pitch."""
    h, w = coarse.shape[0] - 1, coarse.shape[1] - 1
    i, j = np.indices((factor * h + 1, factor * w + 1))
    y = np.minimum(h - 1, i // factor)
    x = np.minimum(w - 1, j // factor)
    a, b, c, d = (
        coarse[y + dy, x + dx].astype(float) for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    u = (j / factor - x)[..., None]
    v = (i / factor - y)[..., None]
    t = np.maximum(0.0, u + v - 1.0)
    out = a * (1.0 - u - v + t) + b * (u - t) + c * (v - t) + d * t
    return out.astype(np.float32)


def comparison_bound(source, coords, raster):
    """Error on the same domain without applying the endpoint refusal.

    Only for comparison on an address map already accepted for all cells.
    """
    node = integer_xyz(source)
    vertex = integer_xyz(raster)
    q = coords.tolist()
    worst = 0
    point = 0
    for y, x in np.ndindex(raster.shape[:2]):
        cost = distance_squared(source_at(node, *q[y][x], 1), vertex(x, y), UNIT)
        point = max(point, ceiling(cost, UNIT))
    for i, j in np.ndindex((len(q) - 1, len(q[0]) - 1)):
        cells = [q[i][j], q[i][j + 1], q[i + 1][j], q[i + 1][j + 1]]
        p = [vertex(j, i), vertex(j + 1, i), vertex(j, i + 1), vertex(j + 1, i + 1)]
        worst = max(worst, interior_error(node, cells, p, bounds(cells)))
        for a, b in EDGES:
            worst = max(worst, edge_error(node, cells[a], cells[b], p[a], p[b]))
    return dict(vertex_millionths=point, worst_millionths=max(worst, point))


def verify_geometry(points, pitch, kernel, workers):
    if (
        not np.isfinite(points).all()
        or (points[:, :, :2] < 0.0).any()
        or (points[:, :, 2] <= 0.0).any()
    ):
        return dict(ok=False, reason="invalid positions")
    g = from_arrays(points, np.ones(points.shape[:2], bool))
    if not g.ok.all():
        return dict(ok=False, reason="overlong edge")
    local, norm = _metrics(points, g.ok, pitch, pitch)
    bend = bad_bends(points, g.ok, g.ok)
    close = close_sites(points, g.valid, g.valid, pitch)
    union, _, _, log = census(g, kernel, workers)
    good = bool(
        log["positive"] and not len(union) and not bend.any() and not close.any() and norm.all()
    )
    scale = float(local.max())
    return dict(
        ok=good and scale <= 1.25,
        at_150=good and scale <= 1.5,
        worst_scale=scale if np.isfinite(scale) else None,
        crossings=len(union),
        over_60=int(bend.sum()),
        nonlocal_close=int(close.sum()),
        disagrees=int((~norm).sum()),
        eligible=int(g.ok.sum()),
        scale_125=int(((local <= 1.25) & norm).sum()),
        area=float(g.area.sum()),
    )


def certify(source, old, new, existing, points, uv, factor, kernel, pitch, workers):
    if not boundary_is_simple(uv):
        return dict(ok=False, reason="non-simple boundary")
    full = np.ones((len(points) - 1, points.shape[1] - 1), bool)
    ids = np.arange(points.shape[0] * points.shape[1], dtype=np.int64)
    original = np.zeros(points.shape[:2], bool)
    original[::factor, ::factor] = existing
    error, ep = check_cells(source, old, new, points, original, ids, uv.reshape(-1, 2), full)
    if (error < 0).any():
        return dict(ok=False, reason="no continuous map", unresolved=int((error < 0).sum()))
    result = verify_geometry(points, pitch, kernel, workers)
    bound = int(error.max())
    good = bound <= MICRO
    result.update(
        simple_boundary=True,
        max_millionths=bound,
        vertex_millionths=int(ep.max()),
        within_one=good,
        ok=good and result["ok"],
        at_150=good and result.get("at_150", False),
    )
    return result


def region(shape, row, col, radius):
    if (
        not 1 <= radius <= 16
        or row - radius < 0
        or col - radius < 0
        or row + radius >= shape[0]
        or col + radius >= shape[1]
    ):
        raise ValueError("Request an interior cell with radius 1 to 16")
    return np.s_[row - radius : row + radius + 1, col - radius : col + radius + 1]


def rectangular(region):
    return tuple(slice(v.start, v.stop + 1) for v in region)


def patch(
    source,
    old,
    new,
    base,
    full,
    area,
    pitch,
    kernel,
    workers,
    proposal=None,
    all_scales=False,
    adjust=False,
):
    site = rectangular(area)
    candidate = full.ok[area]
    report = dict(
        cells=int(candidate.size),
        original=int(base.ok[area].sum()),
        supplied=int(candidate.sum()),
        results={},
    )
    if not candidate.all():
        return dict(report, reason="incomplete candidate"), None
    if proposal is None:
        target = np.zeros_like(full.ok)
        target[area] = True
        ids, positions = witness(source, old, new, full.xyz, base.valid, target)
    else:
        y, x = np.mgrid[site]
        ids = (y * full.valid.shape[1] + x).ravel()
        i = np.searchsorted(proposal[0], ids)
        if (i >= len(proposal[0])).any() or not np.array_equal(proposal[0][i], ids):
            raise ValueError("Incomplete address batch")
        positions = proposal[1][i]
    if (positions < 0).any():
        return dict(report, reason="missing source endpoint"), None
    coarse = full.xyz[site].copy()
    existing = base.valid[site].copy()
    grid = positions.reshape(coarse.shape[:2] + (2,))
    chosen = None
    for k in FACTORS:
        uv = interpolate(grid, k)
        points = coarse if k == 1 else pull(source, uv, coarse, k)
        z = certify(source, old, new, existing, points, uv, k, kernel, pitch * k, workers)
        report["results"][str(k)] = z
        if k == 1 and "max_millionths" not in z:
            return dict(report, reason=z["reason"]), None
        if "max_millionths" in z:
            alt = planar(coarse, k)
            z["planar"] = comparison_bound(source, uv, alt)
        if z["ok"] and chosen is None:
            chosen = (points, uv, k)
            report["chosen"] = k
            if not all_scales:
                break
    if chosen is None and adjust:
        from patch_relax import refine, adjustment_ok

        record = report["retry"] = {}
        for k in FACTORS[1:]:
            seed = interpolate(grid, k)
            prior = pull(source, seed, coarse, k)
            try:
                uv, history = refine(source, new, prior, seed, k, pitch)
                points = pull(source, uv, coarse, k)
                movement = adjustment_ok(new, uv, seed, points, prior, k, pitch)
            except ValueError as e:
                record[str(k)] = dict(ok=False, reason=str(e))
                continue
            z = certify(source, old, new, existing, points, uv, k, kernel, pitch * k, workers)
            record[str(k)] = dict(z, optimizer=history, max_motion=movement)
            if z["ok"]:
                chosen = points, uv, k
                report.update(chosen=k, adjusted=True)
                break
    return dict(report, reason="accepted" if chosen else "no admissible scale"), chosen


def read_inputs(fine):
    p = fine / "original/input.tifxyz"
    q = fine / "variant/input.tifxyz"
    a = fine / "strict/review-cut.tifxyz"
    b = fine / "delivery/margin.tifxyz"
    if not np.array_equal(scale(p), scale(q)) or not np.array_equal(scale(a), scale(b)):
        raise ValueError("Scale changed")
    src = read(q)
    before = read(p)
    check_parent(src, before)
    old = domain(src, before.valid)
    new = domain(src, src.valid)
    base = read(a)
    full = read(b)
    check_parent(full, base)
    return src.xyz, old, new, base, full, float(scale(b)[0])


def verify_saved(dest, source, old, new, base, full, area, pitch, kernel, workers, adjust=False):
    info = json.loads((dest / "report.json").read_bytes())
    k = info["chosen"]
    if type(k) is not int or k not in FACTORS:
        raise ValueError("Unsupported mesh density")
    grid = read(dest / "patch.tifxyz")
    r = rectangular(area)
    h, w = full.ok[area].shape
    if grid.valid.shape != (k * h + 1, k * w + 1) or not grid.ok.all() or not full.ok[area].all():
        raise ValueError("Invalid patch support")
    if not np.array_equal(scale(dest / "patch.tifxyz"), [pitch * k, pitch * k]):
        raise ValueError("Expected refined scale")
    if not np.array_equal(grid.xyz[::k, ::k], full.xyz[r]):
        raise ValueError("Original sample changed")
    uv = np.load(dest / "addresses.npy", allow_pickle=False)
    if uv.shape != grid.valid.shape + (2,) or uv.dtype != np.int64:
        raise ValueError("Invalid addresses")
    seed = interpolate(uv[::k, ::k], k)
    if info.get("adjusted"):
        if not adjust or k not in (2, 4):
            raise ValueError("This patch needs explicit permission for interior adjustment")
        from patch_relax import adjustment_ok

        initial = pull(source, seed, full.xyz[r], k)
        adjustment_ok(new, uv, seed, grid.xyz, initial, k, pitch)
    elif not np.array_equal(seed, uv):
        raise ValueError("Inconsistent intermediate addresses")
    if k > 1 and not np.array_equal(pull(source, uv, full.xyz[r], k), grid.xyz):
        raise ValueError("Wrong interpolated sample")
    conf = certify(source, old, new, base.valid[r], grid.xyz, uv, k, kernel, pitch * k, workers)
    if not conf["ok"]:
        raise ValueError("Patch failed the new check")
    expected = info["retry" if info.get("adjusted") else "results"][str(k)]
    for key, v in conf.items():
        if key != "area" and v != expected[key]:
            raise ValueError("Mismatched proof summary")
    return conf


def run(mode, fine, dest, row, col, kernel, radius=4, workers=2, adjust=False):
    if mode not in ("make", "check") or not 1 <= workers <= 16:
        raise ValueError("Unsupported mode or thread count")
    if mode == "make" and (
        dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(fine.resolve())
    ):
        raise FileExistsError("Use a fresh, separate directory")
    src, a, b, before, after, pitch = read_inputs(fine)
    area = region(after.ok.shape, row, col, radius)
    args = src, a, b, before, after, area, pitch, kernel, workers
    if mode == "make":
        report, output = patch(*args, adjust=adjust)
        report.update(row=row, col=col, radius=radius, scale=pitch)
        dest.mkdir(parents=True)
        dump(dest / "report.json", report)
        if output is None:
            print("Declined", report["reason"])
            return
        points, uv, factor = output
        with (dest / "addresses.npy").open("xb") as f:
            np.save(f, uv, allow_pickle=False)
        write_surface(
            dest / "patch.tifxyz", points, np.ones(points.shape[:2], bool), [factor * pitch] * 2
        )
    result = verify_saved(dest, *args, adjust=adjust)
    print(
        "Verified",
        result["eligible"],
        "local quads. Source error at most",
        result["max_millionths"] / MICRO,
        "native voxels",
    )
    print("Review locally. This patch has no check against other charts.")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("make", "check"))
    for k in ("fine", "dest"):
        p.add_argument(k, type=Path)
    for k in ("row", "col"):
        p.add_argument(k, type=int)
    p.add_argument("--radius", type=int, default=4)
    p.add_argument("--kernel", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--adjust",
        action="store_true",
        help="On a decline, allow bounded changes to new interior addresses only",
    )
    run(**vars(p.parse_args()))
