"""Inspect the original crossing sites that survive the quarter-voxel experiment."""

from pathlib import Path
import argparse
import json
import numpy as np
from scipy.ndimage import label
from acquire import get_case
from ct_examples import png
from grid import read, conflicts, retained
from scan_tiles import PAPYRUS, Tiles
from motion_guard import TRIANGLES, indices
from motion_bound import best_pairs

N = 224
CORNERS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])


def midpoint(a, b):
    """Common strict interior point of transverse triangles in barycentric form."""
    matrix = np.zeros((5, 6))
    origin = a[0]
    matrix[:3, :3] = (a - origin).T
    matrix[:3, 3:] = -(b - origin).T
    matrix[3, :3] = 1.0
    matrix[4, 3:] = 1.0
    rhs = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    ends = []
    for i in range(6):
        keep = np.arange(6) != i
        try:
            u = np.zeros(6)
            u[keep] = np.linalg.solve(matrix[:, keep], rhs)
        except np.linalg.LinAlgError:
            continue
        if (u >= -1.0e-9).all() and np.max(np.abs(matrix @ u - rhs)) < 1.0e-9:
            ends.append(u)
    if len(ends) < 2:
        raise ValueError("Cannot recover original intersection segment")
    point = np.mean(ends, axis=0).reshape(2, 3)
    if point.min() <= 0.0 or np.max(abs(point[0] @ a - point[1] @ b)) > 1.0e-6:
        raise ValueError("Not a strict interior crossing")
    return point


def components(g, mask):
    index, n = label(mask, np.ones((3, 3)))
    primary = np.zeros_like(mask)
    worst = 1.0
    focus = 0.0
    for k in g.core:
        cells = (g.labels == k) & mask
        mass = np.bincount(index[cells], weights=g.area[cells], minlength=n + 1)
        ratio = float(mass.max() / g.total[k])
        worst = min(worst, ratio)
        if int(k) == 2:
            focus = ratio
            primary = (index == np.argmax(mass)) & cells
    return dict(minimum=worst, focus=focus, quads=int((mask & (g.labels == 2)).sum())), primary


def chart(g, mask, box):
    row, leader = components(g, mask)
    use = g.labels == 2
    painted = np.zeros((*g.ok.shape, 3), np.uint8)
    painted[:] = [10, 31, 36]
    painted[use] = [191, 109, 72]
    painted[use & mask] = [155, 170, 157]
    painted[leader] = [74, 217, 186]
    return dict(**row, image=png(painted[box]))


def section(x, z):
    parts = []
    for tri in x:
        pts = []
        for p, q in zip(tri, np.roll(tri, -1, axis=0)):
            if (p[2] <= z) != (q[2] <= z):
                pts.append(p[:2] + (q[:2] - p[:2]) * ((z - p[2]) / (q[2] - p[2])))
        if len(pts) == 2:
            parts.append(np.round(pts, 6).tolist())
    return parts


def locations(g, after, q, offset):
    y0, x0 = offset
    links = []
    size = g.ok.shape[1]
    for group, depths, signatures in best_pairs(g, q):
        for pair, gap, key in zip(group, depths, signatures):
            corners = indices(g.xyz.shape, pair)
            face = TRIANGLES[[key // 2, 2 * (key // 4) + key % 2]]
            triangle = np.take_along_axis(corners, face, axis=1)
            original = g.xyz.reshape(-1, 3)[triangle].astype(float)
            final = after.xyz.reshape(-1, 3)[triangle].astype(float)
            weights = midpoint(*original)
            center = weights[0] @ original[0]
            end = np.einsum("ij,ijk->ik", weights, final)
            separation = float(np.linalg.norm(end[0] - end[1]))
            rr, cc = np.divmod(pair, size)
            uv = np.stack([cc - x0, rr - y0], axis=1).astype(float) + np.einsum(
                "ij,ijk->ik", weights, CORNERS[face]
            )
            rank = np.argsort(cc)
            links.append(
                dict(
                    pair=pair[rank].tolist(),
                    uv=uv[rank].tolist(),
                    depth=float(gap),
                    center=center.tolist(),
                    height=float(center[2]),
                    diag=int(key // 4),
                    offset=end[rank].tolist(),
                    distance=separation,
                )
            )
    links.sort(key=lambda v: (v["depth"], v["pair"]))
    return links


def view(g, after, record, tiles):
    center = np.asarray(record["center"])
    r, c = np.indices((N, N))
    xx = np.stack([c.ravel(), r.ravel(), np.zeros(N * N)], axis=1).astype(float)
    xx += center - [N / 2 - 0.5, N / 2 - 0.5, 0.0]
    tiles.preload([xx])
    image = tiles.sample(xx).reshape(N, N)
    if not np.isfinite(image).all():
        raise ValueError("Review site outside scan")
    lo, hi = np.percentile(image, [0.5, 99.5])
    if hi <= lo:
        raise ValueError("Empty CT range")
    intensity = png(np.clip(255.0 * (image - lo) / (hi - lo), 0.0, 255.0).astype(np.uint8))
    pair = np.array(record["pair"])
    rows, cols = np.divmod(pair, g.ok.shape[1])
    outlines = []
    for mesh in [g, after]:
        paths = []
        for i, j in zip(rows, cols):
            sel = np.zeros_like(mesh.ok)
            sel[max(i - 3, 0) : i + 4, max(j - 3, 0) : j + 4] = True
            q = np.flatnonzero(sel & mesh.ok)
            ids = indices(mesh.xyz.shape, q)
            split = TRIANGLES[2 * record["diag"] : 2 * record["diag"] + 2]
            tri = mesh.xyz.reshape(-1, 3)[ids[:, split]].reshape(-1, 3, 3).astype(float)
            paths.append(section(tri - center, 0.0))
        outlines.append(paths)
    return dict(**record, ct=intensity, curves=outlines, window=[float(lo), float(hi)])


def build(cache, original_cut, adjustment, fetch):
    source, trace = get_case(cache, "limit", fetch)
    x = read(source, trace)
    with np.load(trace / "masks.npz", allow_pickle=False) as z:
        ref = retained(x, z["removed"].astype(bool))
    fixed = read(original_cut / "review-cut.tifxyz")
    if not np.array_equal(fixed.xyz[fixed.valid], x.xyz[fixed.valid]):
        raise ValueError("Pass the fixed limit case as the first comparison")
    y = read(adjustment / "after-offset" / "review-cut.tifxyz")
    if np.any(y.valid & ~x.valid) or np.any(fixed.valid & ~x.valid):
        raise ValueError("Unexpected new sites")
    if not np.array_equal(y.ok, retained(x, x.valid & ~y.valid)):
        raise ValueError("Changed quad support")
    delta = np.linalg.norm(y.xyz[y.valid].astype(float) - x.xyz[y.valid].astype(float), axis=1)
    if np.max(delta) > 0.25:
        raise ValueError("Use the default quarter-voxel example")
    original = conflicts(trace, x)
    pairs = original[(x.labels.ravel()[original] == 2).all(1)]
    preserved = pairs[y.ok.ravel()[pairs].all(1)]
    rows, cols = np.nonzero(x.labels == 2)
    i, j = int(rows.min()), int(cols.min())
    box = np.s_[i : rows.max() + 1, j : cols.max() + 1]
    panels = [chart(x, m, box) for m in (ref, fixed.ok, y.ok)]
    links = locations(x, y, preserved, (i, j))
    if not links:
        raise ValueError("No surviving pairs")
    ids = sorted(set([0, len(links) // 2, len(links) - 1]))
    tiles = Tiles(PAPYRUS, cache / "ct", fetch)
    sites = [view(x, y, links[k], tiles) for k in ids]
    sizes = np.array([h["distance"] for h in links])
    if sizes.max() > 2 * delta.max() + 1.0e-6:
        raise ArithmeticError("Invalid distance witness")
    data = dict(
        scan=PAPYRUS.alias,
        volume=PAPYRUS.stamp,
        pitch=PAPYRUS.pitch,
        id=source.name,
        size=N,
        span=[int(cols.max() - j + 1), int(rows.max() - i + 1)],
        panels=panels,
        sites=sites,
        mean_distance=float(sizes.mean()),
        maximum_bound=float(sizes.max()),
        median_distance=float(np.median(sizes)),
        input_pairs=len(pairs),
        both_kept=len(preserved),
        maximum_move=float(delta.max()),
        moved=int((delta > 0).sum()),
        ranks=[k + 1 for k in ids],
    )
    return data, tiles.digests


def deliver(data, checks, out):
    code = Path(__file__).with_name("return_view.html").read_text("utf8")
    text = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    if code.count("__REVIEW__") != 1:
        raise ValueError("Missing template")
    out.mkdir(exist_ok=False, parents=True)
    with (out / "review.html").open("x", encoding="utf8") as f:
        f.write(code.replace("__REVIEW__", text))
    record = {k: v for k, v in data.items() if k not in ("sites", "panels")}
    record["sha256"] = checks
    with (out / "source.json").open("x") as f:
        json.dump(record, f, allow_nan=False, indent=2)
    print(out / "review.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["cache", "original_cut", "adjustment", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--fetch", action="store_true", help="Use only when authorized")
    args = p.parse_args()
    if args.out.exists() or any(
        args.out.resolve().is_relative_to(d.resolve())
        for d in (args.cache, args.original_cut, args.adjustment)
    ):
        raise ValueError("Use a fresh output outside the inputs")
    data, checks = build(args.cache, args.original_cut, args.adjustment, args.fetch)
    deliver(data, checks, args.out)
