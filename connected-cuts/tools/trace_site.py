"""Inspect one added or lost fiber run at actual CT locations on PHercParis4."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

import fiber_io
from fiber_paths import links, TraceIndex, to_high, trace_steps, PITCH
from grid import read
from late_cut import check_parent
from scan_tiles import S3, SCANS, Scan, Tiles
from strip_cost import cells
from trace_locks import base_support, supported
from ct_examples import png

# This loader has exactly one additional registered high-resolution source.
VOLUME = Scan(
    "PHercParis4",
    "20260411134726",
    2.4,
    (75784, 32693, 32693),
    S3 + "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0/",
)
OFF = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
SPLIT = (((0, 1, 3), (0, 3, 2)), ((0, 1, 2), (1, 3, 2)))
SIZE = 352
PPQ = 42


def closest(p, tri):
    """Nearest point of a triangle as three nonnegative weights."""
    candidates = []
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        d = tri[j] - tri[i]
        t = float(np.clip((p - tri[i]) @ d / max(1.0e-20, d @ d), 0.0, 1.0))
        v = np.zeros(3)
        v[i], v[j] = 1.0 - t, t
        candidates.append(v)
    m = (tri[1:] - tri[0]).T
    w, _, rank, _ = np.linalg.lstsq(m, p - tri[0], rcond=None)
    if rank == 2 and np.min(w) >= 0.0 and w.sum() <= 1.0:
        candidates.append(np.r_[1.0 - w.sum(), w])
    return min(candidates, key=lambda x: np.linalg.norm(x @ tri - p))


def sample_uv(p, q, diag, high):
    v, u = divmod(int(q), high.shape[1] - 1)
    pix = OFF + [u, v]
    quad = high[pix[:, 1], pix[:, 0]]
    choices = []
    for t in SPLIT[diag]:
        tri = quad[list(t)]
        weights = closest(p, tri)
        site = weights @ tri
        uv = weights @ pix[list(t)]
        choices.append((np.linalg.norm(p - site) * PITCH, uv, site))
    return min(choices, key=lambda x: x[0])


def masked_run(ends, step):
    if not len(ends):
        raise ValueError("No changed step meets the stated criteria")
    first = np.r_[0, np.flatnonzero(np.diff(ends) > 1) + 1]
    weights = np.add.reduceat(step[ends], first)
    best = int(np.argmax(weights))
    selected = ends[first[best] : first[best + 1] if best + 1 < len(first) else len(ends)]
    return int(selected[0]) - 1, int(selected[-1])


def pick(grid, first, second, step, assignment, phase, kind, limit):
    base = base_support(grid)
    one = supported(grid, base, first, phase)
    two = supported(grid, base, second, phase)
    ends, q, d = trace_steps(*assignment, step, grid.ok.shape)
    candidate = (d <= limit) & cells(base).ravel()[q].all(1)
    a = one.ravel()[q].all(1)
    b = two.ravel()[q].all(1)
    plus = ends[candidate & b & ~a]
    minus = ends[candidate & a & ~b]
    begin, stop = masked_run(plus if kind == "added" else minus, step)
    values = dict(
        start=begin,
        stop=stop,
        length=float(step[begin + 1 : stop + 1].sum()),
        added=float(step[plus].sum()),
        lost=float(step[minus].sum()),
        phase=phase,
        kind=kind,
        request_radius=float(limit),
        positions=stop - begin + 1,
        prior_count=int((candidate & a).sum()),
        total_count=int(candidate.sum()),
        after_count=int((candidate & b).sum()),
    )
    return values, one, two


def geometry(high, ok, uv):
    cols, rows = 20, 12
    h, w = ok.shape
    if w < cols or h < rows:
        raise ValueError("Chart is too small for this view")
    i = int(min(max(0, np.floor(uv[:, 1].mean()) - rows // 2), h - rows))
    j = int(min(max(0, np.floor(uv[:, 0].mean()) - cols // 2), w - cols))
    if (
        np.min(uv[:, 0]) < j
        or np.max(uv[:, 0]) > j + cols
        or np.min(uv[:, 1]) < i
        or np.max(uv[:, 1]) > i + rows
    ):
        raise ValueError("The run extends beyond this fixed window")
    rect = np.s_[i : i + rows, j : j + cols]
    y, x = np.indices((rows * PPQ, cols * PPQ))
    use = ok[rect][y // PPQ, x // PPQ]
    y, x = y[use], x[use]
    v, u = i + y // PPQ, j + x // PPQ
    a, b = (y % PPQ + 0.5) / PPQ, (x % PPQ + 0.5) / PPQ
    p = high[v, u]
    e, h, d = high[v, u + 1] - p, high[v + 1, u] - p, high[v + 1, u + 1] - p
    centers = (
        p
        + e * np.maximum(b - a, 0.0)[:, None]
        + h * np.maximum(a - b, 0.0)[:, None]
        + d * np.minimum(a, b)[:, None]
    )
    norm = np.where((b >= a)[:, None], np.cross(e, d), np.cross(d, h))
    norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1.0e-12)
    values = dict(
        origin=[j, i], size=[cols, rows], ppq=PPQ, chart=(PPQ * (uv - [j, i])).round(4).tolist()
    )
    return values, rect, use, centers, norm


def intersections(points, flags, z, origin):
    r, c = np.nonzero(flags)
    tx, ty = c[:, None] + OFF[:, 0], r[:, None] + OFF[:, 1]
    q = points[ty, tx]
    lines = []
    for face in SPLIT[0]:
        tri = q[:, list(face)]
        side = tri[:, :, 2] <= z
        use = side.any(1) & ~side.all(1)
        e = side[use] != np.roll(side[use], -1, axis=1)
        a = tri[use][e]
        b = np.roll(tri[use], -1, axis=1)[e]
        ratio = ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
        u = (a + ratio * (b - a))[:, :2] - origin + 0.5
        v = u.reshape(-1, 2, 2)
        shown = (v.max(1) >= 0).all(1) & (v.min(1) <= SIZE).all(1)
        for flag, line in zip(flags[r[use], c[use]][shown], v[shown]):
            lines.append([int(flag), *line.ravel().round(3).tolist()])
    return lines


def make(
    g,
    prior,
    after,
    bundle,
    cache,
    fetch=False,
    phase="early",
    kind="added",
    radius=40.0,
    assignment=None,
):
    x, index, tags, reg = bundle
    if not 0 < radius <= 80 or kind not in ("added", "lost"):
        raise ValueError("Unknown distance or change direction")
    step = links(x, index)
    mapped = to_high(g.xyz, reg)
    if assignment is None:
        assignment = TraceIndex(x).assign(mapped, g.ok)
    data, a, b = pick(g, prior, after, step, assignment, phase, kind, radius)
    begin, stop = data["start"], data["stop"]
    curve = int(np.searchsorted(index, begin, side="right") - 1)
    if stop >= index[curve + 1]:
        raise ArithmeticError("Invalid segment crossing a line boundary")
    key, faces, distances = assignment
    selected = np.arange(begin, stop + 1)
    line = x[selected]
    ids = np.searchsorted(key, selected)
    if not np.array_equal(key[ids], selected):
        raise ArithmeticError("Missing point support")
    draws = []
    for p, row in zip(line, ids):
        rec = [sample_uv(p, faces[row, j], j, mapped) for j in range(2)]
        if not np.allclose([z[0] for z in rec], distances[row], rtol=1.0e-8, atol=1.0e-6):
            raise ArithmeticError("Independent projection disagrees with the assignments")
        draws.append(rec)
    uv = np.stack([u[0][1] for u in draws])
    info, rect, use, centers, norm = geometry(mapped, g.ok, uv)
    flags = g.ok[rect].astype("u1") | (a[rect].astype("u1") << 1) | (b[rect].astype("u1") << 2)
    j, i = info["origin"]
    cols, rows = info["size"]
    patch = mapped[i : i + rows + 1, j : j + cols + 1]
    # Register just this fixed high-resolution open source for this command.
    SCANS["paris4-high"] = VOLUME
    tiles = Tiles(VOLUME, cache, fetch)
    candidates = np.unique(np.round(np.linspace(0, len(line) - 1, min(7, len(line)))).astype(int))
    sites = line[candidates]
    xy = np.indices((SIZE, SIZE))[::-1].reshape(2, -1).T

    def window(p):
        return np.column_stack((xy, np.zeros(len(xy)))) + p - [(SIZE - 1) / 2, (SIZE - 1) / 2, 0.0]

    tiles.preload([window(p) for p in sites], cap=150)
    tiles.preload((centers + depth * norm for depth in (-5, 0, 5)), cap=330)
    sig = [tiles.sample(window(p)) for p in sites]
    if not np.isfinite(sig).all():
        raise ValueError("The example extends outside this frame")
    low, high = np.percentile(np.concatenate(sig), [0.3, 99.7])
    if high <= low:
        raise ValueError("No contrast in cross sections")

    def pixels(x):
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite CT samples")
        return np.clip((x - low) * 255.0 / (high - low), 0.0, 255.0).astype("u1")

    slices = []
    for k, p, v in zip(candidates, sites, sig):
        origin = p[:2] - (SIZE - 1) / 2
        offset = draws[k][0][2] - p
        slices.append(
            dict(
                k=int(k),
                ct=png(pixels(v.reshape(SIZE, SIZE))),
                lines=intersections(patch, flags, p[2], origin),
                offset=offset.round(4).tolist(),
                z=float(p[2]),
            )
        )
    layers = []
    for depth in (-5, 0, 5):
        color = np.zeros_like(use, np.uint8)
        color[use] = pixels(tiles.sample(centers + depth * norm))
        layers.append(dict(depth=depth, ct=png(color)))
    tag = int(tags[curve])
    records = {
        **data,
        **info,
        "stamp": VOLUME.stamp,
        "trace_id": curve,
        "source_tag": tag,
        "linear": [float(low), float(high)],
        "tiles": len(tiles.pages),
        "maximum_distance": float(distances[ids].max()),
        "mean_distance": float(distances[ids].mean()),
    }
    records.update(
        pitch=PITCH,
        xy_size=SIZE,
        uv_support=flags.tolist(),
        slices=slices,
        levels=layers,
        distances=distances[ids].round(6).tolist(),
        lengths=np.cumsum(np.r_[0.0, step[begin + 1 : stop + 1]]).round(6).tolist(),
    )
    return records, tiles.digests


def deliver(data, sums, output):
    template = Path(__file__).with_name("trace_site.html").read_text("utf8")
    text = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    if template.count("__TRACE__") != 1:
        raise ValueError("Wrong viewer template")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "review.html").open("x", encoding="utf8") as w:
        w.write(template.replace("__TRACE__", text))
    details = {
        k: v
        for k, v in data.items()
        if k not in ("slices", "levels", "uv_support", "distances", "chart", "lengths")
    }
    details["source_hashes"] = sums
    with (output / "source.json").open("x", encoding="utf8") as w:
        json.dump(details, w, allow_nan=False, indent=2)
    print(output / "review.html")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "prior", "candidate", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--paris4", type=Path, required=True)
    p.add_argument("--phase", choices=("early", "late"), default="early")
    p.add_argument("--kind", choices=("added", "lost"), default="added")
    p.add_argument("--radius", type=float, default=40.0)
    p.add_argument("--fetch", action="store_true", help="Fetch CT data only when permitted")
    a = p.parse_args()
    inputs = (a.original, a.prior, a.candidate)
    if a.dest.exists() or any(
        a.dest.resolve().is_relative_to(x.resolve()) for x in inputs + (a.cache,)
    ):
        raise ValueError("Use a fresh output folder outside all inputs")
    if a.fetch and any(a.cache.resolve().is_relative_to(x.resolve()) for x in inputs + (a.dest,)):
        raise ValueError("Use a cache outside all surfaces and outputs")
    g = read(a.original)
    old, new = [check_parent(g, read(f)) for f in (a.prior, a.candidate)]
    result, log = make(
        g, old, new, fiber_io.load(a.paris4), a.cache, a.fetch, a.phase, a.kind, a.radius
    )
    result["segment"] = a.original.name
    deliver(result, log, a.dest)


if __name__ == "__main__":
    main()
