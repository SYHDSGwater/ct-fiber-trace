"""Inspect a gained nine-by-nine sampling neighborhood on PHerc1667.

Work in the annotation volume with the published registration. A location is
a seed scribble sample. Never treat the number of samples as a count of letters.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from ct_examples import png
from fiber_paths import TraceIndex, PITCH
from grid import read
from label_space import mapper
from late_cut import check_parent
from point_windows import codes
from resampled_traces import same_chart
from scan_tiles import Scan, Tiles, validate, download
from stos_points import CATEGORIES
from wide_view import section_lines, PPQ as FIELD_PITCH

SCAN = Scan(
    "PHerc1667",
    "20251217075048",
    2.399,
    (37076, 15229, 15229),
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/0/",
)
N = 15
SAMPLES = 64
XY = 512
DEPTH = (-8, -4, 0, 4, 8)


class Native(Tiles):
    def __init__(self, cache, fetch):
        self.scan = SCAN
        self.root = Path(cache) / SCAN.stamp
        self.fetch = fetch
        self.sizes = {}
        self.digests = {}
        self.pages = {}
        f = self.root / "level.json"
        if fetch and not f.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            raw = download(SCAN.url + ".zarray", 16384)
            validate(SCAN, json.loads(raw))
            with f.open("xb") as out:
                out.write(raw)
        validate(SCAN, json.loads(f.read_bytes()))
        self.index_shape = tuple((v + 127) // 128 for v in SCAN.shape)


def project(point, quad):
    """Closest barycentric address on the first split, including edge cases."""
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    best = None
    for tri in ([0, 1, 3], [0, 3, 2]):
        a, b, c = quad[tri]
        ab = b - a
        ac = c - a
        t = np.column_stack((ab, ac))
        u, v = np.linalg.lstsq(t, point - a, rcond=None)[0]
        offers = []
        if min(u, v, 1.0 - u - v) >= 0:
            offers.append(np.array([1.0 - u - v, u, v]))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            start, end = quad[tri[i]], quad[tri[j]]
            e = end - start
            d = np.clip(np.dot(e, point - start) / max(1.0e-30, np.dot(e, e)), 0.0, 1.0)
            f = np.zeros(3)
            f[i] = 1.0 - d
            f[j] = d
            offers.append(f)
        for w in offers:
            normal = np.cross(ab, ac)
            if np.linalg.norm(normal) <= 0:
                continue
            near = w @ quad[tri]
            distance = float(np.linalg.norm(near - point))
            if best is None or distance < best[0]:
                best = distance, w @ uv[tri], near, normal / np.linalg.norm(normal)
    if best is None:
        raise ValueError("Degenerate location")
    return best


def identify(before, after, labels, transform):
    g = read(before)
    s = read(after)
    delta = check_parent(s, g)
    if not delta.any():
        raise ValueError("No new positions on this raster")
    with np.load(labels / "PHerc1667.npz", allow_pickle=False) as src:
        if src["names"].tolist() != list(CATEGORIES):
            raise ValueError("Expected the STOS label bundle")
        raw = src["x"][src["tag"] == 0]
    xyz = mapper(transform, "1667")(s)
    points = TraceIndex(raw)
    first, second = same_chart(points, xyz, g.ok, s.ok)
    a, b = (codes(q, m, len(raw)) for q, m in [(first, g.ok), (second, s.ok)])
    gained = (a[:, 2] < 2) & (b[:, 2] >= 2)
    if not gained.any():
        raise ValueError("No gains at these marked positions")
    ids = np.flatnonzero(gained)
    ii, faces, depth = second
    slots = np.searchsorted(ii, ids)
    if not np.array_equal(ii[slots], ids):
        raise ArithmeticError("Inconsistent support")
    y, x = np.divmod(faces[slots, 0], s.ok.shape[1])
    uv = np.column_stack((y, x))
    # Preset example selection maximizes the number of gains inside the
    # nine-by-nine neighborhood. Break ties by center proximity then index.
    near = cKDTree(uv).query_ball_point(uv, 4, p=np.inf, return_length=True)
    choice = min(
        range(len(ids)), key=lambda k: (-near[k], float(depth[slots[k]].max()), int(ids[k]))
    )
    row = int(y[choice])
    col = int(x[choice])
    if min(s.ok.shape) < N:
        raise ValueError("Small raster")
    top = min(max(row - N // 2, 0), s.ok.shape[0] - N)
    left = min(max(col - N // 2, 0), s.ok.shape[1] - N)
    region = np.s_[top : top + N, left : left + N]
    flags = np.where(g.ok[region], 1, np.where(s.ok[region], 2, 0)).astype(np.uint8)
    window = xyz[top : top + N + 1, left : left + N + 1].copy() * (PITCH / SCAN.pitch)
    center = raw[ids[choice]] * (PITCH / SCAN.pitch)
    nearby = []
    index = []
    for k in range(len(x)):
        j = int(x[k] - left)
        i = int(y[k] - top)
        if not (0 <= i < N and 0 <= j < N):
            continue
        pos = raw[ids[k]] * (PITCH / SCAN.pitch)
        patch = window[i : i + 2, j : j + 2].reshape(4, 3)
        dist, at, hit, normal = project(pos, patch)
        if abs(dist * SCAN.pitch - depth[slots[k], 0]) > 1.0e-4:
            raise ArithmeticError("Unstable nearest point")
        if k == choice:
            dot = float(np.dot(pos - hit, normal))
            origin = [int(j), int(i)]
            target = hit
        nearby.append(
            [
                float(at[0] + j),
                float(at[1] + i),
                *map(float, pos),
                float(dist * SCAN.pitch),
                int(k == choice),
            ]
        )
        index.append(int(ids[k]))
    new_in_roi = int((flags == 2).sum())
    a0 = int((a[:, 2] >= 2).sum())
    b0 = int((b[:, 2] >= 2).sum())
    meta = dict(
        original=a0,
        after=b0,
        gained=int(gained.sum()),
        lost=int(((a[:, 2] >= 2) & (b[:, 2] < 2)).sum()),
        count=len(raw),
        u=left,
        v=top,
        target=origin,
        xyz=center.tolist(),
        projected=target.tolist(),
        signed_depth=dot,
        site_distances=depth[slots[choice]].tolist(),
        concentration=int(near[choice]),
        new_here=new_in_roi,
        shown=len(nearby),
        positions=nearby,
        original_center_supported=bool(a[ids[choice], 0] >= 2),
    )
    return window, flags, meta


def surface(x, flags):
    y, u = np.indices((N * SAMPLES, N * SAMPLES), np.int32)
    active = flags[y // SAMPLES, u // SAMPLES] > 0
    i, j = y[active] // SAMPLES, u[active] // SAMPLES
    v = (y[active] % SAMPLES + 0.5) / SAMPLES
    w = (u[active] % SAMPLES + 0.5) / SAMPLES
    a = x[i, j]
    b = x[i, j + 1] - a
    c = x[i + 1, j] - a
    d = x[i + 1, j + 1] - a
    points = (
        a
        + b * np.maximum(w - v, 0.0)[:, None]
        + c * np.maximum(v - w, 0.0)[:, None]
        + d * np.minimum(v, w)[:, None]
    )
    direction = np.where((w >= v)[:, None], np.cross(b, d), np.cross(d, c))
    norm = np.linalg.norm(direction, axis=1, keepdims=True)
    return active, points, np.divide(direction, norm, out=np.zeros_like(direction), where=norm > 0)


def sample(x, flags, info, cache, fetch):
    active, points, normal = surface(x, flags)
    center = np.array(info["xyz"], float)
    low = np.clip(center[:2] - (XY - 1) * 0.5, 0, np.array(SCAN.shape[:0:-1]) - XY - 1)
    xy = np.indices((XY, XY))[::-1].reshape(2, -1).T + low
    c = int(round(center[2]))
    z = [c + t for t in (-48, -16, -8, -2, 0, 2, 8, 16, 48) if 0 <= c + t < SCAN.shape[0] - 1]

    def plane(h):
        return np.column_stack([xy, np.full(len(xy), h)])

    t = Native(cache, fetch)
    t.preload((points + normal * u for u in DEPTH), cap=340)
    t.preload((plane(h) for h in z), cap=132)
    a, b = np.nanpercentile(t.sample(plane(c)), [0.3, 99.7])
    if not np.isfinite([a, b]).all() or b <= a:
        raise ValueError("No dynamic range")

    def convert(y):
        return np.clip((np.nan_to_num(y, nan=a) - a) * 255.0 / (b - a), 0, 255).astype(np.uint8)

    layers = []
    sections = []
    for offset in DEPTH:
        q = t.sample(points + normal * offset)
        raw = np.zeros(active.shape + (2,), np.uint8)
        raw[active, 0] = convert(q)
        raw[active, 1] = np.isfinite(q) * 255
        layers.append(dict(offset=offset, view=png(raw)))
    for h in z:
        lines = section_lines(x, flags, h, low)
        for line in lines:
            for i in range(5, 9):
                line[i] *= SAMPLES / FIELD_PITCH
        sections.append(
            dict(z=h, view=png(convert(t.sample(plane(h))).reshape(XY, XY)), lines=lines)
        )
    return dict(
        stamp=SCAN.stamp,
        pitch=SCAN.pitch,
        origin=low.tolist(),
        center=c,
        levels=z,
        stats=info,
        views=layers,
        frames=sections,
        flags=flags.tolist(),
        size=XY,
        n=N,
        step=SAMPLES,
        chunks=len(t.pages),
        data_bytes=sum(t.sizes.values()),
        levels_of_gray=[a, b],
    ), t.digests


def deliver(dest, payload, digests):
    template = Path(__file__).with_name("ink_site.html").read_text("utf8")
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False, ensure_ascii=True).replace(
        "<", r"\u003c"
    )
    if template.count("__DATA__") != 1:
        raise ValueError("Template mismatch")
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "review.html").open("x", encoding="utf8") as f:
        f.write(template.replace("__DATA__", body))
    with (dest / "sources.json").open("x", encoding="utf8") as f:
        json.dump(dict(tile_sha256=digests, stats=payload["stats"]), f, indent=2, allow_nan=False)


def run(before, after, labels, transform, dest, cache, fetch=False):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if (
        any(
            dest.resolve().is_relative_to(t.resolve())
            or cache.resolve().is_relative_to(t.resolve())
            for t in (before, after, labels, transform)
        )
        or dest.resolve().is_relative_to(cache.resolve())
        or cache.resolve().is_relative_to(dest.resolve())
    ):
        raise ValueError("Use independent input, cache and output folders")
    xyz, flags, info = identify(before, after, labels, transform)
    payload, digests = sample(xyz, flags, info, cache, fetch)
    deliver(dest, payload, digests)
    print("New ink neighborhoods", info["gained"], "lost", info["lost"])
    print("Keep local", dest / "review.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "labels", "transform", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--fetch", action="store_true", help="Fetch public tiles only when permitted")
    run(**vars(p.parse_args()))
