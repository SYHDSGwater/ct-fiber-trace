"""Measure distance from new triangle samples to a collection in one CT frame.

This accepts fixed-grid additions only. Use the exact same scan, coordinate
order and voxel pitch throughout. These are geometric area integrals. Never
interpret them as an estimate of new readable material.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from grid import read
from late_cut import check_parent
from overlap import bounded, positions, uniform_weights, distance2
from run_cut import dump

RANGES = (10, 20, 40, 80)
FACES = ((0, 1, 3), (0, 3, 2), (0, 1, 2), (1, 3, 2))


def quads(s, ids):
    y, x = np.divmod(ids, s.ok.shape[1])
    return np.stack([s.xyz[y + i, x + j] for i in (0, 1) for j in (0, 1)], axis=1).astype(float)


def triangles(corners):
    return corners[:, np.asarray(FACES, np.int32)]


def changed(s, old, shape):
    ok = bounded(s, shape)
    added = np.flatnonzero(ok & ~old)
    data = quads(s, added)
    # Each triangulation contributes half its area.
    a, b, c = np.moveaxis(triangles(data), 2, 0)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=2) * 0.25
    if not np.allclose(area.sum(1), s.area.ravel()[added], rtol=1.0e-10, atol=1.0e-9):
        raise ArithmeticError("Area mismatch")
    return added, data, area


@njit
def samples(xyz, key, draws, out):
    for q in range(len(xyz)):
        for t in range(4):
            i, j, k = key[t, 0], key[t, 1], key[t, 2]
            for r in range(draws.shape[2]):
                for d in range(3):
                    out[q, t, r, d] = (
                        xyz[q, i, d] * draws[q, t, r, 0]
                        + xyz[q, j, d] * draws[q, t, r, 1]
                        + xyz[q, k, d] * draws[q, t, r, 2]
                    )


@njit
def update(
    points,
    centers,
    radii,
    owner,
    hit,
    origins,
    widths,
    tags,
    quad,
    other,
    new,
    axis,
    block,
    counts,
    links,
    high,
):
    """Three bands. Same raster and split, any old split, any other new split."""
    for k0 in range(len(block)):
        i = block[k0]
        for j0 in range(counts[k0], counts[k0 + 1]):
            j = links[j0]
            same = owner[i] == tags[j]
            if new and same:
                continue
            radius = radii[i] + widths[j] + high[-1]
            r = 0.0
            for h in range(3):
                r += (centers[i, h] - origins[j, h]) ** 2
            if r > radius * radius + 1.0e-6:
                continue
            for t in range(4):
                for m in range(points.shape[2]):
                    p = points[i, t, m]
                    grade = hit[i, t, m, axis]
                    if grade == 4 and (new or not same or hit[i, t, m, 0] == 4):
                        continue
                    bound = widths[j] + high[-1]
                    dist = 0.0
                    for h in range(3):
                        dist += (p[h] - origins[j, h]) ** 2
                    if dist > bound * bound + 1.0e-6:
                        continue
                    for diagonal in range(2):
                        first = 2 * diagonal
                        d = 1.0e40
                        for u in range(first, first + 2):
                            a, b, c = other[u]
                            d = min(d, distance2(p, quad[j, a], quad[j, b], quad[j, c]))
                        rank = 0
                        for h in range(4):
                            if d <= high[h] ** 2:
                                rank += 1
                        if same and diagonal == t // 2 and rank > hit[i, t, m, 0]:
                            hit[i, t, m, 0] = rank
                        if rank > hit[i, t, m, axis]:
                            hit[i, t, m, axis] = rank


class Cloud:
    def __init__(self, cells, seeds, pitch, draws=64):
        if not 1 <= draws <= 512 or not np.isfinite(pitch) or pitch <= 0:
            raise ValueError("Bad sampling scale")
        self.levels = np.array(RANGES, float) / pitch
        self.face = np.array(FACES, dtype=np.int64)
        size = np.array([len(x) for x in cells], np.int64)
        if not len(size) or not size.sum():
            raise ValueError("No in-bounds additions")
        if len(seeds) != len(cells):
            raise ValueError("One seed per chart required")
        self.owner = np.repeat(np.arange(len(size), dtype=np.int32), size)
        self.bounds = np.r_[0, np.cumsum(size, dtype=np.int64)]
        self.quad = np.concatenate(cells)
        self.centers = self.quad.mean(axis=1)
        self.radii = np.linalg.norm(self.quad - self.centers[:, None, :], axis=2).max(axis=1)
        self.points = np.empty((len(self.owner), 4, draws, 3), float)
        for i, x in enumerate(cells):
            rng = np.random.default_rng(seeds[i])
            for t in range(0, len(x), 1024):
                z = x[t : t + 1024]
                take = slice(self.bounds[i] + t, self.bounds[i] + t + len(z))
                samples(z, self.face, uniform_weights(rng, len(z), draws), self.points[take])
        self.hit = np.zeros(self.points.shape, np.uint8)

    def visit(self, origins, widths, tags, quad, new=False):
        if not len(widths):
            return
        # Search spheres enclose both triangulations, even when the mean
        # of the corners is off the surface. Test point-to-triangle distance
        # only after adding a numerical margin to each pruning radius.
        z = float(widths.max()) + self.levels[-1] + 1.0e-6
        lo = origins.min(0) - z
        hi = origins.max(0) + z
        which = np.flatnonzero(
            (
                (self.centers + self.radii[:, None] >= lo)
                & (self.centers - self.radii[:, None] <= hi)
            ).all(1)
        )
        if not len(which):
            return
        tree = cKDTree(origins)
        for k in range(0, len(which), 512):
            select = which[k : k + 512]
            found = tree.query_ball_point(
                self.centers[select], self.radii[select] + z, return_sorted=False
            )
            counts = np.r_[0, np.cumsum([len(v) for v in found], dtype=np.int64)]
            if not counts[-1]:
                continue
            links = np.concatenate(found).astype(np.int64, copy=False)
            update(
                self.points,
                self.centers,
                self.radii,
                self.owner,
                self.hit,
                origins,
                widths,
                tags,
                quad,
                self.face,
                new,
                2 if new else 1,
                select,
                counts,
                links,
                self.levels,
            )

    def old(self, g, i, shape):
        valid = bounded(g, shape)
        ids = np.flatnonzero(valid)
        for k in range(0, len(ids), 160000):
            local = ids[k : k + 160000]
            centers, radii = positions(g.xyz, local)
            self.visit(centers, radii, np.full(len(local), i, np.int32), quads(g, local))

    def finish(self):
        self.visit(self.centers, self.radii, self.owner, self.quad, True)
        if np.any(self.hit[..., 1] < self.hit[..., 0]):
            raise ArithmeticError("Lost prior support")
        counts = []
        for i in range(len(self.bounds) - 1):
            x = self.hit[self.bounds[i] : self.bounds[i + 1]]
            if len(x):
                x[..., 2] = np.maximum(x[..., 1], x[..., 2])
            # (#cells, 4 faces, 3 exclusions, 4 radii)
            counts.append(np.stack([(x < k).sum(2, dtype=np.int32) for k in (4, 3, 2, 1)], axis=-1))
        return counts


def integrate(area, counts, pitch, draws=64):
    if (
        area.shape != counts.shape[:2]
        or counts.shape[2:] != (3, 4)
        or np.any(counts > draws)
        or np.any(counts < 0)
    ):
        raise ValueError("Bad sample counts")
    if np.any(np.diff(counts, axis=2) > 0) or np.any(np.diff(counts, axis=3) > 0):
        raise ArithmeticError("Expected nested support")
    x = area * (pitch / 10000.0) ** 2
    estimate = np.einsum("ij,ijkl->kl", x, counts.astype(float)) / draws
    return dict(
        cells=len(area),
        cm2=float(x.sum()),
        distance_um=list(RANGES),
        same_split_cm2=estimate[0].tolist(),
        outside_prior_cm2=estimate[1].tolist(),
        outside_other_new_too_cm2=estimate[2].tolist(),
        sum_squared_weights_cm4=float((x * x).sum() / draws),
    )


def estimate(inputs, shape, pitch, draws=64):
    keys = list(inputs)
    if not keys or len(shape) != 3 or any(type(i) is not int or i <= 1 for i in shape):
        raise ValueError("Supply nonempty pairs and one Z, Y, X frame shape")
    if not np.isfinite(pitch) or pitch <= 0 or not 1 <= draws <= 512:
        raise ValueError("Bad pitch or sample count")
    data = []
    area = []
    seeds = []
    for label, old, new in keys:
        a, b = read(old), read(new)
        check_parent(b, a)
        _, x, w = changed(b, a.ok, shape)
        data.append(x)
        area.append(w)
        seeds.append(int.from_bytes(("margin-" + label).encode("utf8"), "little"))
        del a, b
    if len(set(seeds)) != len(seeds):
        raise ValueError("Use a unique ID per pair")
    if not sum(map(len, data)):
        return integrate(np.empty((0, 4)), np.empty((0, 4, 3, 4), np.int32), pitch, draws)
    cloud = Cloud(data, seeds, pitch, draws)
    for i, (_, path, _) in enumerate(keys):
        cloud.old(read(path), i, shape)
    counts = cloud.finish()
    return integrate(np.concatenate(area), np.concatenate(counts), pitch, draws)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "pairs",
        type=Path,
        help="JSON list of [unique label, strict surface, extended surface] arrays",
    )
    p.add_argument("result", type=Path)
    p.add_argument("--zyx", nargs=3, type=int, required=True, help="Single CT frame shape")
    p.add_argument("--pitch", type=float, required=True, help="Voxel spacing in micrometers")
    p.add_argument("--draws", type=int, default=64)
    args = p.parse_args()
    rows = [(tag, Path(a), Path(b)) for tag, a, b in json.loads(args.pairs.read_bytes())]
    if (
        args.result.exists()
        or args.result.is_symlink()
        or any(
            args.result.resolve().is_relative_to(q.resolve()) for _, a, b in rows for q in (a, b)
        )
    ):
        raise FileExistsError("Choose a new output file outside the inputs")
    stats = estimate(rows, args.zyx, args.pitch, args.draws)
    dump(args.result, stats)
    print("Estimated areas beyond prior rasters in square centimeters", stats["outside_prior_cm2"])
