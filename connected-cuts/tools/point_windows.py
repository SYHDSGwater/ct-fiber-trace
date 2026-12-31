"""Test whether a complete chart window remains around an external position."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from numba import njit

from fiber_paths import TraceIndex, RADII
from grid import read, retained
from late_cut import check_parent
from run_cut import dump
from strip_cost import above, cleanup, cells
from stos_points import registration, CATEGORIES

HALF = (0, 2, 4, 8)


@njit
def context(ok, q):
    """Largest supported Chebyshev radius up to eight, on both assignments."""
    h, w = ok.shape
    out = np.full(len(q), -1, np.int8)
    for p in range(len(q)):
        best = 8
        for k in range(2):
            if k and q[p, 0] == q[p, 1]:
                continue
            r = q[p, k] // w
            c = q[p, k] % w
            best = min(best, r, c, h - r - 1, w - c - 1)
            for y in range(max(0, r - best), min(h, r + best + 1)):
                for x in range(max(0, c - best), min(w, c + best + 1)):
                    if not ok[y, x]:
                        best = min(best, max(abs(y - r), abs(x - c)) - 1)
                        if best < 0:
                            break
                if best < 0:
                    break
        out[p] = best
    return out


def codes(assignment, ok, n):
    ids, faces, dist = assignment
    if (
        ok.dtype != bool
        or ok.ndim != 2
        or len(ids) != len(faces)
        or faces.shape != (len(ids), 2)
        or faces.dtype.kind not in "iu"
        or ids.dtype.kind not in "iu"
        or ids.ndim != 1
        or dist.shape != faces.shape
        or not np.isfinite(dist).all()
        or (dist < 0).any()
        or (ids < 0).any()
        or (ids >= n).any()
        or (ids[1:] <= ids[:-1]).any()
        or (faces < 0).any()
        or (faces >= ok.size).any()
    ):
        raise ValueError("Input assignments and chart do not agree")
    radius = context(ok, faces.astype(np.int64))
    far = dist.max(axis=1)
    band = sum((far <= r).astype(np.uint8) for r in RADII)
    values = np.zeros((n, len(HALF)), np.uint8)
    for i, r in enumerate(HALF):
        usable = radius >= r
        values[ids[usable], i] = band[usable]
    return values


def supports(g, choices):
    raw = above(g)
    clean, skip = cleanup(raw, 3)
    if skip:
        raise ValueError("No useable strip on this chart")
    yield "original", g.ok
    for key, cut in choices.items():
        yield key, retained(g, cut)
        first, skip = cleanup(raw & ~cut, 3)
        if skip:
            raise ValueError("No useable strip for a supplied mask")
        yield "early_" + key, cells(first) & g.ok
        yield "late_" + key, cells(clean & ~cut) & g.ok


def summary(data, group, names, contrasts):
    table = {}
    if any(
        a.shape != (len(group), len(HALF))
        or np.any(a[:, 1:] > a[:, :-1])
        or a.dtype != np.uint8
        or np.any(a > len(RADII))
        for a in data.values()
    ):
        raise ValueError("Inconsistent window support codes")
    for i, label in enumerate(names):
        which = group == i
        if not which.any():
            continue
        entry = table[label] = dict(n=int(which.sum()), thresholds={})
        p = {k: a[which] for k, a in data.items()}
        for d, dist in enumerate(RADII):
            hold = len(RADII) - d
            r = entry["thresholds"][str(int(dist))] = {}
            flags = {k: a >= hold for k, a in p.items()}
            r["totals"] = {k: x.sum(axis=0).tolist() for k, x in flags.items()}
            r["pairs"] = {}
            for first, second in contrasts:
                a, b = flags[first], flags[second]
                r["pairs"][second + "_vs_" + first] = dict(
                    gained=(b & ~a).sum(0).tolist(), lost=(a & ~b).sum(0).tolist()
                )
    return dict(context_radius=list(HALF), classes=table)


def evaluate(labels, frame, transform, before, after, dest, parent=None):
    if (
        dest.exists()
        or dest.is_symlink()
        or any(dest.resolve().is_relative_to(t.resolve()) for t in (before, after, parent) if t)
    ):
        raise FileExistsError("Use a fresh path outside the input surfaces")
    name, convert = registration(transform, frame)
    with np.load(labels / (name + ".npz"), allow_pickle=False) as f:
        x, tag = f["x"], f["tag"]
        if (
            f["names"].tolist() != list(CATEGORIES)
            or tag.shape != (len(x),)
            or tag.dtype.kind not in "iu"
            or (tag < 0).any()
            or (tag >= len(CATEGORIES)).any()
        ):
            raise ValueError("Use the STOS preparation output")
    idx = TraceIndex(x)
    n = len(x)
    if parent:
        g = read(parent)
        assignment = idx.assign(convert(g), g.ok)
        cuts = dict(prior=check_parent(g, read(before)), alternative=check_parent(g, read(after)))
        data = {k: codes(assignment, v, n) for k, v in supports(g, cuts)}
        compare = [(prefix + "prior", prefix + "alternative") for prefix in ("", "early_", "late_")]
    else:

        def one(path):
            g = read(path)
            return codes(idx.assign(convert(g), g.ok), g.ok, n)

        data = {"prior": one(before), "alternative": one(after)}
        compare = [("prior", "alternative")]
    result = summary(data, tag, CATEGORIES, compare)
    dest.mkdir(parents=True)
    dump(dest / "summary.json", result)
    with (dest / "support.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    print("Context half widths", HALF)
    for name, v in result["classes"].items():
        print(name, v["thresholds"]["40"]["totals"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("labels", "before", "after", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--frame", required=True, help="Scan timestamp for the stored XYZ")
    p.add_argument("--transform", required=True, type=Path, help="Matching published registration")
    p.add_argument("--parent", type=Path, help="Shared uncut input for mask-only comparisons")
    evaluate(**vars(p.parse_args()))
