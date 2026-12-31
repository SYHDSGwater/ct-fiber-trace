"""Standalone certificate checker for the one-voxel PHercMANBp example.

No solver, project imports or geometric validator needed. Check every
supporting plane through three of the nine triangle-difference points.
Work with the original unmodified float32 input in exact integer units.
"""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
from scipy.ndimage import label
import tifffile

PLANE_SHA = [
    "eb3ab8bbf82d5fbf52185e800645b121af2f1566fc2fcb3349b69f316629e825",
    "9f06346013e447813b1713de0b9c2104e44b4f41d5e48bd0d37f6254d1927187",
    "2cbee188191eaf8534b3f9d859b98c8b016b673cd39683d8cac1bc547cb64f55",
]
DEN = 4096
PRICE = 1000000
TRIPLES = list(itertools.combinations(range(9), 3))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_points(directory):
    planes = []
    check(
        not (directory / "mask.tif").exists() and not (directory / "mask.png").exists(),
        "Unexpected input mask",
    )
    for letter, digest in zip("xyz", PLANE_SHA):
        f = directory / (letter + ".tif")
        check(hashlib.sha256(f.read_bytes()).hexdigest() == digest, "Wrong input " + letter)
        a = tifffile.imread(f)
        check(a.shape == (762, 731) and a.dtype == np.float32, "Unexpected dimensions or precision")
        planes.append(a)
    coords = np.stack(planes, axis=2)
    use = np.isfinite(coords).all(2) & (coords != -1).any(2)
    coords[~use] = 0.0
    exact = coords.astype(float) * DEN
    check(
        (abs(exact) < 500000000).all() and (np.rint(exact) == exact).all(),
        "Coordinates outside exact conversion",
    )
    xyz = exact.astype(np.int64)
    sections = [np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, 1:], np.s_[1:, :-1]]
    ok = np.logical_and.reduce([use[b] for b in sections])
    for left, right in itertools.combinations(sections, 2):
        ok &= np.square(xyz[left] - xyz[right]).sum(2) <= (60 * DEN) ** 2
    regions, n = label(ok, structure=np.ones((3, 3), dtype=bool))
    check(n > 0 and ok.sum() == 358698 and (regions == 1).sum() == 358050, "Different support")
    return xyz, regions


def subtract(p, q):
    return (p[0] - q[0], p[1] - q[1], p[2] - q[2])


def perpendicular(p, q, r):
    a, b, c = subtract(p, q)
    i, j, k = subtract(r, q)
    return (b * k - c * j, c * i - a * k, a * j - b * i)


def area_prices(xyz, regions):
    # All four triples of three corners contribute with coefficient 1/4.
    # Python ints provide an independent lower and upper enclosure.
    places = np.flatnonzero(regions)
    w = regions.shape[1]
    base = places + places // w
    table = xyz.reshape(-1, 3).tolist()
    faces = {}
    weights = {}
    out_of_component = 0
    for z, p in zip(places.tolist(), base.tolist()):
        a, b, c, d = table[p], table[p + 1], table[p + w + 2], table[p + w + 1]
        t = ((a, b, c), (a, c, d), (a, b, d), (b, c, d))
        price = 0
        for i, j, k in t:
            x, y, v = perpendicular(i, j, k)
            price += math.isqrt(PRICE**2 * (x * x + y * y + v * v)) // (4 * DEN**2)
        if regions.flat[z] == 1:
            faces[z] = t
            weights[z] = price
        else:
            out_of_component += price + 4
    check(sum(weights.values()) > out_of_component, "Main component is not largest")
    return faces, weights


def all_facets(x, y):
    points = [subtract(p, q) for p in x for q in y]
    distance_squared = (2 * DEN) ** 2
    found = False
    for i, j, k in TRIPLES:
        a, b, c = perpendicular(points[i], points[j], points[k])
        if not (a or b or c):
            continue
        u, v, w = points[i]
        rhs = a * u + b * v + c * w
        below = above = False
        for r, s, t in points:
            val = a * r + b * s + c * t
            if val > rhs:
                above = True
            if val < rhs:
                below = True
            if below and above:
                break
        if below and above:
            continue
        check(below != above, "No full-dimensional hull")
        check((below and rhs > 0) or (above and rhs < 0), "Origin outside a supporting plane")
        check(rhs * rhs > distance_squared * (a * a + b * b + c * c), "Insufficient margin")
        found = True
    check(found, "No supporting plane")


def replay(directory, witness_path, terms_path):
    xyz, regions = load_points(directory)
    faces, weights = area_prices(xyz, regions)
    width = regions.shape[1]
    area = sum(weights.values()) + 4 * len(weights)
    with np.load(witness_path, allow_pickle=False) as z:
        arr = z["witness"]
    check(arr.dtype == np.int64 and arr.ndim == 2 and arr.shape[1] == 3, "Bad witness matrix")
    conflicts = set()
    for count, (a, b, which) in enumerate(arr.tolist(), 1):
        check(a in faces and b in faces and a < b and 0 <= which < 8, "Bad pair or triangle ID")
        y, x = divmod(a, width)
        j, i = divmod(b, width)
        check(abs(j - y) > 1 or abs(i - x) > 1, "Adjacent pair")
        diag, k = divmod(which, 4)
        left, right = divmod(k, 2)
        all_facets(faces[a][2 * diag + left], faces[b][2 * diag + right])
        conflicts.add((a, b))
        if count % 10000 == 0:
            print(count, "checked pairs", flush=True)
    check(len(conflicts) == len(arr), "Duplicate pair")
    used = {z: 0 for z in weights}
    total = 0
    with np.load(terms_path, allow_pickle=False) as z:
        keys = json.loads(str(z["desc"]))
        for idx, key in enumerate(keys):
            group = z[str(idx)]
            check(group.dtype == np.int64 and group.ndim == 2, "Bad clause matrix")
            for row in group.tolist():
                cells = row[:-1]
                amount = row[-1]
                check(
                    amount > 0 and len(cells) >= 2 and all(h in faces for h in cells),
                    "Invalid charge",
                )
                if key in ("contact", "triangle"):
                    check(
                        len(cells) == (2 if key == "contact" else 3), "Expected a pair or triangle"
                    )
                    for a, b in itertools.combinations(cells, 2):
                        check(tuple(sorted((a, b))) in conflicts, "Unverified edge")
                    total += amount * (len(cells) - 1)
                else:
                    # For each absent corner of the central cell, a listed
                    # neighbor must share the same missing grid vertex.
                    def corner_sites(cell):
                        p = cell + cell // width
                        return {p, p + 1, p + width + 1, p + width + 2}

                    center = cells.pop(0)
                    check(center not in cells, "Circular neighborhood")
                    check(
                        corner_sites(center) <= set().union(*(corner_sites(h) for h in cells)),
                        "Uncovered corner",
                    )
                    used[center] -= amount
                for h in cells:
                    used[h] += amount
    deficit = sum(max(0, used[q] - weights[q]) for q in used)
    loss = total - deficit
    return dict(
        witness_count=len(conflicts),
        area_upper=area,
        loss_lower=loss,
        overdraw=deficit,
        margin_tenfold=10 * loss - area,
        excludes_ninety_percent=bool(10 * loss > area),
        retained_share_upper=1.0 - loss / area,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "witness_path", "terms_path", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    record = replay(args.directory, args.witness_path, args.terms_path)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print(record)


if __name__ == "__main__":
    main()
