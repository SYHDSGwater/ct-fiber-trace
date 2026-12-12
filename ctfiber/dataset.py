"""Read July 2025 fiber-skeletons blocks and generate two-click evaluations."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import tifffile

from .geometry import distances, interpolate

DEV = (
    "s1_10997_02997_02997_256",
    "s1_08997_02997_02497_256",
    "s1_00497_02497_02997_256",
    "s5_06994_00994_04994_512",
    "s5_07997_02997_05497_256",
    "s5_14997_01497_01497_256",
)
TEST = (
    "s1_00997_02497_02997_256",
    "s1_00497_01497_03997_256",
    "s5_03997_01497_03997_256",
    "s5_07994_01994_05494_512",
    "s5_06494_01994_03994_512",
)
BASE = "fiber-skeletons/Dataset001_sk-fibers-20250124/"


def names(cube):
    if cube not in DEV + TEST:
        raise ValueError(f"Unknown cube {cube!r}")
    scroll, z, y, x, size = cube.split("_")
    stem = ("s1a" if scroll == "s1" else scroll) + f"_{z}z_{y}y_{x}x_{size}"
    return (
        BASE + "imagesTr/" + cube + "_0000.tif",
        BASE + "nml/fibers_" + stem + "_v",
        BASE + "labelsTr/" + cube + ".tif",
    )


def origin(cube):
    return np.array(cube.split("_")[1:4], dtype=int)


def raw_bytes(archive: Path, cube, kind):
    image, prefix, label = names(cube)
    with ZipFile(archive) as f:
        (anno,) = [n for n in f.namelist() if re.fullmatch(prefix + r"\d+\.nml", n)]
        name = {"image": image, "nml": anno, "labels": label}[kind]
        if f.getinfo(name).file_size > 140_000_000:
            raise ValueError(f"Oversize archive entry {name}")
        return f.read(name)


def image_from_bytes(data, cube):
    array = tifffile.imread(io.BytesIO(data))
    if array.dtype != np.uint8 or array.shape != (int(cube.split("_")[-1]),) * 3:
        raise ValueError(f"Unexpected array for {cube}: {array.dtype} {array.shape}")
    return array


def load_cube(archive, cube):
    return image_from_bytes(raw_bytes(archive, cube, "image"), cube)


def path_from_tree(tree):
    """Return the one simple path, or None for malformed or branched trees."""
    nodes = {}
    for n in tree.iter("node"):
        key = n.get("id")
        if key is None or key in nodes:
            return None
        try:
            nodes[key] = [float(n.get(k)) for k in "zyx"]
        except (TypeError, ValueError):
            return None
    adj = {k: [] for k in nodes}
    for edge in tree.iter("edge"):
        a, b = edge.get("source"), edge.get("target")
        if a not in adj or b not in adj or a == b or b in adj[a]:
            return None
        adj[a].append(b)
        adj[b].append(a)
    ends = sorted(k for k, neighbors in adj.items() if len(neighbors) == 1)
    if len(ends) != 2 or any(len(neighbors) not in (1, 2) for neighbors in adj.values()):
        return None
    order = [ends[0]]
    while order[-1] != ends[1]:
        choices = [k for k in adj[order[-1]] if len(order) == 1 or k != order[-2]]
        if len(choices) != 1 or len(order) >= len(nodes):
            return None
        order.append(choices[0])
    if len(order) != len(nodes):
        return None
    x = np.array([nodes[i] for i in order])
    if not np.isfinite(x).all():
        return None
    return x[np.r_[True, np.any(np.diff(x, axis=0) != 0, axis=1)]]


def longest_inside(x, side, margin):
    good = np.all((x >= margin) & (x <= side - 1 - margin), axis=1)
    starts, stops = np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2).T
    runs = [x[a:b] for a, b in zip(starts, stops) if b - a >= 2]
    return max(runs, key=lambda run: distances(run)[-1], default=None)


@dataclass
class Case:
    cube: str
    tree: str
    span: int
    reference: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @property
    def endpoints(self):
        return self.reference[[0, -1]].copy()


def make_cases(nml, cube, span=64, margin=4):
    """One central gap per eligible path plus mutually exclusive exclusion counts."""
    root = ET.fromstring(nml)
    side = int(cube.split("_")[-1])
    result = []
    counts = dict(nonsimple=0, outside=0, short=0, coincident=0, included=0)
    for tree in root.iter("thing"):
        path = path_from_tree(tree)
        if path is None:
            counts["nonsimple"] += 1
            continue
        path = longest_inside(path - origin(cube), side, margin)
        if path is None:
            counts["outside"] += 1
            continue
        arc = distances(path)
        if arc[-1] < span + 24:
            counts["short"] += 1
            continue
        a = (arc[-1] - span) / 2
        b = a + span
        # Keep the original internal vertices for exact arc-length resampling.
        p, q, outer_l, outer_r = interpolate(path, arc, [a, b, a - 12, b + 12])
        if np.linalg.norm(q - p) < 1.0:
            counts["coincident"] += 1
            continue
        ref = np.vstack((p, path[(arc > a) & (arc < b)], q))
        result.append(Case(cube, tree.get("id"), span, ref, p - outer_l, outer_r - q))
        counts["included"] += 1
    return result, counts
