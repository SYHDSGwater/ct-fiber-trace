"""Construct competing two-click hypotheses from spatially adjacent NML paths.

Each alternative holds both the first click and the straight-line distance
constant. A different annotation ID is used as a proxy for another fiber.
Retain a neighbor only if its annotated path extends back alongside the query.
This challenge tests the model's preferences, not physical ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

from ctfiber.dataset import longest_inside, origin, path_from_tree
from ctfiber.geometry import distances, interpolate, resample


def read_paths(nml, cube):
    paths = {}
    for tree in ET.fromstring(nml).iter("thing"):
        path = path_from_tree(tree)
        if path is None:
            continue
        path = longest_inside(path - origin(cube), int(cube.split("_")[-1]), 4)
        if path is not None:
            paths[tree.get("id")] = path
    return paths


@dataclass
class Competitor:
    tree: str
    end: np.ndarray
    separation: float


class NearbyPaths:
    def __init__(self, paths):
        self.paths = {}
        owners, clouds = [], []
        for name, path in paths.items():
            arc = distances(path)
            if arc[-1] < 16:
                continue
            self.paths[name] = path, arc
            # Candidate filter only. The intersection uses the actual segments.
            n = int(np.ceil(arc[-1] / 4)) + 1
            owners.extend([name] * n)
            clouds.append(resample(path, n))
        self.owners = np.asarray(owners)
        self.tree = cKDTree(np.concatenate(clouds) if clouds else np.empty((0, 3)))

    def find(self, name, p, q, *, low=5.0, high=24.0):
        """Other annotated paths near q, intersected with the sphere at p."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        length = np.linalg.norm(q - p)
        if length < 32.0:
            return []
        u = (q - p) / length
        cap = min(high, 0.35 * length)
        nearby = self.tree.query_ball_point(q, cap + 2.01)
        found = []
        for key in np.unique(self.owners[nearby]):
            if key == name:
                continue
            path, arc = self.paths[key]
            # A point on segment x+d*t has squared radius |x-p+d*t|^2.
            # Restrict to segments whose local direction can continue back.
            v = np.diff(path, axis=0)
            d = v / np.diff(arc)[:, None]
            x = path[:-1] - p
            b = np.einsum("ij,ij->i", x, d)
            h2 = length**2 - np.einsum("ij,ij->i", x, x) + b * b
            root = np.sqrt(np.maximum(h2, 0.0))
            sign = np.sign(d @ u)
            # Select the root whose outward tangent is aligned with p -> q.
            # For our cone (<=.35 radii) and dot cutoff it is unique.
            along = -b + sign * root
            pos = arc[:-1] + along
            back = pos - sign * (0.75 * length)
            ok = (
                (h2 >= 0.0)
                & (np.abs(d @ u) >= 0.7)
                & (along >= 0.0)
                & (along <= np.diff(arc))
                & (back >= 0.0)
                & (back <= arc[-1])
            )
            best = None
            for j in np.flatnonzero(ok):
                end = path[j] + along[j] * d[j]
                gap = np.linalg.norm(end - q)
                if gap < low or gap > cap:
                    continue
                anchor = interpolate(path, arc, [back[j]])[0]
                # Exclude paths that just graze or cross near the far endpoint.
                if np.dot(end - anchor, u) < 0.55 * length:
                    continue
                if best is None or gap < best.separation:
                    best = Competitor(str(key), end, float(gap))
            if best:
                found.append(best)
        return sorted(found, key=lambda z: (z.separation, z.tree))
