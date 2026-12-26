"""Remove all annotations inside the same slab. Keep independent visible stubs.

Nothing from the inside, including existence of an opposite terminal, is required
to construct an observation. Labels are derived separately from event adjacency.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from xml.etree import ElementTree as ET

import numpy as np

from ctfiber import dataset
from ctfiber.geometry import distances, interpolate


def salt(s):
    return hashlib.sha256(s.encode("utf-8")).digest()


@dataclass
class Panel:
    cube: str
    axis: int
    width: int
    left: np.ndarray
    right: np.ndarray
    truth: np.ndarray       # -1 = no mate in the observed set
    paths: dict             # keyed by low-side index
    ids: tuple              # two side-specific permutations of private keys
    held: tuple             # development only

    @property
    def key(self):
        return f"{self.cube}.{self.axis}.{self.width}"

    def masked(self, fraction=0.25):
        """Independently mask a fraction of the right bank, including unmatched ends."""
        keep = np.array([
            int.from_bytes(salt("remove/" + key)[:4], "little") / 2**32 >= fraction
            for key in self.ids[1]
        ], dtype=bool)
        take = np.full(len(keep) + 1, -1, dtype=int)
        take[np.flatnonzero(keep)] = np.arange(keep.sum())
        target = take[self.truth]
        return Panel(self.cube, self.axis, self.width, self.left, self.right[keep], target,
                     {i: path for i, path in self.paths.items() if target[i] >= 0},
                     (self.ids[0], [k for k, ok in zip(self.ids[1], keep) if ok]),
                     (self.held[0], self.held[1][keep]))

    def perturbed(self, amplitude=0.75):
        """Perturb only observed coordinates. Keep identities and references fixed."""
        def noise(keys):
            return np.asarray([
                np.random.default_rng(int.from_bytes(salt("shift/" + k)[:8], "little"))
                .uniform(-amplitude, amplitude, size=(2, 3))
                for k in keys
            ]).reshape(-1, 2, 3)
        return Panel(self.cube, self.axis, self.width, self.left + noise(self.ids[0]),
                     self.right + noise(self.ids[1]), self.truth, self.paths, self.ids, self.held)


def polylines(archive, cube):
    nml = ET.fromstring(dataset.raw_bytes(archive, cube, "nml"))
    side = int(cube.split("_")[-1])
    paths = {}
    for tree in nml.iter("thing"):
        key = tree.get("id")
        if key is None or key in paths:
            raise ValueError("Expected distinct IDs")
        p = dataset.path_from_tree(tree)
        if p is None:
            continue
        p = dataset.longest_inside(p - dataset.origin(cube), side, margin=4)
        if p is not None:
            paths[key] = p
    return paths


def intersections(p, arc, axis, lo, hi):
    """Events are (distance, side, entering slab) in input order."""
    h = p[:, axis]
    events = []
    for side, plane in enumerate((lo, hi)):
        mask = h < plane if side == 0 else h > plane
        for i in np.flatnonzero(mask[1:] != mask[:-1]):
            f = (plane - h[i]) / (h[i + 1] - h[i])
            t = arc[i] + f * (arc[i + 1] - arc[i])
            events.append((float(t), side, bool(mask[i])))
    return sorted(events)


def section(lines, cube, axis, width, history=24.0, retreat=0.0):
    """Two banks. Every visible end with history qualifies, including orphans."""
    from bench.subset import available
    edge = int(cube.split("_")[-1])
    center = edge * 0.5 - 0.5   # between voxel centers for even widths
    lo, hi = center - width / 2, center + width / 2
    if not 0 < lo < hi < edge - 1 or history <= 0:
        raise ValueError("Invalid section")
    banks = ({}, {})
    refs = {}
    stem = f"slab-v1/{cube}/{axis}/{width}/"
    for name, p in lines.items():
        arc = distances(p)
        events = intersections(p, arc, axis, lo, hi)
        keys, actual = {}, {}
        for k, (t, bank, entering) in enumerate(events):
            token = stem + f"{bank}/{name}/{k}"
            if retreat:
                offset = int.from_bytes(salt("retreat/" + token)[:4],"little") / 2**32 * retreat
                t += (-1 if entering else 1) * offset
            actual[k] = t
            if entering:
                outer = events[k-1][0] if k > 0 else 0.0
                old = t - history
                if old < outer:
                    continue
            else:
                outer = events[k+1][0] if k+1 < len(events) else arc[-1]
                old = t + history
                if old > outer:
                    continue
            q = interpolate(p, arc, [old, t])
            if np.linalg.norm(q[1] - q[0]) < 1.0:
                continue
            keys[k] = token
            banks[bank][token] = q, not available(cube, name)
        for k, ((t, b, enters), (u, c, ends)) in enumerate(zip(events, events[1:])):
            if not enters or ends or b == c or k not in keys or k + 1 not in keys:
                continue
            t, u = actual[k], actual[k+1]
            start, end = interpolate(p, arc, [t, u])
            path = np.vstack((start, p[(arc > t) & (arc < u)], end))
            key, mate = keys[k], keys[k+1]
            if b == 1:
                key, mate, path = mate, key, path[::-1].copy()
            refs[key] = mate, path
    names = tuple(sorted(bank, key=lambda k: salt("order/" + k)) for bank in banks)
    points = [np.asarray([bank[k][0] for k in keys]).reshape(-1, 2, 3)
              for bank, keys in zip(banks, names)]
    held = tuple(np.asarray([bank[k][1] for k in keys], dtype=bool)
                 for bank, keys in zip(banks, names))
    lookup = {key: i for i, key in enumerate(names[1])}
    target = np.full(len(names[0]), -1, dtype=int)
    paths = {}
    for i, key in enumerate(names[0]):
        if key in refs:
            mate, path = refs[key]
            target[i] = lookup[mate]
            paths[i] = path
    if len(set(target[target >= 0])) != len(paths):
        raise ValueError("Repeated mate")
    return Panel(cube, axis, width, *points, target, paths, names, held)


def panels(archive, cubes, widths, *, retreat=0.0):
    for cube in cubes:
        lines = polylines(archive, cube)
        for width in widths:
            for axis in range(3):
                yield section(lines, cube, axis, width, retreat=retreat)
