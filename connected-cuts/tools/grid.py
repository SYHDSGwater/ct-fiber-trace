"""Grid identities and area accounting for whole-quad cuts.

An input cell here means a vertex. A quad has four such vertices. Coordinates
on disk are XYZ. Match Windcheck v0.3.2 certificate semantics when comparing
areas, and separately require a second contact check with the z>0 loader.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy import ndimage as ndi
import tifffile


@dataclass
class Surface:
    xyz: np.ndarray
    valid: np.ndarray
    area: np.ndarray
    ok: np.ndarray
    labels: np.ndarray
    total: np.ndarray
    core: np.ndarray


def folder_check(path, provenance):
    path, provenance = Path(path), Path(provenance)
    rec = json.loads(provenance.read_bytes())
    digests = rec["input"]["hashes"]
    for a in ("x", "y", "z", "mask"):
        f = path / (a + ".tif")
        if f.is_file():
            with f.open("rb") as file:
                actual = hashlib.file_digest(file, "sha256").hexdigest()
        else:
            actual = None
        if actual != digests.get(a) or (a != "mask" and actual is None):
            raise ValueError("Wrong input bytes for " + f.name)
    if (path / "mask.png").exists():
        raise ValueError("Unexpected unbound PNG mask")


def load_planes(path):
    path = Path(path)
    planes = [tifffile.imread(path / (a + ".tif")) for a in "xyz"]
    if any(x.shape != planes[0].shape or x.ndim != 2 or x.dtype != np.float32 for x in planes):
        raise ValueError("Expected aligned native float32 coordinates")
    xyz = np.stack(planes, axis=-1)
    valid = np.isfinite(xyz).all(-1) & np.any(xyz != -1.0, axis=-1)
    if (path / "mask.png").exists():
        raise ValueError("Supply one unambiguous tifxyz input with TIFF mask or -1 sentinel")
    if (path / "mask.tif").is_file():
        im = tifffile.imread(path / "mask.tif")
        if im.ndim == 3:
            im = im[..., 0]
        if im.shape != valid.shape:
            raise ValueError("Mask shape mismatch")
        valid &= im >= 255
    return xyz, valid


def grid_areas(xyz, valid, maxedge=60.0):
    """Sum both triangulations and halve it. A missing corner removes a quad."""
    if (
        xyz.shape != valid.shape + (3,)
        or valid.ndim != 2
        or valid.dtype != bool
        or min(valid.shape) < 2
    ):
        raise ValueError("Need a rectangular XYZ surface")
    ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    area = np.zeros_like(ok, dtype=np.float64)
    start = 0

    def cross_norm(a, b, c):
        return np.linalg.norm(np.cross(b - a, c - a), axis=-1)

    while start < len(ok):
        end = min(len(ok), start + max(1, 100000 // ok.shape[1]))
        x = xyz[start : end + 1].astype(np.float64)
        x[~valid[start : end + 1]] = 0.0
        a, b, c, d = x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:]
        for p, q in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
            ok[start:end] &= np.linalg.norm(p - q, axis=-1) <= maxedge
        first = (cross_norm(a, b, c) + cross_norm(b, d, c)) * 0.5
        second = (cross_norm(a, b, d) + cross_norm(a, d, c)) * 0.5
        area[start:end] = (first + second) * 0.5
        start = end
    area[~ok] = 0.0
    if not np.isfinite(area).all() or not area.any():
        raise ValueError("No measurable quads")
    return area, ok


def from_arrays(xyz, valid):
    area, ok = grid_areas(xyz, valid)
    comp, n = ndi.label(ok, structure=np.ones((3, 3), int))
    mass = np.bincount(comp.ravel(), weights=area.ravel(), minlength=n + 1)
    rank = np.argsort(-mass, kind="stable")
    rank = rank[mass[rank] > 0]
    size = int(np.searchsorted(np.cumsum(mass[rank]), np.sum(mass[rank]) * 0.999)) + 1
    return Surface(xyz, valid, area, ok, comp, mass, rank[:size])


def read(path, trace=None):
    if trace is not None:
        folder_check(path, Path(trace) / "provenance.json")
    return from_arrays(*load_planes(path))


def unique_pairs(grid, v1, u1, v2, u2):
    n, w = grid.ok.shape
    v1, u1, v2, u2 = [np.asarray(x) for x in (v1, u1, v2, u2)]
    for x, y in ((v1, u1), (v2, u2)):
        if (
            x.ndim != 1
            or x.shape != y.shape
            or x.shape != v1.shape
            or x.dtype.kind not in "iu"
            or y.dtype.kind not in "iu"
            or (x < 0).any()
            or (x >= n).any()
            or (y < 0).any()
            or (y >= w).any()
            or not grid.ok[x, y].all()
        ):
            raise ValueError("Contact refers to an invalid quad or array")
    if np.any(
        (np.abs(v1.astype(np.int64) - v2.astype(np.int64)) <= 1)
        & (np.abs(u1.astype(np.int64) - u2.astype(np.int64)) <= 1)
    ):
        raise ValueError("Adjacent quads are outside the benchmark")
    x = v1.astype(np.int64) * w + u1
    y = v2.astype(np.int64) * w + u2
    size = grid.ok.size
    if size > 3000000000:
        raise ValueError("Grid too large")
    key = np.unique(np.minimum(x, y) * size + np.maximum(x, y))
    return np.column_stack(np.divmod(key, size))


def conflicts(trace, grid):
    """A public contact record is an input. Never load a solution mask here."""
    root = Path(trace)
    header = json.loads((root / "witness.json").read_text("utf8"))
    if header["census_parameters"] != dict(
        cell=40.0, maxedge=60.0, touch_tolerance=0.001, exclude=1
    ):
        raise ValueError("Unexpected census parameters")
    if header["n_contacts_total"] == 0:
        if header["payload"] is not None:
            raise ValueError("Unexpected payload for empty conflicts")
        return np.empty((0, 2), np.int64)
    file = root / "witness.npz"
    if hashlib.sha256(file.read_bytes()).hexdigest() != header["payload"]["sha256"]:
        raise ValueError("Contact checksum mismatch")
    with np.load(file, allow_pickle=False) as f:
        if len(f["v1"]) != header["n_contacts_total"]:
            raise ValueError("Incomplete contact data")
        return unique_pairs(grid, *(f[k] for k in ("v1", "u1", "v2", "u2")))


def retained(grid, cut):
    if cut.dtype != bool or cut.shape != grid.valid.shape or np.any(cut & ~grid.valid):
        raise ValueError("Invalid cut mask")
    return grid.ok & ~(cut[:-1, :-1] | cut[1:, :-1] | cut[:-1, 1:] | cut[1:, 1:])


def describe(grid, cut, pairs):
    ok = retained(grid, cut)
    bad = int(ok.ravel()[pairs].all(1).sum())
    cc, count = ndi.label(ok, structure=np.ones((3, 3), int))
    labels = cc[ok]
    weight = grid.area[ok]
    parents = np.zeros(count + 1, int)
    parents[labels] = grid.labels[ok]
    sizes = np.bincount(labels, weights=weight, minlength=count + 1)
    best = np.zeros_like(grid.total)
    np.maximum.at(best, parents, sizes)
    rates = best[grid.core] / grid.total[grid.core]
    return dict(
        quads=int(ok.sum()),
        unresolved_pairs=bad,
        retained=float(weight.sum() / grid.area.sum()),
        removed_vertices=int(cut.sum()),
        components=int((sizes > 0).sum()),
        largest_retained=float(best.sum() / grid.area.sum()),
        min_core=float(rates.min()),
        core_failed=int((rates < 0.9).sum()),
        core_pass=bool(rates.min() >= 0.9),
        core_components=int(len(rates)),
    )
