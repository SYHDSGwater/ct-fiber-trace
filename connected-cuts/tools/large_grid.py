"""File-backed input and sparse conflict selection for very large meshes.

Use the scan support as read. No guessed physical scale. The route proposer
needs full distance transforms, so this mode compares area and swap only,
with additional weighted prices when either connectivity check fails.
"""

from __future__ import annotations
from pathlib import Path
import hashlib
import numpy as np
from numba import njit
from scipy import ndimage as ndi
import tifffile

from grid import Surface, grid_areas, retained, unique_pairs
from cover import Incidence, index, select
from swap import _substitute
from component_cut import choose_key
from fast_census import check_record

CROSS = ndi.generate_binary_structure(2, 1)
FULL = np.ones((3, 3), bool)


def planes(root):
    """Restrict the direct-file fast path to contiguous, unmasked float32 data."""
    root = Path(root)
    if any((root / name).exists() for name in ["mask.png", "mask.tif"]):
        raise ValueError("Direct planar input requires an unmasked grid. Apply masks to XYZ first.")
    p = [tifffile.memmap(root / (k + ".tif"), mode="r") for k in "xyz"]
    if any(
        a.dtype != np.dtype("<f4")
        or not a.flags.c_contiguous
        or a.ndim != 2
        or a.shape != p[0].shape
        for a in p
    ):
        raise ValueError("Expected aligned contiguous little-endian float32 planes")
    if p[0].size > 160000000 or min(p[0].shape) < 2:
        raise ValueError("Unsupported grid dimensions")
    return p


@njit
def collect(labels, area, n):
    total = np.zeros(n + 1, np.float64)
    for j in range(len(labels)):
        for k in range(labels.shape[1]):
            c = labels[j, k]
            if c:
                total[c] += area[j, k]
    return total


@njit
def largest_child(labels, area, parent, n, m):
    mass = np.zeros(n + 1, np.float64)
    src = np.zeros(n + 1, np.int64)
    for i in range(len(labels)):
        for j in range(labels.shape[1]):
            c = labels[i, j]
            if c:
                mass[c] += area[i, j]
                src[c] = parent[i, j]
    best = np.zeros(m, np.float64)
    for i in range(1, n + 1):
        p = src[i]
        best[p] = max(best[p], mass[i])
    return best, np.sum(mass), np.sum(mass > 0.0)


def prepare(p, positive_only=False):
    h, w = p[0].shape
    valid = np.empty((h, w), bool)
    ok = np.zeros((h - 1, w - 1), bool)
    area = np.zeros(ok.shape, np.float64)
    stride = max(1, 750000 // w)
    for a in range(0, h - 1, stride):
        b = min(h - 1, a + stride)
        buf = np.stack([ch[a : b + 1] for ch in p], axis=2)
        v = np.isfinite(buf).all(2) & np.any(buf != -1.0, 2)
        if positive_only:
            v &= buf[..., 2] > 0.0
        valid[a : b + 1] = v
        try:
            weights, whole = grid_areas(buf, v)
        except ValueError as err:
            if str(err) != "No measurable quads":
                raise
            # Retain valid zero-area quads as possible connectivity links.
            # A finite positive dummy quad in a separate strip handles empty chunks.
            pad = np.zeros((len(v) + 3, v.shape[1], 3), np.float32)
            good = np.zeros((len(v) + 3, v.shape[1]), bool)
            pad[: len(v)] = buf
            good[: len(v)] = v
            good[-2:, :2] = True
            pad[-1, :2, 0] = 1.0
            pad[-2:, 1, 1] = 1.0
            weights, whole = grid_areas(pad, good)
        area[a:b] = weights[: b - a]
        ok[a:b] = whole[: b - a]
    labels, n = ndi.label(ok, FULL)
    total = collect(labels, area, n)
    ids = np.argsort(-total, kind="stable")
    ids = ids[total[ids] > 0]
    if not len(ids):
        raise ValueError("No measurable quads")
    cutoff = int(np.searchsorted(total[ids].cumsum(), total[ids].sum() * 0.999)) + 1
    return Surface(None, valid, area, ok, labels, total, ids[:cutoff])


def paired(s, meta, rows, positive_only=False):
    check_record(meta, rows, s.valid.shape)
    if meta["positive" if positive_only else "quads"] != int(s.ok.sum()):
        raise ValueError("Sweep and metric coordinates have different support")
    take = rows[(rows[:, 2] & 256) != 0] if positive_only else rows
    x, y = take[:, :2].astype(np.int64).T
    w = s.ok.shape[1]
    pairs = unique_pairs(s, x // w, x % w, y // w, y % w)
    if len(pairs) != len(take):
        raise ValueError("Duplicate quad pairs")
    return pairs


def sparse(s, pairs):
    h, w = s.valid.shape
    top = pairs + pairs // (w - 1)
    raw = (top[:, :, None] + np.array([0, 1, w, w + 1])).reshape(-1, 8)
    active, ids = np.unique(raw.ravel(), return_inverse=True)
    covers = ids.reshape(-1, 8)
    y, x = np.divmod(active, w)
    r = y[:, None] + np.array([-1, -1, 0, 0])
    c = x[:, None] + np.array([-1, 0, -1, 0])
    dirty = np.where((r >= 0) & (r < h - 1) & (c >= 0) & (c < w - 1), r * (w - 1) + c, s.ok.size)
    quads, touched = np.unique(dirty.ravel(), return_inverse=True)
    touch = touched.reshape(-1, 4)
    ptr = Incidence(active, touch, covers, *index(covers, len(active)), *index(touch, len(quads)))
    return ptr, quads


def metrics(s, cut, pairs):
    keep = retained(s, cut)
    if np.any(keep.ravel()[pairs].all(1)):
        raise ValueError("Uncovered conflict")

    def evaluate(x, structure):
        lab, n = ndi.label(x, structure)
        return largest_child(lab, s.area, s.labels, n, len(s.total))

    best, total, components = evaluate(keep, FULL)
    rates = best[s.core] / s.total[s.core]
    edge, _, _ = evaluate(keep, CROSS)
    inner, _, _ = evaluate(ndi.binary_erosion(keep, CROSS), CROSS)
    return dict(
        quads=int(keep.sum()),
        retained=float(total / s.total.sum()),
        removed_vertices=int(cut.sum()),
        components=int(components),
        largest_retained=float(best.sum() / s.total.sum()),
        min_core=float(rates.min()),
        core_failed=int((rates < 0.90).sum()),
        core_pass=bool(rates.min() >= 0.90),
        core_components=len(rates),
        unresolved_pairs=0,
        edge_largest=float(edge.sum() / s.total.sum()),
        edge_min_core=float((edge[s.core] / s.total[s.core]).min()),
        interior_largest=float(inner.sum() / s.total.sum()),
    )


def solve_sparse(s, pairs, protect=None):
    variants = []
    unique = set()

    def consider(name, m):
        sig = hashlib.sha256(np.packbits(m)).digest()
        if sig in unique:
            return
        unique.add(sig)
        if protect is not None and np.any(m & protect):
            raise ValueError("Lock changed")
        stat = metrics(s, m, pairs)
        if not stat["quads"]:
            raise ValueError("No surviving area")
        variants.append((dict(method=name, **stat), np.packbits(m)))

    if protect is not None and (
        protect.dtype != bool or protect.shape != s.valid.shape or np.any(protect & ~s.valid)
    ):
        raise ValueError("Invalid protection")
    if not len(pairs):
        consider("unchanged", np.zeros_like(s.valid))
    else:
        a, q = sparse(s, pairs)
        supported = q != s.ok.size
        price = np.zeros(len(q), np.float64)
        parent = np.zeros(len(q), np.int32)
        price[supported] = s.area.ravel()[q[supported]]
        parent[supported] = s.labels.ravel()[q[supported]]
        allow = np.ones(len(a.vertices), bool) if protect is None else ~protect.ravel()[a.vertices]
        for exp in (0.0, 0.15, 0.35, 0.6, 1.0):
            factor = np.ones(len(s.total), np.float64)
            factor[s.core] = (s.total.max() / s.total[s.core]) ** exp
            fee = price * factor[parent]
            take = select(
                fee,
                a.touch,
                a.covers,
                a.cover_ptr,
                a.cover_edges,
                a.price_ptr,
                a.price_ids,
                allow,
                1.0e-7,
            )
            alt = _substitute(take, allow, a.cover_ptr, a.cover_edges, a.covers, a.touch, fee)
            cut = np.zeros_like(s.valid)
            cut.ravel()[a.vertices[take]] = True
            consider(f"area-{exp}", cut)
            cut.fill(False)
            cut.ravel()[a.vertices[alt]] = True
            consider(f"swap-{exp}", cut)
            if variants[0][0]["core_pass"] and variants[0][0]["edge_min_core"] >= 0.9:
                break
    passing = [v for v in variants if v[0]["core_pass"]]
    if passing:
        best = max(t[0]["retained"] for t in passing)
        usable = [t for t in passing if t[0]["retained"] >= best - 0.001]
        edge = [t for t in usable if t[0]["edge_min_core"] >= 0.9]
        if edge:
            usable = edge
        ceiling = max(v[0]["edge_largest"] for v in usable)
        eligible = [v for v in usable if v[0]["edge_largest"] >= ceiling - 0.001]
        winner = max(
            eligible,
            key=lambda a: (
                tuple(a[0][k] for k in ("interior_largest", "edge_largest", "retained"))
                + (-a[0]["removed_vertices"],)
            ),
        )
    else:
        winner = max(variants, key=lambda v: choose_key(v[0]))
    answer = np.unpackbits(winner[1], count=s.valid.size).reshape(s.valid.shape).astype(bool)
    return answer, dict(
        choice=winner[0],
        candidates=[v for v, _ in variants],
        paired_quads=len(pairs),
        input_quads=int(s.ok.sum()),
        input_area=float(s.total.sum()),
        core_size=len(s.core),
        mode="sparse prices without path proposals",
    )
