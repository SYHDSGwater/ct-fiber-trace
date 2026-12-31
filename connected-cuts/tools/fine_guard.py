"""Extend a resampled strip at previously empty sites only.

Start with a verified raster and a second solve with the same decimated input.
Every accepted new quad must be locally well conditioned, agree in orientation
with its neighbors and attach to an existing piece. Existing samples are never
replaced, including at small numerical discrepancies. See MARGIN.md.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from depth_cut import census
from extend_input import vertices
from grid import from_arrays
from scale_check import _metrics, RATIOS
from strip_cost import cells, CROSS

FULL = np.ones((3, 3), bool)


def close_sites(x, valid, added, scale):
    """Check the added sites against even non-face vertices on this raster."""
    reject = np.zeros_like(valid)
    ids = np.flatnonzero(added)
    keep = np.flatnonzero(valid)
    xyz = x.reshape(-1, 3)
    tree = cKDTree(xyz[keep])
    width = valid.shape[1]
    for start in range(0, len(ids), 256):
        here = ids[start : start + 256]
        near = tree.query_ball_point(xyz[here], 0.70 / scale, return_sorted=False)
        i = np.repeat(here, np.array([len(row) for row in near]))
        j = keep[np.concatenate(near).astype(np.int64)]
        far = (np.abs(i % width - j % width) > 3) | (np.abs(i // width - j // width) > 3)
        reject.flat[i[far]] = True
    return reject


def bad_bends(x, whole, new):
    """Reject a new cell when an edge neighbor bends by more than 60 degrees."""

    def normal(y, z):
        a = x[y, z].astype(float)
        b = x[y, z + 1].astype(float)
        c = x[y + 1, z].astype(float)
        d = x[y + 1, z + 1].astype(float)
        return np.cross(d - a, c - b)

    i, j = np.nonzero(new)
    base = normal(i, j)
    rejected = np.zeros_like(new)
    for r, c in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        y, z = i + r, j + c
        safe = (y >= 0) & (y < whole.shape[0]) & (z >= 0) & (z < whole.shape[1])
        idx = np.flatnonzero(safe)
        idx = idx[whole[y[idx], z[idx]]]
        u, v = base[idx], normal(y[idx], z[idx])
        m = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        bad = (m <= 0) | (np.sum(u * v, axis=1) < 0.5 * m)
        rejected[i[idx[bad]], j[idx[bad]]] = True
    return rejected


def detached(inc, parent, structure):
    child, n = ndi.label(inc, structure)
    if not n:
        return inc.copy()
    smallest = np.full(n + 1, np.iinfo(np.int32).max, dtype=np.int32)
    largest = np.zeros(n + 1, dtype=np.int32)
    i, j = np.nonzero(inc)
    key = child[i, j]
    for dy, dx in np.argwhere(structure) - 1:
        if not (dy or dx):
            continue
        y, x = i + dy, j + dx
        valid = (y >= 0) & (x >= 0) & (y < inc.shape[0]) & (x < inc.shape[1])
        t = key[valid]
        link = parent[y[valid], x[valid]]
        ok = link != 0
        np.minimum.at(smallest, t[ok], link[ok])
        np.maximum.at(largest, t[ok], link[ok])
    fail = smallest != largest
    fail[0] = False
    return fail[child]


def attachments(base, proposed, eligible):
    """Require each connected addition to touch exactly one original component."""
    added = proposed.copy()
    label = ndi.label(base.ok, CROSS)[0]
    rounds = 0
    while added.any():
        inc = cells(base.valid | added) & eligible & ~base.ok
        detached4 = detached(inc, label, CROSS)
        detached8 = detached(inc, base.labels, FULL)
        allow = vertices(inc) & ~vertices(detached4 | detached8)
        if not (added & ~allow).any():
            break
        added &= allow
        rounds += 1
        if rounds >= 64:
            # An incomplete local solve cannot authorize a partial result.
            added.fill(False)
            break
    return added, rounds


def same_components(original, after):
    if np.any(original & ~after):
        raise AssertionError("Original cells disappeared")
    result = []
    for stencil in (CROSS, FULL):
        old, n = ndi.label(original, stencil)
        current, k = ndi.label(after, stencil)
        if n != k:
            raise ArithmeticError("Component count changed")
        a = old[original]
        b = current[original]
        parent = np.zeros(k + 1, np.int32)
        parent[b] = a
        if not np.array_equal(parent[b], a) or len(np.unique(parent)) != n + 1:
            raise ArithmeticError("Original components merged")
        result.append(n)
    return result


def guarded(base, index, points, scale, kernel, workers=2, ratio=1.25):
    if ratio not in RATIOS:
        raise ValueError("Unknown scale limit")
    if len(scale) != 2 or not np.isfinite(scale).all() or scale[0] <= 0 or scale[0] != scale[1]:
        raise ValueError("Equal positive raster scales are required")
    factor = float(scale[0])
    if (
        index.ndim != 1
        or index.dtype.kind not in "iu"
        or points.dtype != np.float32
        or points.shape != (len(index), 3)
        or not np.isfinite(points).all()
        or np.any(index < 0)
        or np.any(index >= base.valid.size)
        or np.any(base.valid.ravel()[index])
        or (len(index) > 1 and np.any(index[1:] <= index[:-1]))
    ):
        raise ValueError("Need unique row-major offers at empty grid sites")
    suggested = np.zeros_like(base.valid)
    usable = (points[:, :2] >= 0.0).all(1) & (points[:, 2] > 0.0)
    suggested.flat[index[usable]] = True
    x = base.xyz.copy()
    x[~base.valid] = -1.0
    x.reshape(-1, 3)[index[usable]] = points[usable]
    valid = base.valid | suggested
    candidates = from_arrays(x, valid)
    full = cells(valid)
    added = full & ~cells(base.valid)
    good = added & candidates.ok
    worst, normal = _metrics(x, candidates.ok, factor, factor)
    badscale = good & (~normal | (worst > ratio))
    bent = bad_bends(x, candidates.ok, good)
    long = added & ~candidates.ok
    # Overlap between these counts is intentional.
    remove = long | bent | badscale
    variable = suggested & ~vertices(remove) & vertices(good)
    close = close_sites(x, valid, variable, factor) if variable.any() else np.zeros_like(variable)
    variable &= ~close
    incident = 0
    if variable.any():
        trial = from_arrays(x, base.valid | variable)
        union, _, _, _ = census(trial, kernel, workers)
        old = base.ok.ravel()[union]
        if old.all(1).any():
            raise ValueError("Original raster needs a strict post-check")
        reject = np.zeros_like(base.ok)
        reject.flat[union[~old]] = True
        variable &= ~vertices(reject)
        incident = len(union)
        del trial
    stable, rounds = attachments(base, variable, candidates.ok)
    final = base.valid | stable
    ok = cells(final) & candidates.ok
    fresh = ok & ~base.ok
    if (
        (cells(final) & ~cells(base.valid) & ~candidates.ok).any()
        or (fresh & remove).any()
        or (stable & ~vertices(fresh)).any()
    ):
        raise ArithmeticError("Unsupported extension")
    info = dict(
        offered=len(index),
        invalid=int((~usable).sum()),
        new_complete=int(added.sum()),
        scale_limit=ratio,
        too_long=int(long.sum()),
        bent=int(bent.sum()),
        local_scale_or_normal=int(badscale.sum()),
        nonlocal_close_vertices=int(close.sum()),
        trial_pairs=incident,
        attachment_rounds=rounds,
        topology_pruned=int((variable & ~stable).sum()),
        surviving_vertices=int(stable.sum()),
        new_quads=int(fresh.sum()),
        new_area=float(candidates.area[fresh].sum()),
        additions_by_ratio={str(v): int((fresh & (worst <= v) & normal).sum()) for v in RATIOS},
        worst_scale=float(worst[fresh].max()) if fresh.any() else None,
        original_quads=int(base.ok.sum()),
        original_area=float(base.area.sum()),
    )
    info["component_counts"] = same_components(base.ok, ok)
    x[~final] = -1.0
    return x, final, info
