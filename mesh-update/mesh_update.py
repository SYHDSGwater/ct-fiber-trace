"""Apply an aligned surface edit locally, with exact locks on inspected sites.

All input and output vertices are float32 in a common working coordinate
system.  The reference grid and the proposal share the same valid vertices,
connectivity and identity.  This module does not register different meshes.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from gaps import crossing, leaf_contacts
from gaps.surface_views import faces

DEG = 60.0
LOW, HIGH = 0.25, 4.0
EPS_FACE = 1.0e-7
FEATHER = 8
ROUNDS = 12


@dataclass
class Applied:
    points: np.ndarray
    weight: np.ndarray
    reasons: np.ndarray
    report: dict


@dataclass
class Flags:
    intersect: set[tuple[int, int]]
    close: set[tuple[int, int]]
    small: np.ndarray
    tilt: np.ndarray
    scale: np.ndarray
    stats: dict


def check_inputs(a, b, valid, lock, step):
    if (
        a.shape != b.shape
        or a.ndim != 3
        or a.shape[2] != 3
        or min(a.shape[:2]) < 2
        or valid.shape != a.shape[:2]
        or lock.shape != valid.shape
        or valid.dtype != bool
        or lock.dtype != bool
        or a.dtype != np.float32
        or b.dtype != np.float32
        or not valid.any()
        or np.any(lock & ~valid)
        or not 0.0 < step <= 100.0
    ):
        raise ValueError(
            "Need aligned float32 grids, matching boolean masks and a positive step <=100"
        )
    for grid in (a, b):
        if (
            not np.isfinite(grid).all()
            or np.any(grid[valid] < 0.0)
            or not np.all(grid[~valid] == -1.0)
        ):
            raise ValueError("Invalid support, nonfinite coordinate or negative position")
    if not crossing.COMPILED and valid.sum() > 25000:
        raise RuntimeError("Install numba for large meshes")


def _vectors(pts, tri):
    x = pts.reshape(-1, 3)[tri].astype(np.float64)
    return np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])


def _angle_and_scale(base, current, tri):
    bound = float(np.cos(np.deg2rad(DEG)))
    small, tilt, scale = [np.zeros(len(tri), bool) for _ in range(3)]
    count90 = 0
    lowest, highest, mincos = 1e99, 0.0, 1.0
    for i in range(0, len(tri), 100000):
        where = slice(i, i + 100000)
        v = _vectors(base, tri[where])
        w = _vectors(current, tri[where])
        p = np.linalg.norm(v, axis=1)
        r = np.linalg.norm(w, axis=1)
        if np.any(p < EPS_FACE):
            raise ValueError("Degenerate base triangle. Repair the base separately.")
        c = np.clip(np.einsum("ij,ij->i", v, w) / (p * np.maximum(1e-100, r)), -1.0, 1.0)
        ratio = r / p
        small[where] = r < EPS_FACE
        tilt[where] = c < bound
        scale[where] = (ratio < LOW) | (ratio > HIGH)
        count90 += int(np.count_nonzero(c <= 0.0))
        mincos = min(mincos, float(c.min()))
        lowest = min(lowest, float(ratio.min()))
        highest = max(highest, float(ratio.max()))
    return (
        small,
        tilt,
        scale,
        dict(
            triangles=len(tri),
            normal_ge90=count90,
            normal_above_limit=int(tilt.sum()),
            largest_angle_deg=float(np.degrees(np.arccos(mincos))),
            area_ratio_min=lowest,
            area_ratio_max=highest,
            outside_area_limit=int(scale.sum()),
            degenerate=int(small.sum()),
        ),
    )


def _proximity(points, valid, step, *, cap=16000000):
    """Spatial neighbors on distant parts of the grid. Bound crowded-query memory."""
    ids = np.flatnonzero(valid)
    x = points[valid].astype(np.float64)
    tree = cKDTree(x)
    radius = 0.70 * step
    # count_neighbors includes self and both directions.
    estimated = (int(tree.count_neighbors(tree, radius)) - len(x)) // 2
    if estimated > cap:
        raise ValueError("Too many proximity pairs. Reduce the input window or check grid scale.")
    pairs = ids[tree.query_pairs(radius, output_type="ndarray")]
    i, j = np.unravel_index(pairs, valid.shape)
    mask = np.maximum(abs(i[:, 0] - i[:, 1]), abs(j[:, 0] - j[:, 1])) > 3
    return {tuple(t) for t in pairs[mask].tolist()}


def _intersections(points, tri, tile=5, cap=60000000):
    """Same test and indexing as leaf_contacts, omitting empty tiles for sparse surfaces."""
    xyz = np.ascontiguousarray(points.reshape(-1, 3)[tri], float)
    lo, hi = xyz.min(1), xyz.max(1)
    edges = np.ascontiguousarray(np.roll(xyz, -1, axis=1) - xyz)
    n = np.cross(edges[:, 0], edges[:, 1])
    i, j = np.divmod(tri[:, 0], points.shape[1])
    stride = (points.shape[1] - 2) // tile + 1
    group = (i // tile) * stride + j // tile
    rows = np.argsort(group, kind="stable")
    start = np.r_[0, np.flatnonzero(np.diff(group[rows])) + 1, len(rows)].astype(np.int64)
    low = np.minimum.reduceat(lo[rows], start[:-1], axis=0)
    high = np.maximum.reduceat(hi[rows], start[:-1], axis=0)
    axis = int(np.argmax(np.ptp(low, axis=0) / np.maximum((high - low).mean(0), 0.01)))
    order = np.argsort(low[:, axis], kind="stable")
    hits, tested = leaf_contacts.pairs(
        order, axis, start, rows, low, high, tri, lo, hi, xyz, n, edges, cap
    )
    return set(hits), int(tested)


def inspect(base, current, valid, step, tri):
    small, tilt, scale, stats = _angle_and_scale(base, current, tri)
    near = _proximity(current, valid, step)
    hits, tested = _intersections(current, tri)
    stats.update(nonlocal_close=len(near), intersections=len(hits), candidate_pairs=tested)
    return Flags(hits, near, small, tilt, scale, stats)


def intervene(base, proposal, reasons, valid):
    """Exactly preserve accepted inputs and the untouched portion of the proposal."""
    fixed = (reasons != 0) & valid
    if not np.any(fixed):
        return proposal.copy(), valid.astype(np.float32)
    dist = distance_transform_edt(~fixed)
    t = np.clip(dist / FEATHER, 0, 1)
    alpha = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    alpha[~valid] = 0.0
    out = proposal.copy()
    out[fixed] = base[fixed]
    mix = (alpha > 0.0) & (alpha < 1.0) & valid
    out[mix] = (
        base[mix].astype(float) + (proposal[mix].astype(float) - base[mix]) * alpha[mix, None]
    )
    return out, alpha


def _mark(reasons, ids, bit):
    if len(ids):
        reasons.ravel()[np.asarray(ids).reshape(-1)] |= bit


BITS = {
    "operator": 1,
    "old_intersection": 2,
    "new_intersection": 4,
    "new_close": 8,
    "normal": 16,
    "area": 32,
    "degenerate": 64,
    "fallback": 128,
}


def _summarize(status, old):
    return dict(
        **status.stats,
        added_intersections=len(status.intersect - old.intersect),
        removed_intersections=len(old.intersect - status.intersect),
        added_close=len(status.close - old.close),
        removed_close=len(old.close - status.close),
    )


def _issues(reasons, tri, status, old):
    for a, b in status.intersect - old.intersect:
        _mark(reasons, tri[[a, b]], BITS["new_intersection"])
    if status.close - old.close:
        _mark(reasons, list(status.close - old.close), BITS["new_close"])
    for bad, name in (
        (status.tilt, "normal"),
        (status.scale, "area"),
        (status.small, "degenerate"),
    ):
        _mark(reasons, tri[bad], BITS[name])


def _clean(status, old):
    return (
        not (status.intersect - old.intersect)
        and not (status.close - old.close)
        and not np.any(status.tilt | status.scale | status.small)
    )


def apply(base, proposal, valid, step, lock=None):
    """Construct a new grid. Never mutate the original or the proposal."""
    start = time.perf_counter()
    a, b, v = map(np.asarray, (base, proposal, valid))
    lock = np.zeros_like(v) if lock is None else np.asarray(lock)
    check_inputs(a, b, v, lock, step)
    tri = np.ascontiguousarray(faces(v), np.int64)
    if not len(tri):
        raise ValueError("No valid triangles")
    old = inspect(a, a, v, step, tri)
    raw = inspect(a, b, v, step, tri)
    reasons = np.zeros(v.shape, dtype=np.uint8)
    reasons[lock] = BITS["operator"]
    for i, j in old.intersect:
        _mark(reasons, tri[[i, j]], BITS["old_intersection"])
    _issues(reasons, tri, raw, old)
    rounds = []
    output, weight = b.copy(), v.astype(np.float32)
    current = raw
    fallback = False
    if np.any(reasons):
        for _ in range(ROUNDS):
            output, weight = intervene(a, b, reasons, v)
            current = inspect(a, output, v, step, tri)
            rounds.append(dict(fixed=int(np.count_nonzero(reasons)), **_summarize(current, old)))
            if _clean(current, old):
                break
            before = int(np.count_nonzero(reasons))
            _issues(reasons, tri, current, old)
            if int(np.count_nonzero(reasons)) == before:
                break
        if not _clean(current, old):
            fallback = True
            reasons[v] |= BITS["fallback"]
            output, weight, current = a.copy(), np.zeros_like(weight), old
    if not _clean(current, old):
        raise ArithmeticError("Output did not pass geometry checks")
    exact = (weight == 0) & v
    untouched = (weight == 1) & v
    retained = np.all(output == b, axis=2) & v
    if (
        not np.array_equal(output[exact], a[exact])
        or not np.array_equal(output[lock], a[lock])
        or not np.array_equal(output[untouched], b[untouched])
        or not np.isfinite(output).all()
    ):
        raise ArithmeticError("Lock or precision failure")

    def shift(p):
        return np.linalg.norm(p[v].astype(float) - a[v], axis=1)

    proposed = shift(b)
    changed = proposed > 0.0
    applied = shift(output)
    report = dict(
        format_version=1,
        policy=dict(
            normal_degrees=DEG,
            max_area=HIGH,
            min_area=LOW,
            feather_samples=FEATHER,
            max_rounds=ROUNDS,
            near_in_grid_steps=0.7,
            ignore_within_chebyshev=3,
        ),
        baseline=old.stats,
        proposal=_summarize(raw, old),
        output=_summarize(current, old),
        rounds=rounds,
        fallback_to_original=fallback,
        shape=list(v.shape),
        sites=int(v.sum()),
        valid_mask_preserved=True,
        new_surface_requires_inspection=True,
        reasons={s: int(np.count_nonzero(reasons & k)) for s, k in BITS.items()},
        locked_sites=int(np.sum(exact)),
        operator_sites=int(lock.sum()),
        blended_sites=int(np.sum(v & ~exact & ~untouched)),
        proposal_exact=int(retained.sum()),
        proposal_exact_fraction=float(retained.sum() / v.sum()),
        requested_moves=int(changed.sum()),
        applied_moves=int((applied > 0.0).sum()),
        requested_moves_exact=int(retained[v][changed].sum()),
        proposed_mean_shift=float(proposed.mean()),
        actual_mean_shift=float(applied.mean()),
        retained_shift_fraction=float(applied.sum() / proposed.sum()) if np.any(changed) else None,
        max_shift=float(applied.max()),
        elapsed_sec=time.perf_counter() - start,
    )
    return Applied(output, weight, reasons, report)
