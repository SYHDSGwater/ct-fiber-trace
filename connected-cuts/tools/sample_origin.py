"""Pick a sampling origin for a strip without filling holes or moving positions.

Evaluate visibility of individual triangles under a finite coarse cell support
radius. This computes no UV coordinates. The actual flattened result still needs
independent geometric and coverage checks. See protocol/UV_ORIGIN.md.
"""

from __future__ import annotations
import numpy as np
from numba import njit

STRIDE = 4


@njit
def distances(coarse, first_y, first_x, valid, stride):
    """Zero inside a complete sample cell. Outside, test the closest support."""
    h, w = valid.shape
    state = np.zeros((h, w), np.uint8)
    reach2 = 4 * stride * stride
    for i in range(h):
        cy = (i - first_y) // stride
        for j in range(w):
            if not valid[i, j]:
                continue
            cx = (j - first_x) // stride
            if 0 <= cy < coarse.shape[0] and 0 <= cx < coarse.shape[1] and coarse[cy, cx]:
                state[i, j] = 2
                continue
            found = 0
            for row in range(max(0, cy - 3), min(coarse.shape[0], cy + 3)):
                y = first_y + stride * row
                dy = max(y - i, i - y - stride, 0)
                if dy * dy > reach2:
                    continue
                for col in range(max(0, cx - 3), min(coarse.shape[1], cx + 3)):
                    if not coarse[row, col]:
                        continue
                    x = first_x + stride * col
                    dx = max(x - j, j - x - stride, 0)
                    d2 = dx * dx + dy * dy
                    if d2 <= reach2:
                        found = 1
                    if not d2:
                        found = 2
                        break
                if found == 2:
                    break
            state[i, j] = found
    return state


@njit
def lost(fine, state):
    # The chosen split uses the upper-right to lower-left diagonal.
    miss = 0
    direct = 0
    for i in range(fine.shape[0]):
        for j in range(fine.shape[1]):
            if not fine[i, j]:
                continue
            diag = min(state[i + 1, j], state[i, j + 1])
            a = min(diag, state[i, j])
            b = min(diag, state[i + 1, j + 1])
            miss += int(a == 0) + int(b == 0)
            direct += int(a == 2) + int(b == 2)
    return miss, direct


def quads(v):
    return v[1:, 1:] & v[:-1, 1:] & v[1:, :-1] & v[:-1, :-1]


def offset_score(v, fine, row_pad, col_pad):
    if not (0 <= row_pad < STRIDE and 0 <= col_pad < STRIDE):
        raise ValueError("Padding outside one period")
    y, x = (-row_pad) % STRIDE, (-col_pad) % STRIDE
    selected = quads(v[y::STRIDE, x::STRIDE])
    counts = int(selected.sum())
    if counts == 0:
        return dict(rows=row_pad, cols=col_pad, complete_coarse=0, missing=None)
    state = distances(selected, y, x, v, STRIDE)
    absent, interior = lost(fine, state)
    return dict(
        rows=row_pad,
        cols=col_pad,
        complete_coarse=counts,
        missing=int(absent),
        direct_support=int(interior),
    )


def choose(valid):
    if valid.ndim != 2 or valid.dtype != np.bool_ or min(valid.shape) < 2:
        raise ValueError("A 2D vertex mask is required")
    v = np.ascontiguousarray(valid)
    fine = quads(v)
    n = 2 * int(fine.sum())
    if not n:
        raise ValueError("There are no fine faces")
    rows = [offset_score(v, fine, i, j) for i, j in np.ndindex(STRIDE, STRIDE)]
    usable = [r for r in rows if r["complete_coarse"]]
    if not usable:
        raise ValueError("No four-step sample origin has a complete coarse cell")
    best = min(usable, key=lambda r: (r["missing"], r["rows"] + r["cols"], r["rows"], r["cols"]))
    if best["missing"] >= n:
        raise ValueError("No supported triangles")
    return dict(stride=STRIDE, fine_triangles=n, baseline=rows[0], choice=best, candidates=rows)


def support(v, choice):
    """Return per-triangle predicted lift support on the source grid."""
    fine = quads(v)
    y, x = (-choice["rows"]) % STRIDE, (-choice["cols"]) % STRIDE
    usable = quads(v[y::STRIDE, x::STRIDE])
    present = distances(usable, y, x, v, STRIDE) > 0
    shared = fine & present[1:, :-1] & present[:-1, 1:]
    out = np.stack([shared & present[:-1, :-1], shared & present[1:, 1:]], axis=2)
    if choice["missing"] is not None and 2 * int(fine.sum()) - int(out.sum()) != choice["missing"]:
        raise ArithmeticError("Inconsistent triangle count")
    return out


def changes(v, baseline, choice):
    before = support(v, baseline)
    after = support(v, choice)
    return dict(
        newly_supported=int((~before & after).sum()),
        newly_missing=int((before & ~after).sum()),
        always_supported=int((before & after).sum()),
        never_supported=2 * int(quads(v).sum()) - int((before | after).sum()),
    )


def reader_mask(points, valid):
    """Effective support for unmasked XYZ in the tested strip build."""
    return (
        valid
        & np.isfinite(points).all(2)
        & (points[:, :, :2] >= 0.0).all(2)
        & (points[:, :, 2] > 0.0)
    )


def padded(points, valid, choice):
    """Add prefix sentinels only. Return translated XYZ and validity arrays."""
    i, j = choice["rows"], choice["cols"]
    if type(i) != int or type(j) != int or not (0 <= i < STRIDE and 0 <= j < STRIDE):
        raise ValueError("Invalid offset")
    if points.dtype != np.float32 or points.shape != valid.shape + (3,) or valid.dtype != bool:
        raise ValueError("Expected XYZ float32 with a matching validity mask")
    h, w = valid.shape
    inserted = np.zeros((h + i, w + j), bool)
    inserted[i:, j:] = valid
    out = np.full((h + i, w + j, 3), -1.0, np.float32)
    out[i:, j:][valid] = points[valid]
    if not np.array_equal(points[valid], out[inserted]) or not np.array_equal(
        quads(inserted)[i:, j:], quads(valid)
    ):
        raise ArithmeticError("Padding changed source cells")
    return out, inserted
