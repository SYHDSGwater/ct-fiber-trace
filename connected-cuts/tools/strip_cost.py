"""Cost of a cut after vertex erosion and 4-connected strip selection."""

from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from numba import njit

from cover import Incidence, index, select
from swap import _substitute

CROSS = ndi.generate_binary_structure(2, 1)


def above(g):
    return g.valid & (g.xyz[..., 2] >= 0) if g.xyz is not None else g.valid


def cleanup(valid, depth=3, largest=True):
    if type(depth) != int or not 0 <= depth <= 24:
        raise ValueError("invalid erosion depth")
    if valid.dtype != bool or valid.ndim != 2:
        raise ValueError("a vertex mask is required")
    a = ndi.binary_erosion(valid, CROSS, iterations=depth) if depth else valid.copy()
    if not a.any():
        return valid.copy(), True
    if largest:
        lab, n = ndi.label(a, CROSS)
        if n > 1:
            size = np.bincount(lab.ravel())
            a = lab == (1 + int(np.argmax(size[1:])))
    return a, False


def cells(v):
    return v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]


def measure(s, cut, depth=3, largest=True):
    a, fallback = cleanup(above(s) & ~cut, depth, largest)
    quads = cells(a)
    eligible = quads & s.ok
    return dict(
        vertices=int(a.sum()),
        quads=int(quads.sum()),
        eligible=int(eligible.sum()),
        fallback=fallback,
        area=float(s.area[eligible].sum()),
        fraction=float(s.area[eligible].sum() / s.total.sum()),
    )


def footprint(depth):
    """All origins of quads a deletion can cost, including the four incident ones."""
    if type(depth) != int or not 0 <= depth <= 8:
        raise ValueError("price erosion in [0,8]")
    return np.array(
        sorted(
            {
                (r + a, c + b)
                for a in (-1, 0)
                for b in (-1, 0)
                for r in range(-depth, depth + 1)
                for c in range(-depth, depth + 1)
                if abs(r) + abs(c) <= depth
            }
        ),
        np.int64,
    )


@njit
def _origins(active, shape, offsets, mask, skip):
    h, w = shape
    out = np.full((len(active), len(offsets)), skip, np.int64)
    for i in range(len(active)):
        p = active[i]
        r = p // (w + 1)
        c = p % (w + 1)
        for j in range(len(offsets)):
            v, u = r + offsets[j, 0], c + offsets[j, 1]
            if v >= 0 and v < h and u >= 0 and u < w and mask[v, u]:
                out[i, j] = v * w + u
    return out


def prepare(s, a, q, depth=3, focus=True):
    """Extend a sparse conflict cover with an exact shared footprint charge.

    Existing fees concern actual quads. Each extra fee concerns one quad that
    survived the original erosion. Multiple cuts can charge it at most once.
    The eventual connected-component choice is measured after each solution.
    """
    before, fallback = cleanup(above(s), depth, focus)
    if fallback:
        return None
    aim = cells(before) & s.ok
    touched = _origins(a.vertices, s.ok.shape, footprint(depth), aim, s.ok.size)
    idx, rev = np.unique(touched.ravel(), return_inverse=True)
    extra = rev.reshape(touched.shape) + len(q)
    touch = np.concatenate((a.touch, extra), axis=1)
    fees = np.zeros(len(q) + len(idx), np.float64)
    p = np.zeros_like(fees, dtype=np.int32)
    for begin, ids in ((0, q), (len(q), idx)):
        n = len(ids) - int(ids[-1] == s.ok.size)
        fees[begin : begin + n] = s.area.ravel()[ids[:n]]
        p[begin : begin + n] = s.labels.ravel()[ids[:n]]
    k = Incidence(a.vertices, touch, a.covers, a.cover_ptr, a.cover_edges, *index(touch, len(fees)))
    return k, fees, p, len(q)


def propose(g, prepared, lam, exponent=0.0, lock=None):
    a, unit, parent, split = prepared
    if not (np.isfinite(lam) and lam >= 0 and np.isfinite(exponent) and 0 <= exponent <= 1):
        raise ValueError("Invalid price")
    if lock is not None and (
        lock.shape != g.valid.shape or lock.dtype != bool or np.any(lock & ~g.valid)
    ):
        raise ValueError("Invalid protection")
    allow = np.ones(len(a.vertices), bool) if lock is None else ~lock.ravel()[a.vertices]
    price = unit.copy()
    if exponent:
        scale = np.ones(len(g.total), float)
        scale[g.core] = (g.total.max() / g.total[g.core]) ** exponent
        price[:split] *= scale[parent[:split]]
    price[split:] *= lam
    seed = select(
        price,
        a.touch,
        a.covers,
        a.cover_ptr,
        a.cover_edges,
        a.price_ptr,
        a.price_ids,
        allow,
        1.0e-7,
    )
    pick = _substitute(seed, allow, a.cover_ptr, a.cover_edges, a.covers, a.touch, price)
    if not pick[a.covers].any(1).all() or (pick & ~allow).any():
        raise ArithmeticError("Bad proposal")
    result = np.zeros_like(g.valid)
    result.ravel()[a.vertices[pick]] = True
    return result
