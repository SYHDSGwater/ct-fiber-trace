"""Bounds for edge occupancy under an explicit partial-matching model.

This is a combinatorial calculation conditional on edge weights. It gives
no statistical guarantee about the correctness of the image evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


@dataclass
class Bounds:
    low: np.ndarray
    high: np.ndarray

    def select(self, threshold):
        if not 0.5 < threshold <= 1:
            raise ValueError("Use a threshold above 0.5 for exclusive proposals")
        i, j = np.nonzero(self.low >= threshold)
        if len(np.unique(i)) != len(i) or len(np.unique(j)) != len(j):
            raise RuntimeError("Overlapping edges exceeded the threshold")
        result = np.full(len(self.low), -1, int)
        result[i] = j
        return result


def exclusive(weights, depth=4, fanout=5, floor=1.e-4):
    """Bound each edge's mass over *all* partial injective assignments.

    Unused tips cost a factor of one. A matching has unnormalized mass
    equal to the product of its edge weights. Small branches and branches
    beyond the work budget are enclosed using [0,1], never set to zero.
    """
    w = np.asarray(weights, dtype=np.float64)
    if (w.ndim != 2 or not np.isfinite(w).all() or (w < 0).any()
            or (w > 1.e12).any()):
        raise ValueError("Expected finite nonnegative 2D weights <= 1.e12")
    if (not isinstance(depth, int) or not 0 <= depth <= 8 or
            not isinstance(fanout, int) or fanout <= 0 or not 0 <= floor <= 1):
        raise ValueError("Invalid recursion controls")
    n, m = w.shape
    if w.size == 0:
        return Bounds(w.copy(), w.copy())
    # Node indices 0..n-1 and n..n+m-1. Cache a sorted adjacency per tip.
    adjacency = []
    for matrix, offset in ((w, n), (w.T, 0)):
        for row in matrix:
            indices = np.flatnonzero(row > 0)
            order = indices[np.argsort(-row[indices], kind="stable")]
            adjacency.append([(int(i)+offset, float(row[i])) for i in order])

    @lru_cache(maxsize=65536)
    def free(v, gone, remaining):
        if remaining == 0:
            return 0., 1.
        # Removing v before asking about its neighbors is essential on cycles.
        deleted = gone | {v}
        lower, upper = [], []
        active = 0
        for u, weight in adjacency[v]:
            if u in gone:
                continue
            if active < fanout and weight >= floor:
                sublo, subhi = free(u, deleted, remaining-1)
                lower.append(weight * sublo)
                upper.append(weight * subhi)
                active += 1
            else:
                upper.append(weight)
        return 1./(1.+math.fsum(upper)), 1./(1.+math.fsum(lower))

    def directed(shape, start, offset):
        low = np.zeros(shape, float)
        high = np.zeros(shape, float)
        for a in range(shape[0]):
            v = a + start
            blocked = frozenset([v])
            terms = []
            for index, (u, weight) in enumerate(adjacency[v]):
                if index < fanout and weight >= floor:
                    lo, hi = free(u, blocked, depth)
                else:
                    lo, hi = 0., 1.
                terms.append((u-offset, weight*lo, weight*hi))
            # Sum the competing terms separately for the largest values to
            # avoid losing small competitors when the current edge is strong.
            sumlo = math.fsum(lo for _, lo, hi in terms)
            sumhi = math.fsum(hi for _, lo, hi in terms)
            for i, (b, lo, hi) in enumerate(terms):
                otherslo = (sumlo-lo if lo < sumlo*0.5 else
                            math.fsum(y[1] for j, y in enumerate(terms) if j != i))
                othershi = (sumhi-hi if hi < sumhi*0.5 else
                            math.fsum(y[2] for j, y in enumerate(terms) if j != i))
                low[a, b] = lo / (1. + lo + othershi)
                high[a, b] = hi / (1. + hi + otherslo)
        return low, high

    a, b = directed(w.shape, 0, n)
    c, d = directed(w.T.shape, n, 0)
    free.cache_clear()
    low = np.maximum(a, c.T)
    high = np.minimum(b, d.T)
    if np.any(low > high+1.e-11):
        raise ArithmeticError("Inconsistent occupancy bounds")
    return Bounds(low, np.maximum(high, low))
