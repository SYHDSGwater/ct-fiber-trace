"""Exchange a single removed node without uncovering a protected contact."""

from __future__ import annotations
import numpy as np
from numba import njit


@njit
def _substitute(cut, allow, cptr, eids, edges, touch, price):
    active = cut.copy()
    coverage = np.zeros(len(edges), np.int64)
    lost = np.zeros(len(price), np.int64)
    for i in range(len(cut)):
        if cut[i]:
            for k in range(cptr[i], cptr[i + 1]):
                coverage[eids[k]] += 1
            for q in touch[i]:
                lost[q] += 1
    for turn in range(6):
        change = False
        for kk in range(len(active)):
            i = kk if turn % 2 else len(active) - kk - 1
            if not active[i]:
                continue
            # Only uncovered rows would have to be covered by a replacement.
            force = -1
            for a in range(cptr[i], cptr[i + 1]):
                if coverage[eids[a]] == 1:
                    force = eids[a]
                    break
            original = 0.0
            for q in touch[i]:
                lost[q] -= 1
                if lost[q] == 0:
                    original += price[q]
            pick = -1
            if force != -1:
                pick = i
                best = original
                for j in edges[force]:
                    if active[j] or not allow[j]:
                        continue
                    cost = 0.0
                    for q in touch[j]:
                        if lost[q] == 0:
                            cost += price[q]
                    if cost + 1.0e-9 >= best:
                        continue
                    ok = True
                    for k in range(cptr[i], cptr[i + 1]):
                        event = eids[k]
                        if coverage[event] > 1:
                            continue
                        found = False
                        for h in range(8):
                            if edges[event, h] == j:
                                found = True
                                break
                        if not found:
                            ok = False
                            break
                    if ok:
                        pick = j
                        best = cost
            if i != pick:
                change = True
                active[i] = False
                for k in range(cptr[i], cptr[i + 1]):
                    coverage[eids[k]] -= 1
                if pick >= 0:
                    active[pick] = True
                    for k in range(cptr[pick], cptr[pick + 1]):
                        coverage[eids[k]] += 1
            if pick >= 0:
                for q in touch[pick]:
                    lost[q] += 1
        if not change:
            break
    return active


def improve(grid, links, cut, lock, price):
    r = links.vertices
    eligible = ~lock.ravel()[r]
    selected = _substitute(
        cut.ravel()[r],
        eligible,
        links.cover_ptr,
        links.cover_edges,
        links.covers,
        links.touch,
        np.r_[price.ravel(), 0.0],
    )
    if not selected[links.covers].any(1).all():
        raise ArithmeticError("Swap lost a constraint")
    out = np.zeros_like(cut)
    out.ravel()[r] = selected
    if np.any(out & lock):
        raise ArithmeticError("Affected a locked region")
    return out
