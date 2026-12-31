"""Reconsider adjacent omissions jointly under an explicit search budget.

Only moves covering all released contacts and strictly lowering the shared
footprint cost are accepted. The result still needs a connectivity check.
There is no global optimality guarantee.
"""

from __future__ import annotations
import numpy as np
from numba import njit


@njit
def breadth(active, cptr, edges, ids, touch, support, flip):
    # Related choices either hit a common contact or can affect a common quad.
    n = len(active)
    seen = np.zeros(n, np.bool_)
    owner = np.full(len(support), -1, np.int64)
    following = np.full(touch.size, -1, np.int64)
    w = touch.shape[1]
    for i in range(n):
        for k in range(w):
            q = touch[i, k]
            if support[q] > 0.0:
                following[w * i + k] = owner[q]
                owner[q] = w * i + k
    ordered = np.empty(n, np.int64)
    ptr = np.empty(n + 1, np.int64)
    total = 0
    groups = 0
    queue = np.empty(n, np.int64)
    for j in range(n):
        v = n - 1 - j if flip else j
        if seen[v] or not active[v]:
            continue
        seen[v] = True
        lo = 0
        hi = 1
        queue[0] = v
        ptr[groups] = total
        groups += 1
        while lo < hi:
            x = queue[lo]
            lo += 1
            if active[x]:
                ordered[total] = x
                total += 1
            for k in range(cptr[x], cptr[x + 1]):
                e = ids[k]
                for p in edges[e]:
                    if not seen[p]:
                        seen[p] = True
                        queue[hi] = p
                        hi += 1
            for q in touch[x]:
                pos = owner[q]
                owner[q] = -1
                while pos != -1:
                    p = pos // w
                    if not seen[p]:
                        seen[p] = True
                        queue[hi] = p
                        hi += 1
                    pos = following[pos]
    ptr[groups] = total
    return ordered[:total], ptr[: groups + 1]


@njit
def _adjust(x, k, cover, lost, price, cptr, ids, touch):
    cost = 0.0
    for a in range(cptr[x], cptr[x + 1]):
        cover[ids[a]] += k
    for q in touch[x]:
        if k > 0 and lost[q] == 0:
            cost += price[q]
        lost[q] += k
        if k < 0 and lost[q] == 0:
            cost += price[q]
    return cost


@njit
def _explore(
    pending,
    n_edges,
    bound,
    cover,
    lost,
    allowed,
    price,
    cptr,
    ids,
    edges,
    touch,
    trial,
    winner,
    visited,
    order,
    score,
    stack,
    costs,
    limit,
):
    # Depth-first branch on the next uncovered pair. At most eight possible
    # vertices per branch. Every modified counter is restored before return.
    best = bound
    wins = -1
    depth = 0
    visits = 0
    costs[0] = 0.0
    stack[0] = -1
    while depth >= 0:
        if stack[depth] < 0:
            todo = -1
            choice = 0
            if costs[depth] + 1.0e-8 < best and visits < limit:
                visits += 1
                # Scan for a tight constraint. Favor cheap vertices covering
                # several other uncovered edges when ordering its branches.
                best_count = 9
                tested = 0
                for ii in range(n_edges):
                    e = pending[ii]
                    if cover[e]:
                        continue
                    todo = e
                    count = 0
                    for v in edges[e]:
                        if not allowed[v]:
                            continue
                        marginal = 0.0
                        for q in touch[v]:
                            if not lost[q]:
                                marginal += price[q]
                        if costs[depth] + marginal + 1.0e-8 < best:
                            visited[count] = v
                            count += 1
                    if count < best_count:
                        best_count = count
                        choice = count
                        for k in range(count):
                            order[depth, k] = visited[k]
                    tested += 1
                    if best_count <= 1 or tested >= 4:
                        break
                if todo < 0:
                    best = costs[depth]
                    wins = depth
                    for k in range(wins):
                        winner[k] = trial[k]
            if depth == len(trial):
                choice = 0
            for k in range(choice):
                v = order[depth, k]
                gain = 0
                for a in range(cptr[v], cptr[v + 1]):
                    if not cover[ids[a]]:
                        gain += 1
                fee = 0.0
                for q in touch[v]:
                    if not lost[q]:
                        fee += price[q]
                key = (fee + 1.0e-7) / max(1, gain)
                idx = k
                while idx > 0 and score[depth, idx - 1] < key:
                    order[depth, idx] = order[depth, idx - 1]
                    score[depth, idx] = score[depth, idx - 1]
                    idx -= 1
                order[depth, idx] = v
                score[depth, idx] = key
            stack[depth] = choice
        if stack[depth] > 0 and visits < limit:
            stack[depth] -= 1
            v = order[depth, stack[depth]]
            trial[depth] = v
            costs[depth + 1] = costs[depth] + _adjust(v, 1, cover, lost, price, cptr, ids, touch)
            depth += 1
            stack[depth] = -1
        else:
            depth -= 1
            if depth >= 0:
                _adjust(trial[depth], -1, cover, lost, price, cptr, ids, touch)
    return wins, visits


@njit
def _round(initial, cptr, ids, edges, touch, price, allowed, order, ptr, width, limit, overlap):
    use = initial.copy()
    lost = np.zeros(len(price), np.int64)
    cover = np.zeros(len(edges), np.int64)
    pending = np.empty(len(edges), np.int64)
    for i in range(len(use)):
        if use[i]:
            _adjust(i, 1, cover, lost, price, cptr, ids, touch)
    if (cover <= 0).any():
        raise ValueError("Expected a clean incumbent")
    length = 2 * width + 4
    trial = np.empty(length, np.int64)
    winner = np.empty(length, np.int64)
    candidates = np.empty((length + 1, 8), np.int64)
    idx = np.empty(8, np.int64)
    score = np.empty((length + 1, 8), np.float64)
    stack = np.empty(length + 1, np.int64)
    costs = np.empty(length + 1, np.float64)
    released = np.empty(width, np.int64)
    visits = 0
    accepted = 0
    steps = 0
    truncated = 0
    for k in range(len(ptr) - 1):
        start = ptr[k]
        end = ptr[k + 1]
        if end - start < 2:
            continue
        stride = max(1, width // 2) if overlap else width
        pos = start
        while pos < end:
            u = min(pos + width, end)
            if end - u == 1 and not overlap and u - pos > 2:
                u -= 1
            count = 0
            n = 0
            bound = 0.0
            for xx in range(pos, u):
                i = order[xx]
                if not use[i]:
                    continue
                released[count] = i
                count += 1
                use[i] = False
                bound += _adjust(i, -1, cover, lost, price, cptr, ids, touch)
                for j in range(cptr[i], cptr[i + 1]):
                    e = ids[j]
                    if cover[e] == 0:
                        pending[n] = e
                        n += 1
            wins, calls = _explore(
                pending,
                n,
                bound,
                cover,
                lost,
                allowed,
                price,
                cptr,
                ids,
                edges,
                touch,
                trial,
                winner,
                idx,
                candidates,
                score,
                stack,
                costs,
                limit,
            )
            steps += 1
            visits += calls
            if calls == limit:
                truncated += 1
            if wins >= 0:
                accepted += 1
            for j in range(count if wins < 0 else wins):
                i = released[j] if wins < 0 else winner[j]
                use[i] = True
                _adjust(i, 1, cover, lost, price, cptr, ids, touch)
            if u == end:
                break
            pos = pos + stride if overlap else u
    if (cover <= 0).any() or (use & ~allowed).any():
        raise ArithmeticError("Local exchange broke a requirement")
    return use, steps, accepted, visits, truncated


def loss(pick, links, price):
    hit = np.zeros(len(price), bool)
    hit[links.touch[pick]] = True
    return float(price[hit].sum())


def polish(grid, links, fee, cut, protect=None, schedule=((5, 360, False), (4, 160, True))):
    if cut.shape != grid.valid.shape or cut.dtype != bool:
        raise ValueError("Expected a vertex mask")
    if protect is not None and (protect.shape != grid.valid.shape or protect.dtype != bool):
        raise ValueError("Bad locks")
    if fee.ndim != 1 or not np.isfinite(fee).all() or (fee < 0).any():
        raise ValueError("Need finite nonnegative costs")
    x = links.vertices
    allowed = ~protect.ravel()[x] if protect is not None else np.ones(len(x), bool)
    use = cut.ravel()[x]
    if use.sum() != cut.sum() or (use & ~allowed).any():
        raise ValueError("Cut must be an unlocked conflict cover")
    a = links
    initial = loss(use, a, fee)
    log = []
    for turn, (size, budget, overlap) in enumerate(schedule):
        if not 1 <= size <= 32 or not 1 <= budget <= 1000000:
            raise ValueError("Invalid search schedule")
        sequence, ptr = breadth(
            use, a.cover_ptr, a.covers, a.cover_edges, a.touch, fee, turn % 2 == 1
        )
        use, steps, accepted, calls, bounded = _round(
            use,
            a.cover_ptr,
            a.cover_edges,
            a.covers,
            a.touch,
            fee,
            allowed,
            sequence,
            ptr,
            size,
            budget,
            overlap,
        )
        after = loss(use, a, fee)
        if after > initial + max(1e-7, initial * 1e-12):
            raise ArithmeticError("Cost increased")
        log.append(
            dict(
                groups=len(ptr) - 1,
                examined=steps,
                accepted=accepted,
                visits=calls,
                budget_exhausted=bounded,
                before=initial,
                after=after,
            )
        )
        initial = after
    result = np.zeros_like(cut)
    result.ravel()[x[use]] = True
    if not use[a.covers].any(1).all():
        raise ArithmeticError("New conflict")
    return result, log
