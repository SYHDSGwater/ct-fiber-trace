"""Combine two existing whole-quad cuts on the same parent surface.

Each variable switches one of the differing vertices from the old decision to
the proposal. Directed implications keep a witness for each required crossing.
A maximum closure optimizes an integer surrogate, never the global area gates.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from strip_cost import above, cells, footprint, _origins, CROSS

# Bound the sum of all finite capacities to stay within int32 on all builds.
LIMIT = 500_000_000
HARD = 1_000_000_000


@dataclass
class Closure:
    variables: np.ndarray
    weights: np.ndarray
    raw_end: int
    edges: np.ndarray
    forbidden: np.ndarray


def guards(g, pairs, prior, next_cut, diff):
    """Protect one old or one new witness. A witness is an omitted corner."""
    arcs = []
    frozen = []
    w = g.valid.shape[1]
    for start in range(0, len(pairs), 20000):
        q = pairs[start : start + 20000].astype(np.int64)
        a = (q + q // (w - 1))[:, :, None]
        ids = (a + np.array([0, 1, w, w + 1])).reshape(-1, 8)
        old = prior.ravel()[ids]
        offered = next_cut.ravel()[ids]
        # A common witness never moves. If the prior already left the pair
        # uncovered, this constraint is outside the no-new-exposure guard.
        take = old.any(1) & ~(old & offered).any(1)
        if not take.any():
            continue
        ids = ids[take]
        old = old[take]
        offered = offered[take]
        which = np.arange(len(ids))
        old_id = ids[which, old.argmax(1)]
        ok = offered.any(1)
        if (~ok).any():
            frozen.append(old_id[~ok])
        if ok.any():
            new_id = ids[which, offered.argmax(1)]
            arcs.append(np.column_stack([old_id[ok], new_id[ok]]))
    links = np.concatenate(arcs) if arcs else np.empty((0, 2), dtype=np.int64)
    retain = np.unique(np.concatenate(frozen)) if frozen else np.empty(0, dtype=np.int64)
    x = np.searchsorted(diff, links)
    y = np.searchsorted(diff, retain)
    if not np.array_equal(diff[x], links) or not np.array_equal(diff[y], retain):
        raise ArithmeticError("Implication outside the differing vertices")
    return x, y


def charges(g, active, diff, restore, depth, first):
    """A quad earns a benefit node and/or incurs a loss node.

    With both kinds of changes use half of (all restored - any dropped).
    This is a lower bound on (all restored AND none dropped).
    """
    local = _origins(diff, g.ok.shape, footprint(depth), active, g.ok.size)
    ii, jj = np.nonzero(local < g.ok.size)
    dest = local[ii, jj]
    plus = restore[ii]
    keys, remap = np.unique(2 * dest + (~plus).astype(np.int64), return_inverse=True)
    remap = remap.ravel()
    nodes = first + remap
    edges = np.column_stack((np.where(plus, nodes, ii), np.where(plus, ii, nodes)))
    price = g.area.ravel()[keys // 2].copy()
    if len(keys):
        even = keys % 2 == 0
        price[np.isin(keys, keys ^ 1, assume_unique=True)] *= 0.5
        price[~even] *= -1
    return price, edges


def graph(g, pairs, prior, next_cut):
    diff = np.flatnonzero(prior ^ next_cut)
    restore = prior.ravel()[diff]
    ready, blocked = guards(g, pairs, prior, next_cut, diff)
    common = prior & next_cut
    available = g.ok & cells(~common)
    unit, e1 = charges(g, available, diff, restore, 0, len(diff))
    before = ndi.binary_erosion(above(g) & ~common, CROSS, iterations=3)
    eligible = g.ok & cells(before)
    split = len(diff) + len(unit)
    fees, e2 = charges(g, eligible, diff, restore, 3, split)
    w = np.concatenate((np.zeros(len(diff), np.float64), unit, fees))
    return Closure(diff, w, split, np.concatenate((ready, e1, e2)), blocked)


def maximize(weights, edges, forbidden):
    n = len(weights)
    src = n
    sink = n + 1
    total = float(np.abs(weights).sum())
    if not np.isfinite(total):
        raise ValueError("Invalid closure prices")
    if not total:
        return np.zeros(n, bool), dict(profit=0, upper=0, flow=0, units_per_area=0.0)
    scale = LIMIT / total
    money = np.floor(np.abs(weights) * scale).astype(np.int64)
    if money.sum() >= HARD:
        raise ArithmeticError("Insufficient implication capacity")
    plus = np.flatnonzero((weights > 0) & (money > 0))
    minus = np.flatnonzero((weights < 0) & (money > 0))
    # Coalesce implications before applying the capacity. Multiple conflicts
    # may generate the same arc.
    pairs = np.vstack((edges, np.column_stack((forbidden, np.full_like(forbidden, sink)))))
    size = (n + 2, n + 2)
    raw = csr_matrix((np.ones(len(pairs), np.int32), (pairs[:, 0], pairs[:, 1])), shape=size)
    raw.data.fill(HARD)
    a = np.concatenate((np.full_like(plus, src), minus))
    b = np.concatenate((plus, np.full_like(minus, sink)))
    cost = money[np.concatenate((plus, minus))].astype(np.int32)
    network = raw + csr_matrix((cost, (a, b)), shape=size)
    result = maximum_flow(network, src, sink, method="dinic")
    residual = network - result.flow
    residual.eliminate_zeros()
    if (residual.data < 0).any():
        raise ArithmeticError("Infeasible flow")
    side = np.zeros(n + 2, bool)
    side[breadth_first_order(residual, src, directed=True, return_predecessors=False)] = True
    if side[sink] or np.any(side[edges[:, 0]] & ~side[edges[:, 1]]) or side[forbidden].any():
        raise ArithmeticError("Closure violated a constraint")
    y = side[:n]
    profit = int(money[plus[y[plus]]].sum() - money[minus[y[minus]]].sum())
    upper = int(money[plus].sum())
    if profit != upper - int(result.flow_value) or profit < 0:
        raise ArithmeticError("Flow value differs from the selected cut")
    return y, dict(profit=profit, upper=upper, flow=int(result.flow_value), units_per_area=scale)


def offer(previous, system, ratio):
    if not np.isfinite(ratio) or ratio < 0:
        raise ValueError("Invalid footprint charge")
    w = system.weights.copy()
    w[system.raw_end :] *= ratio
    y, record = maximize(w, system.edges, system.forbidden)
    mask = previous.copy()
    changed = system.variables[y[: len(system.variables)]]
    mask.flat[changed] = ~mask.ravel()[changed]
    record.update(
        variables=len(system.variables), changed=len(changed), footprint_weight=float(ratio)
    )
    return mask, record
