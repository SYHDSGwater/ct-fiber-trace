"""Find what a matched, pure-excision alternative kept and what it omitted."""

from __future__ import annotations
from collections import deque
import numpy as np
from scipy import ndimage as ndi
from paths import by_parent, CROSS


def _area_order(mask, area):
    labels, n = ndi.label(mask, CROSS)
    weight = np.bincount(labels[mask], weights=area[mask], minlength=n + 1)
    order = np.argsort(-weight, kind="stable")
    return labels, [int(k) for k in order if weight[k] > 0]


def route_between(region, left, right):
    """Shortest edge path between the two largest linked control pieces."""
    # Start on a boundary of the left component. The path can only contain
    # quads in the selected connected component of the proposed result.
    origin = left & ndi.binary_dilation(~left, CROSS)
    starts = np.flatnonzero(origin)
    h, w = region.shape
    previous = np.full(region.size, -2, np.int64)
    previous[starts] = -1
    q = deque(int(k) for k in starts)
    free = (region & ~left).ravel()
    target = right.ravel()
    while q:
        pt = q.popleft()
        if target[pt]:
            path = []
            while pt != -1:
                path.append(divmod(int(pt), w))
                pt = previous[pt]
            return list(reversed(path))
        i, j = divmod(pt, w)
        for ok, step in ((j > 0, -1), (j + 1 < w, 1), (i > 0, -w), (i + 1 < h, w)):
            if ok and free[pt + step] and previous[pt + step] == -2:
                previous[pt + step] = pt
                q.append(pt + step)
    return []


def representative(mask, area):
    labels, order = _area_order(mask, area)
    if not order:
        raise ValueError("No changed quads")
    use = labels == order[0]
    depth = ndi.distance_transform_edt(use)
    ii, jj = np.nonzero(depth == depth.max())
    center = np.array(np.nonzero(use)).mean(1)
    j = int(np.argmin((ii - center[0]) ** 2 + (jj - center[1]) ** 2))
    return int(ii[j]), int(jj[j])


def locations(g, masks):
    raw, old, new = masks
    saved = new & ~old
    lost = old & ~new
    left, _, _, v = by_parent(g, old)
    right, _, _, w = by_parent(g, new)
    amount = w[g.core] - v[g.core]
    # Choose the component with the largest absolute edge-connected area gain.
    changed = np.bincount(g.labels[saved], minlength=len(g.total))[g.core] > 0
    if not changed.any():
        raise ValueError("No recovered quad in the core")
    c = int(g.core[np.argmax(np.where(changed, amount, -np.inf))])
    original = g.labels == c
    common_group, order = _area_order(new & original, g.area)
    selection = common_group == order[0]
    fragments, rank = _area_order(old & selection, g.area)
    route = []
    if len(rank) >= 2:
        route = route_between(selection, fragments == rank[0], fragments == rank[1])
    passing = [t for t in route if saved[t]]
    if passing:
        at = passing[len(passing) // 2]
        method = "Middle restored quad on a shortest route"
    else:
        zone = saved & selection
        at = representative(zone if zone.any() else saved & original, g.area)
        method = "Interior of the largest recovered patch"
    other = representative(lost, g.area)
    assert saved[at] and lost[other]
    return dict(
        parent=c,
        input_area=float(g.total[c]),
        before_largest=float(v[c]),
        after_largest=float(w[c]),
        route_nodes=len(route),
        restored_steps=len(passing),
        selected_by=method,
        saved=list(map(int, at)),
        omitted=list(map(int, other)),
    )
