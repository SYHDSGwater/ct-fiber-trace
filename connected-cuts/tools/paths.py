"""Protect routes through original quads sharing edges, with optional clearance."""

from __future__ import annotations
import hashlib
import time

import numpy as np
from scipy import ndimage as ndi
from skimage.graph import route_through_array

from grid import describe, retained
from cover import build, priced, weight
from component_cut import choose_key
from swap import improve

CROSS = ndi.generate_binary_structure(2, 1)


def by_parent(grid, mask):
    label, n = ndi.label(mask, structure=CROSS)
    sizes = np.bincount(label[mask], weights=grid.area[mask], minlength=n + 1)
    parent = np.zeros(n + 1, int)
    parent[label[mask]] = grid.labels[mask]
    largest = np.zeros_like(grid.total)
    np.maximum.at(largest, parent, sizes)
    return label, sizes, parent, largest


def edge_metrics(grid, after):
    *_, main = by_parent(grid, after)
    inside = ndi.binary_erosion(after, CROSS, border_value=0)
    *_, eroded = by_parent(grid, inside)
    return dict(
        edge_largest=float(main.sum() / grid.total.sum()),
        edge_min_core=float(np.min(main[grid.core] / grid.total[grid.core])),
        interior_largest=float(eroded.sum() / grid.total.sum()),
    )


def proposals(grid, mask, split=0.01, n_routes=2):
    """Prefer interior routes, also try plain shortest and low-loss paths.

    Connectivity uses horizontal/vertical adjacency only. Locking a path
    never adds a quad where the input contains a hole.
    """
    ok = retained(grid, mask)
    label, sizes, parent, largest = by_parent(grid, ok)
    ranking = []
    for c in grid.core:
        fragments = np.flatnonzero((parent == c) & (sizes > 0.0))
        if len(fragments) < 2:
            continue
        ranked = fragments[np.argsort(-sizes[fragments], kind="stable")]
        if sizes[ranked[1]] >= split * grid.total[c]:
            ranking.append((-sizes[ranked[1]], int(c), ranked[0], ranked[1]))
    for loss, c, first, second in sorted(ranking)[:n_routes]:
        allowed = grid.labels == c
        anchors = []
        for child in (first, second):
            dist = ndi.distance_transform_edt(label == child)
            anchors.append(np.unravel_index(dist.argmax(), allowed.shape))
        yield c, allowed, anchors, ok


def feasible_routes(grid, pairs, links, user, mask):
    incident = np.zeros_like(grid.ok)
    incident.ravel()[pairs.ravel()] = True
    endpoints = links.vertices[links.covers]
    for c, parent, ends, ok in proposals(grid, mask):
        d = ndi.distance_transform_edt(parent)
        costs = {
            "short": np.ones_like(grid.area),
            "interior": 1.0 + 20.0 / np.maximum(1.0, d) ** 2 + 10.0 * incident,
            "reuse": 1.0 + 10.0 * (~ok) + 0.1 / np.maximum(1.0, d) ** 2,
        }
        for name, weight_map in costs.items():
            try:
                path, _ = route_through_array(
                    np.where(parent, weight_map, np.inf),
                    ends[0],
                    ends[1],
                    fully_connected=False,
                    geometric=True,
                )
            except ValueError:
                continue
            y, x = np.array(path).T
            if not np.all(parent[y, x]) or np.any(np.abs(np.diff(y)) + np.abs(np.diff(x)) != 1):
                raise ArithmeticError("Proposed route does not follow existing edges")
            for width in (0, 1, 2, 4):
                q = np.zeros_like(parent)
                q[y, x] = True
                if width:
                    q = ndi.binary_dilation(q, structure=CROSS, iterations=width) & parent
                lock = user.copy()
                for i in [0, 1]:
                    for j in [0, 1]:
                        lock[i : i + len(q), j : j + q.shape[1]] |= q
                if lock.ravel()[endpoints].all(axis=1).any():
                    break
                yield f"route-{c}-{name}-{width}", lock


def solve(grid, pairs, protect=None, *, slack=0.001):
    """Build alternatives, considering a small explicit area budget.

    Priorities: clear the core gate, avoid large cuts, preserve connected
    pieces under edge adjacency, keep those pieces connected after a one-cell
    erosion. The erosion is a stress test on a grid, not a physical radius.
    """
    if not np.isfinite(slack) or not 0.0 <= slack <= 0.01:
        raise ValueError("Specify retention slack between zero and 0.01")
    start = time.monotonic()
    if protect is None:
        protect = np.zeros_like(grid.valid)
    if protect.dtype != bool or protect.shape != grid.valid.shape or np.any(protect & ~grid.valid):
        raise ValueError("Protection must refer to valid input vertices")
    keep = []
    seen = set()

    def put(name, mask):
        sig = hashlib.sha256(np.packbits(mask)).digest()
        if sig in seen:
            return
        seen.add(sig)
        stat = describe(grid, mask, pairs)
        if np.any(mask & protect) or stat["unresolved_pairs"] or stat["quads"] == 0:
            raise ArithmeticError("Invalid candidate")
        keep.append(
            (
                dict(method=name, **stat, **edge_metrics(grid, retained(grid, mask))),
                np.packbits(mask),
            )
        )

    if not len(pairs):
        put("unchanged", np.zeros_like(grid.valid))
    else:
        links = build(grid, pairs)

        def optimize(price, lock, name):
            m = priced(grid, links, price, lock=lock)
            put(name, m)
            put(name + "-swap", improve(grid, links, m, lock, price))
            return m

        optimize(grid.area, protect, "area")
        if not keep[0][0]["core_pass"] or keep[0][0]["edge_min_core"] < 0.9:
            premium = weight(grid, 0.15)
            m = optimize(premium, protect, "weighted")
            for exponent in (0.35, 0.6, 1.0):
                optimize(weight(grid, exponent), protect, "weight-" + str(exponent))
            for name, locked in feasible_routes(grid, pairs, links, protect, m):
                optimize(premium, locked, name)
    rows = [r for r, m in keep]
    active = [q for q in keep if q[0]["core_pass"]]
    if active:
        best = max(q[0]["retained"] for q in active)
        active = [q for q in active if q[0]["retained"] >= best - slack]
        edge_ok = [q for q in active if q[0]["edge_min_core"] >= 0.9]
        if edge_ok:
            active = edge_ok
        best = max(q[0]["edge_largest"] for q in active)
        active = [q for q in active if q[0]["edge_largest"] >= best - slack]
        row, packed = max(
            active,
            key=lambda q: (
                q[0]["interior_largest"],
                q[0]["edge_largest"],
                q[0]["retained"],
                -q[0]["removed_vertices"],
            ),
        )
    else:
        row, packed = max(keep, key=lambda q: choose_key(q[0]))
    selected = np.unpackbits(packed, count=grid.valid.size).reshape(grid.valid.shape).astype(bool)
    return selected, dict(
        choice=row,
        candidates=rows,
        paired_quads=len(pairs),
        requested_protection=int(protect.sum()),
        elapsed_sec=time.monotonic() - start,
        slack=slack,
    )
