"""Independent cardinality check for a locked, fixed-witness grid.

The producer branches on losing a vertex of an induced forbidden quad.
Here we split on whether a *good cell* is required or forbidden. Check
closure in both directions, connectivity and admissibility from scratch.
"""

import numpy as np
from scipy import ndimage as ndi


def prove_block(rectangles, possible, roots, selected, budget):
    """Rule out any strictly larger collection, keeping the supplied locks."""

    def attach(pool):
        seen = roots & pool
        todo = list(seen)
        while todo:
            y, x = todo.pop()
            for z in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if z in pool and z not in seen:
                    seen.add(z)
                    todo.append(z)
        return seen

    def enable(members):
        return set().union(*(rectangles[t] for t in members))

    def cells(positions):
        return {q for q, required in rectangles.items() if required <= positions}

    if (
        not selected <= possible
        or attach(selected) != selected
        or cells(enable(selected)) != selected
    ):
        raise ValueError("Invalid selected rectangle set")
    target = len(selected) + 1
    todo = [(set(), possible)]
    steps = 0
    while todo:
        must, allowed = todo.pop()
        if len(allowed) < target:
            continue
        steps += 1
        if steps > budget:
            raise RuntimeError("Independent proof exceeded the node limit")
        pool = attach(allowed)
        if len(pool) < target or not must <= pool:
            continue
        low = enable(must)
        forced = cells(low)
        if not forced <= pool:
            continue
        high = enable(pool)
        extra = cells(high) - pool
        if not extra:
            raise ValueError("A larger feasible extension exists")
        denied = min(extra, key=lambda t: (len(rectangles[t] - low), t))
        pivot = min(rectangles[denied] - low)
        spot = min(t for t in pool - forced if pivot in rectangles[t])
        todo.append((forced, pool - {spot}))
        todo.append((forced | {spot}, pool))
    return steps


def audit(previous, full, old_valid, new_valid, selected, errors, limit, budget=500000):
    """Use full raster masks, not the producer's sparse indexing or search trace.

    previous already includes the locked conservative addition. Errors are
    supplied in row-major order on full minus previous. The caller verifies
    that the lock came from the parent's one-voxel rule and geometry guards.
    """
    if (old_valid & ~selected).any() or (selected & ~new_valid).any() or (previous & ~full).any():
        raise ValueError("Missing protected corner or extraneous position")
    active = full & ~previous
    if int(active.sum()) != len(errors):
        raise ValueError("Expected one bound per optional cell")
    eligible = np.zeros_like(active)
    eligible[active] = (errors >= 0) & (errors <= round(limit * 1000000))
    present = selected[:-1, :-1] & selected[1:, :-1] & selected[:-1, 1:] & selected[1:, 1:]
    keep = present & active
    if (keep & ~eligible).any():
        raise ValueError("An activated cell is inadmissible")
    needed = old_valid.copy()
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        needed[i : i + len(active), j : j + active.shape[1]] |= keep
    if not np.array_equal(needed, selected):
        raise ValueError("Loose vertices or missing support")
    adjacent = ndi.binary_dilation(previous, structure=ndi.generate_binary_structure(2, 1))
    labels, count = ndi.label(active, np.ones((3, 3), np.int8))
    groups = [[] for _ in range(count)]
    for y, x in zip(*np.nonzero(active)):
        groups[labels[y, x] - 1].append((int(y), int(x)))
    total = 0
    peak = 0
    wide = 0
    for group in groups:
        required = {}
        for y, x in group:
            p = {(y + r, x + c) for r in (0, 1) for c in (0, 1) if not old_valid[y + r, x + c]}
            if not p or not all(new_valid[i] for i in p):
                raise ValueError("Invalid margin fragment")
            required[y, x] = p
        optional = {v for v in group if eligible[v]}
        root = {v for v in group if adjacent[v]}
        solution = {v for v in group if keep[v]}
        n = prove_block(required, optional, root, solution, budget)
        total += n
        peak = max(peak, n)
        wide = max(wide, len(group))
    return dict(
        proved=True,
        regions=count,
        largest=wide,
        checked_extra=int(keep.sum()),
        steps=total,
        max_steps=peak,
    )
