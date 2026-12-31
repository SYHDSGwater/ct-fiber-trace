"""Retain as many admissible quads as possible with an approved patch locked.

All addresses refer to an already checked proposal on the same raster.
Only new vertices absent from the conservative answer can change. The
frontier search has a node cap and reports an upper bound on interruption.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from chart_certificate import MICRO
from extend_input import vertices
from fine_guard import same_components
from strip_cost import CROSS, cells


def corners(i, width):
    vertex = i + i // width
    return (vertex, vertex + 1, vertex + width + 1, vertex + width + 2)


def adjacent(i, width, diagonal):
    row, col = divmod(i, width)
    for r in (-1, 0, 1):
        for c in (-1, 0, 1):
            if not (r or c) or (r and c and not diagonal):
                continue
            if 0 <= col + c < width and row + r >= 0:
                yield i + width * r + c


def regions(indices, width):
    remaining = set(indices)
    for seed in sorted(remaining):
        if seed not in remaining:
            continue
        stack = [seed]
        remaining.remove(seed)
        group = set(stack)
        while stack:
            i = stack.pop()
            for j in adjacent(i, width, True):
                if j in remaining:
                    remaining.remove(j)
                    group.add(j)
                    stack.append(j)
        yield tuple(sorted(group))


@dataclass
class Problem:
    shape: tuple
    requirements: dict
    allowed: set
    anchors: set

    @classmethod
    def sparse(cls, shape, index, prior, anchor, allowed, new):
        h, w = map(int, shape)
        var = set(map(int, new))
        if min(h, w) < 1 or any(i < 0 or i >= (h + 1) * (w + 1) for i in var):
            raise ValueError("Positions outside grid")
        if not (len(index) == len(prior) == len(anchor) == len(allowed)) or len(
            set(map(int, index))
        ) != len(index):
            raise ValueError("Invalid sparse layout")
        tasks = {}
        roots = set()
        possible = set()
        for item, fixed, connected, ok in zip(index, prior, anchor, allowed):
            i = int(item)
            if not 0 <= i < h * w:
                raise ValueError("Cell outside grid")
            req = frozenset(var.intersection(corners(i, w)))
            if fixed:
                if req or not ok:
                    raise ValueError("Invalid locked quad")
                continue
            if not req:
                raise ValueError("A variable quad has no variable corner")
            tasks[i] = req
            if connected:
                roots.add(i)
            if ok:
                possible.add(i)
        if set().union(*tasks.values()) != var:
            raise ValueError("Loose variable positions")
        return cls((h, w), tasks, possible, roots)

    def vertices(self, chosen):
        return set().union(*(self.requirements[q] for q in chosen))

    def solve(self, budget=50000):
        if type(budget) is not int or budget < 1:
            raise ValueError("Use a positive integer search budget")
        selected = set()
        result = []
        for group in regions(self.requirements, self.shape[1]):
            answer, record = search(self, group, budget)
            selected.update(answer)
            result.append(record)
        picked = self.vertices(selected)
        if {q for q, req in self.requirements.items() if req <= picked} != selected:
            raise ArithmeticError("The selected sites induce a different cell set")
        info = dict(
            optional_cells=len(self.allowed),
            remaining_sites=len(picked),
            regions=len(result),
            largest=max((r["size"] for r in result), default=0),
            nonempty=sum(r["lower"] > 0 for r in result),
            further=len(selected),
            upper=sum(r["upper"] for r in result),
            steps=sum(r["nodes"] for r in result),
            max_steps=max((r["nodes"] for r in result), default=0),
            limited=sum(r["lower"] != r["upper"] for r in result),
            node_budget_per_region=budget,
        )
        return selected, picked, info


def search(problem, group, budget):
    """A node is a superset of the cells of any solution below it."""
    links = problem.requirements
    allowed = problem.allowed.intersection(group)
    roots = problem.anchors.intersection(allowed)
    near = {i: allowed.intersection(adjacent(i, problem.shape[1], False)) for i in allowed}
    need = {}
    for i in allowed:
        for v in links[i]:
            need.setdefault(v, set()).add(i)

    def reach(pool):
        keep = roots.intersection(pool)
        todo = deque(keep)
        while todo:
            i = todo.popleft()
            add = near[i].intersection(pool).difference(keep)
            todo.extend(add)
            keep.update(add)
        return frozenset(keep)

    initial = reach(allowed)
    best = frozenset()
    stack = [initial]
    seen = set()
    while stack and len(seen) < budget:
        pool = stack.pop()
        if len(pool) <= len(best) or pool in seen:
            continue
        seen.add(pool)
        enabled = problem.vertices(pool)
        # This includes unreachable good cells accidentally completed by
        # other choices, not only quads above the error threshold.
        blocked = [i for i in group if i not in pool and links[i] <= enabled]
        if not blocked:
            best = pool
            continue

        def score(i):
            costs = [len(need[v].intersection(pool)) for v in links[i]]
            return len(costs), -min(costs), -sum(costs), i

        q = min(blocked, key=score)
        children = set()
        for v in sorted(links[q]):
            option = reach(pool.difference(need[v]))
            if len(option) > len(best) and option not in seen:
                children.add(option)
        stack.extend(sorted(children, key=lambda x: (len(x), tuple(sorted(x)))))
    top = max([len(best)] + [len(t) for t in stack])
    return best, dict(size=len(group), nodes=len(seen), lower=len(best), upper=top)


def compact(base, full, prior, errors, limit):
    if prior.dtype != bool or prior.shape != base.valid.shape or not 0 < limit <= 2:
        raise ValueError("Expected a locked valid mask and a positive limit")
    source = base.valid | prior
    if (base.valid & prior).any() or (source & ~full.valid).any():
        raise ValueError("Invalid locks")
    old = cells(source) & full.ok
    if (base.ok & ~old).any() or (prior & ~vertices(old & ~base.ok)).any():
        raise ValueError("Locked support is incomplete")
    same_components(base.ok, old)
    same_components(base.ok, full.ok)
    offered = full.ok & ~base.ok
    if not np.array_equal(cells(full.valid) & ~cells(base.valid), offered):
        raise ValueError("Unsupported complete cells in the margin")
    ids = np.flatnonzero(offered)
    if errors.shape != (len(ids),) or errors.dtype.kind != "i":
        raise ValueError("Expected signed integer errors")
    trusted = (errors >= 0) & (errors <= round(limit * MICRO))
    return Problem.sparse(
        base.ok.shape,
        ids,
        old[offered],
        ndi.binary_dilation(old, structure=CROSS)[offered],
        trusted,
        np.flatnonzero(full.valid & ~source),
    )


def augment(base, full, prior, errors, limit=1.0, budget=50000):
    problem = compact(base, full, prior, errors, limit)
    chosen, active, summary = problem.solve(budget)
    new = prior.copy()
    new.flat[sorted(active)] = True
    accepted = cells(base.valid | new) & full.ok
    pre = cells(base.valid | prior) & full.ok
    additions = accepted & ~pre
    if set(np.flatnonzero(additions)) != chosen or not chosen <= problem.allowed:
        raise ArithmeticError("Mismatched selected cells")
    if (pre & ~accepted).any() or (new & ~vertices(accepted & ~base.ok)).any():
        raise ArithmeticError("A protected site was lost or left unattached")
    same_components(base.ok, accepted)
    return new, accepted & ~base.ok, summary
