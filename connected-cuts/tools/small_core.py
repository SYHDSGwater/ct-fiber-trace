"""Prove a small core cannot keep 90% connected at unchanged coordinates.

Branch on the eight possible vertex witnesses of one measured contact.
A proof concerns one original eight-connected component. Dropping all other
constraints is a relaxation, so an obstruction still applies to the whole grid.
"""

from __future__ import annotations
from functools import lru_cache
from itertools import product


class Undecided(Exception):
    """Search stopped without a checked obstruction."""


def values(x):
    while x:
        next_bit = x & -x
        yield next_bit.bit_length() - 1
        x ^= next_bit


def generate(cells, weights, pairs, max_nodes=30000):
    """Return a nested proof or declare that this search could not exclude 90%.

    The four difference-of-triangle-area rounding units per quad bound the
    difference between lower and upper weights. All computations use integers.
    """
    xy = [tuple(map(int, a)) for a in cells]
    k = {p: i for i, p in enumerate(xy)}
    w = list(map(int, weights))
    conflicts = [(int(a), int(b)) for a, b in pairs]
    if not (0 < len(w) == len(k) == len(xy) <= 4096) or min(w) < 0 or sum(w) == 0:
        raise ValueError("Invalid core size or masses")
    if any(not (0 <= a < len(w) and 0 <= b < len(w)) or a == b for a, b in conflicts):
        raise ValueError("Expected distinct local cell pairs")
    if max_nodes < 1:
        raise ValueError("Invalid search budget")
    n = len(xy)
    total = sum(w)
    upper = total + 4 * n
    full = (1 << n) - 1
    adjacent = []
    corners = []
    incidence = {}
    for i, (a, b) in enumerate(xy):
        bits = 0
        for da, db in product(range(-1, 2), repeat=2):
            j = k.get((a + da, b + db))
            if j is not None:
                bits |= 1 << j
        adjacent.append(bits)
        v = [(a + da, b + db) for da, db in product(range(2), repeat=2)]
        corners.append(v)
        for u in v:
            incidence[u] = incidence.get(u, 0) | (1 << i)
    options = []
    for a, b in conflicts:
        costs = tuple(incidence[p] for p in corners[a] + corners[b])
        options.append((1 << a | 1 << b, costs))

    @lru_cache(65536)
    def amount(mask):
        return sum(w[i] for i in values(mask))

    def largest(active):
        best = 0
        while active:
            reached = front = active & -active
            while front:
                out = 0
                for j in values(front):
                    out |= adjacent[j]
                front = out & active & ~reached
                reached |= front
            active ^= reached
            x = amount(reached)
            if x > best:
                best = x
            if 10 * (total - best) <= upper:
                break
        return best

    used = 0

    def step(active, depth):
        nonlocal used
        used += 1
        if used > max_nodes or depth > 300:
            raise Undecided("Branch limit")
        lost = total - amount(active)
        if 10 * lost > upper or 10 * (total - largest(active)) > upper:
            return []
        # Expensive compulsory removals are good candidates for branching.
        best = None
        for pair_id, (ends, offers) in enumerate(options):
            if ends & active != ends:
                continue
            lengths = [amount(c & active) for c in offers]
            score = (min(lengths), sum(lengths), -pair_id)
            if best is None or score > best:
                best = score
        if best is None:
            raise Undecided("Local relaxation can retain enough support")
        ix = -best[2]
        candidates = [(active & c, i) for i, c in enumerate(options[ix][1])]
        nodes = []
        for loss, i in sorted(candidates, key=lambda x: (x[0].bit_count(), x[1])):
            if any(y & loss == y for y, j in nodes):
                continue
            nodes.append((loss, i))
        return [ix, [[i, step(active ^ y, depth + 1)] for y, i in nodes]]

    return step(full, 0), used


def audit(cells, weights, pairs, tree):
    """Replay the branch certificate with sets, independently of the bit search.

    A check must start from coordinates, costs and a contact graph reconstructed
    by the caller. Never trust a proof to supply its own premise.
    """
    from collections import defaultdict
    from numbers import Integral

    def integer(v):
        if isinstance(v, bool) or not isinstance(v, Integral):
            raise ValueError("Expected integer data")
        return int(v)

    cells = [(integer(a), integer(b)) for a, b in cells]
    weight = [integer(v) for v in weights]
    contacts = [(integer(v), integer(w)) for v, w in pairs]
    m = len(cells)
    if (
        not (1 <= m == len(set(cells)) == len(weight) <= 4096)
        or min(weight) < 0
        or sum(weight) == 0
    ):
        raise ValueError("Malformed component")
    if any(i == j or not (0 <= i < m and 0 <= j < m) for i, j in contacts):
        raise ValueError("Bad contact indices")
    support = set(cells)
    area = dict(zip(cells, weight))
    total = sum(weight)
    upper = total + 4 * m
    corners = []
    incident = defaultdict(set)
    for cell in cells:
        i, j = cell
        vertices = [(i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)]
        for xy in vertices:
            incident[xy].add(cell)
        corners.append(vertices)
    near = {v: set() for v in support}
    for group in incident.values():
        for v in group:
            near[v].update(group)
    counts = dict(nodes=0, leaves=0, needs_connectivity=0, maximum_depth=0)
    weakest = total

    def visit(cases, available, depth):
        nonlocal weakest
        counts["nodes"] += 1
        counts["maximum_depth"] = max(depth, counts["maximum_depth"])
        if type(cases) is not list or depth > 300:
            raise ValueError("Bad proof branch")
        if not cases:
            counts["leaves"] += 1
            left = set(available)
            largest = 0
            while left:
                root = left.pop()
                stack = [root]
                size = 0
                while stack:
                    h = stack.pop()
                    size += area[h]
                    for z in near[h]:
                        if z in left:
                            left.remove(z)
                            stack.append(z)
                largest = max(largest, size)
            loss = total - largest
            if 10 * loss <= upper:
                raise ValueError("Unproved leaf")
            if 10 * (total - sum(area[t] for t in available)) <= upper:
                counts["needs_connectivity"] += 1
            weakest = min(weakest, loss)
            return
        if len(cases) != 2:
            raise ValueError("Branch must contain a contact and children")
        idx = integer(cases[0])
        if not 0 <= idx < len(contacts):
            raise ValueError("Unknown contact")
        a, b = contacts[idx]
        if cells[a] not in available or cells[b] not in available:
            raise ValueError("An inactive conflict cannot force another loss")
        choices = [incident[q] & available for q in corners[a] + corners[b]]
        children = cases[1]
        if type(children) is not list or not 1 <= len(children) <= 8:
            raise ValueError("Bad child count")
        tested = set()
        for option, subtree in children:
            option = integer(option)
            if option in tested or not 0 <= option < 8:
                raise ValueError("Invalid corner")
            tested.add(option)
            visit(subtree, available - choices[option], depth + 1)
        if not all(any(choices[q] <= x for q in tested) for x in choices):
            raise ValueError("An omission has no covering branch")

    visit(tree, support, 0)
    return dict(counts, loss_lower=weakest, area_upper=upper, upper=1.0 - weakest / upper)
