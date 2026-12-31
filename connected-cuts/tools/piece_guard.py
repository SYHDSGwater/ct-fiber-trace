"""Require a correspondence of connected components across a revised cut.

Test both adjacency conventions on eligible quads. Restore only decisions in
changed regions that violate a correspondence, plus the necessary witnesses.
"""

from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from extend_input import vertices
from grid import retained
from merge_graph import guards
from strip_cost import CROSS

FULL = np.ones((3, 3), bool)


def from_neighbors(region, labels, structure, forbid_multiple):
    part, n = ndi.label(region, structure)
    if not n:
        return region.copy(), dict(regions=0, isolated=0, bridges=0)
    lo = np.full(n + 1, np.iinfo(np.int32).max, np.int32)
    hi = np.zeros(n + 1, np.int32)
    i, j = np.nonzero(region)
    group = part[i, j]
    for di, dj in np.argwhere(structure) - 1:
        if not (di or dj):
            continue
        u, v = i + di, j + dj
        use = (u >= 0) & (v >= 0) & (u < len(labels)) & (v < labels.shape[1])
        value = labels[u[use], v[use]]
        address = group[use]
        good = value > 0
        np.minimum.at(lo, address[good], value[good])
        np.maximum.at(hi, address[good], value[good])
    isolated = hi == 0
    joined = lo < hi
    isolated[0] = False
    bad = isolated | joined if forbid_multiple else isolated
    return bad[part], dict(regions=int(n), isolated=int(isolated.sum()), bridges=int(joined.sum()))


def defects(old, new, no_joins):
    """A changed region must see a surviving cell of the opposite support.

    Only common cells may witness continuity. A new-only cell just across
    the gap is not evidence that the old piece survived.
    """
    withdrawn = np.zeros_like(old)
    excess = np.zeros_like(new)
    result = {}
    stable = old & new
    for name, stencil in (("edge", CROSS), ("corner", FULL)):
        prior, n = ndi.label(old, stencil)
        now, m = ndi.label(new, stencil)
        erase, loss = from_neighbors(old & ~new, np.where(stable, now, 0), stencil, True)
        add, gain = from_neighbors(new & ~old, np.where(stable, prior, 0), stencil, no_joins)
        withdrawn |= erase
        excess |= add
        result[name] = dict(before=int(n), after=int(m), removed=loss, added=gain)
    return withdrawn, excess, result


def verify(old, new, no_joins=False):
    """Independent global test. Directly map every overlapping component pair."""
    for structure in (CROSS, FULL):
        a, n = ndi.label(old, structure)
        b, m = ndi.label(new, structure)
        common = old & new
        x, y = a[common], b[common]
        seen = np.zeros(n + 1, np.int32)
        seen[x] = y
        if (seen[1:] == 0).any() or not np.array_equal(seen[x], y):
            return False
        if np.unique(seen[1:]).size != m:
            return False
        if no_joins and n != m:
            return False
    return True


def rollback(g, prior, candidate, union, no_joins=False):
    old = retained(g, prior)
    current = candidate.copy()
    diff = np.flatnonzero(prior ^ current)
    links, blocked = guards(g, union, prior, current, diff)
    if len(blocked):
        raise ValueError("Candidate introduced a contact exposure")
    history = []
    for turn in range(13):
        now = retained(g, current)
        if np.array_equal(now, old):
            return current, history
        missing, added, stats = defects(old, now, no_joins)
        if not (missing.any() or added.any()):
            if not verify(old, now, no_joins):
                raise ArithmeticError("Component correspondence disagrees")
            return current, history
        if turn == 12:
            break
        # A failed removal needs the new omissions withdrawn. An unsupported
        # addition needs the original omissions restored.
        undo = (vertices(missing) & current & ~prior) | (vertices(added) & prior & ~current)
        before = int(undo.sum())
        # Witness edges are bipartite, from a previous omission to a new one.
        # Undoing an output vertex forces every predecessor back to the old cut.
        fixed = undo.ravel()[diff]
        fixed[links[fixed[links[:, 1]], 0]] = True
        ids = diff[fixed]
        take = ids[current.ravel()[ids] != prior.ravel()[ids]]
        if not len(take):
            raise ArithmeticError("No rollback progress")
        history.append(dict(details=stats, local=before, including_witnesses=len(take)))
        current.flat[take] = prior.ravel()[take]
    return prior.copy(), history


def protect(g, prior, candidate, historical, union, locks, no_joins=False):
    from revise import exposure, record, status, validate

    base, previous = validate(g, prior, historical, union, locks)
    mask = retained(g, candidate)
    if (
        (candidate & locks).any()
        or exposure(mask, historical).any()
        or (exposure(mask, union) & ~previous).any()
    ):
        raise ValueError("The proposed revision did not meet its input constraints")
    original = retained(g, prior)
    result, steps = rollback(g, prior, candidate, union, no_joins)
    keep = retained(g, result)
    if (
        (result & locks).any()
        or exposure(keep, historical).any()
        or (exposure(keep, union) & ~previous).any()
    ):
        raise ArithmeticError("Revision lost the contact or lock guarantee")
    outcome = record(g, result, keep)
    reason = status(base, outcome)
    if reason != "improves":
        outcome = base
        result = prior
        keep = original
    if not verify(original, keep, no_joins):
        raise ArithmeticError("Final component error")
    log = dict(
        no_joins=bool(no_joins),
        rollback=steps,
        status=reason,
        accepted=reason == "improves",
        restored=int((prior & ~result).sum()),
        newly_omitted=int((result & ~prior).sum()),
        final_exposure=int(exposure(keep, union).sum()),
        selection=outcome,
    )
    return result, log
