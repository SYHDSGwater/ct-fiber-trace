"""Protect indicated line steps while re-routing an existing excision around them.

A supplied hard lock is never relaxed. Of originally supportable soft requests,
retain every one already present, then try to restore as many other steps as
possible. Tests on a cut's incidence graph precede an actual cleanup and a
complete comparison. Users may require all marks or reject the result.
"""

from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from grid import describe, retained
from cover import build, priced
from strip_cost import CROSS, cells, cleanup, above, footprint
from fiber_paths import trace_steps

BUDGET = 0.0001


def base_support(g):
    mask, empty = cleanup(above(g), 3)
    if empty:
        raise ValueError("No surviving component after original erosion")
    return mask


def supported(s, base, cut, phase):
    if phase == "late":
        v = base & ~cut
    elif phase == "early":
        v, empty = cleanup(above(s) & ~cut, 3)
        if empty:
            raise ValueError("No surviving component after erosion")
    else:
        raise ValueError("Expected early or late")
    return s.ok & cells(v)


def request(assignment, step, s, base, threshold=40.0, allowed=None):
    if not 0.0 < threshold <= 80.0:
        raise ValueError("Radius must lie in (0,80] micrometers")
    ends, q, dist = trace_steps(*assignment, step, s.ok.shape)
    use = (dist <= threshold) & cells(base).ravel()[q].all(1)
    if allowed is not None:
        if allowed.dtype != bool or allowed.shape != step.shape:
            raise ValueError("Invalid subset")
        use &= allowed[ends]
    return ends[use], q[use]


def marked(shape, faces, radius):
    """Union of all requested vertices including the erosion margin."""
    target = np.zeros((shape[0] - 1, shape[1] - 1), bool)
    target.ravel()[faces] = True
    vertices = np.zeros(shape, bool)
    for i, j in np.ndindex((2, 2)):
        vertices[i : i + target.shape[0], j : j + target.shape[1]] |= target
    return ndi.binary_dilation(vertices, CROSS, iterations=radius) if radius else vertices


def at_risk(faces, omitted, radius):
    gone = ndi.binary_dilation(omitted, CROSS, iterations=radius) if radius else omitted
    return ~cells(~gone).ravel()[faces].all(1)


def corners(pairs, w):
    origin = pairs + pairs // (w - 1)
    return (origin[:, :, None] + np.array([0, 1, w, w + 1])).reshape(-1, 8)


def incidence(target, candidates, shape, radius):
    """Sparse set of affected line steps for each allowed vertex."""
    h, w = shape
    ref = np.full(h * w, -1, np.int32)
    ref[candidates] = np.arange(len(candidates))
    offsets = -footprint(radius)
    stride = offsets[:, 0] * w + offsets[:, 1]
    rows = []
    for start in range(0, len(target), 2048):
        q = target[start : start + 2048]
        ids = q + q // (w - 1)
        links = ref[ids[..., None] + stride].reshape(len(ids), -1)
        i, j = np.nonzero(links >= 0)
        rows.append((i + start) * len(candidates) + links[i, j])
    if not rows:
        raise ArithmeticError("No request behind a blocked vertex")
    keys = np.unique(np.concatenate(rows))
    return np.divmod(keys, len(candidates))


def choose_vertices(groups, mapping, loss, seconds):
    """Solve the compact request-loss problem. Recheck all discrete choices."""
    keys, cols = groups
    n = len(keys)
    edges, sites = mapping
    m = len(loss)
    # x_i drops an allowed corner. y_j accounts for a disrupted request.
    ng = int(edges.max()) + 1
    nv = int(sites.max()) + 1
    if not n or cols.min() < 0 or cols.max() >= nv:
        raise ArithmeticError("Bad request graph")
    r = np.r_[edges, ng + np.arange(n), ng + np.arange(n)]
    c = np.r_[sites, cols, nv + keys]
    weights = np.r_[-np.ones(len(sites)), np.ones(n), -np.ones(n)]
    cost = np.r_[np.full(nv, 1.0e-9), loss]
    problem = coo_matrix((weights, (r, c)), shape=(int(edges.max()) + 1 + n, len(cost))).tocsc()
    ub = np.r_[-np.ones(int(edges.max()) + 1), np.zeros(n)]
    result = milp(
        cost,
        integrality=np.ones(len(cost)),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(problem, -np.inf, ub),
        options=dict(time_limit=seconds, mip_rel_gap=0.0),
    )
    if result.x is None:
        return None, "no incumbent"
    selected = result.x[: len(cost) - m] > 0.5
    if (np.bincount(edges[selected[sites]], minlength=len(ub) - n) == 0).any():
        return None, "invalid solver response"
    return selected, ("optimal status" if result.success else "budgeted")


def prioritise(s, pairs, target, already, required, radius, price, seconds):
    hard = marked(s.valid.shape, target[already], radius) | required
    all_requested = marked(s.valid.shape, target, radius) | required
    if (all_requested & ~s.valid).any():
        raise ValueError("A step depends on missing input")
    active = cells(all_requested)
    conflicts = pairs[active.ravel()[pairs].all(1)]
    if not len(conflicts):
        return all_requested, dict(forced_conflicts=0, plan="all locks feasible", sacrificed=0)
    if len(conflicts) > 30000:
        return hard, dict(forced_conflicts=len(conflicts), plan="over budget", sacrificed=None)
    group = corners(conflicts, s.valid.shape[1])
    allowed = ~hard.ravel()[group]
    if not allowed.any(1).all():
        raise ArithmeticError("Incumbent incompatible with retained steps")
    edges, slot = np.nonzero(allowed)
    vertices, sites = np.unique(group[edges, slot], return_inverse=True)
    potential = np.zeros_like(s.valid)
    potential.ravel()[vertices] = True
    relevant = at_risk(target, potential, radius)
    if np.any(already & relevant):
        raise ArithmeticError("Retained step exposed")
    if relevant.sum() > 80000 or len(vertices) > 60000:
        return hard, dict(forced_conflicts=len(conflicts), plan="over budget", sacrificed=None)
    rows = incidence(target[relevant], vertices, s.valid.shape, radius)
    chosen, status = choose_vertices(rows, (edges, sites), price[relevant], seconds)
    if chosen is None:
        return hard, dict(forced_conflicts=len(conflicts), plan=status, sacrificed=None)
    mask = np.zeros_like(s.valid)
    mask.ravel()[vertices[chosen]] = True
    lost = at_risk(target, mask, radius)
    if (lost & already).any():
        raise ArithmeticError("Protected request lost in proposal")
    secure = required | marked(s.valid.shape, target[~lost], radius)
    if cells(secure).ravel()[pairs].all(1).any():
        raise ArithmeticError("Unresolved conflicts in chosen locks")
    return secure, dict(
        forced_conflicts=len(conflicts),
        plan=status,
        conflicting_sites=len(vertices),
        exposed=int(relevant.sum()),
        sacrificed=int(lost.sum()),
    )


def reroute(s, pairs, prior, target, price, phase, operator=None, seconds=4.0, budget=BUDGET):
    if operator is None:
        operator = np.zeros_like(s.valid)
    if (
        operator.shape != s.valid.shape
        or operator.dtype != bool
        or (operator & ~s.valid).any()
        or (operator & prior).any()
    ):
        raise ValueError("Invalid or previously violated operator lock")
    if not (0 < seconds <= 600.0 and 0.0 <= budget <= 0.01):
        raise ValueError("Invalid budget")
    if (
        target.ndim != 2
        or target.shape[1] != 4
        or target.dtype.kind not in "iu"
        or target.shape[0] != len(price)
        or price.ndim != 1
        or not np.isfinite(price).all()
        or np.any(price <= 0.0)
        or np.any(target < 0)
        or np.any(target >= s.ok.size)
    ):
        raise ValueError("Expected groups of four assigned quads with positive costs")
    base = base_support(s)
    if not (cells(base) & s.ok).ravel()[target].all():
        raise ValueError("Request outside the cleaned chart")
    before = supported(s, base, prior, phase)
    old = describe(s, prior, pairs)
    if old["unresolved_pairs"]:
        raise ValueError("Prior cut still has crossings")
    original = before.ravel()[target].all(1)
    goal = float(price[original].sum())
    original_area = float(s.area[before].sum() / s.area.sum())
    log = dict(
        phase=phase,
        requested=len(price),
        prior=int(original.sum()),
        prior_length=goal,
        requested_length=float(price.sum()),
        restored=0,
        restored_length=0.0,
        old=old,
        final=old,
        cleaned_before=original_area,
        cleaned_after=original_area,
        operator_locks=int(operator.sum()),
    )
    if original.all():
        return prior, dict(log, status="nothing missing")
    lock, report = prioritise(
        s, pairs, target, original, operator, 3 if phase == "early" else 0, price, seconds
    )
    log.update(search=report, proposed_locks=int(lock.sum()))
    mask = prior & ~lock
    if np.array_equal(prior, mask):
        return prior, dict(log, status="no changed positions")
    active = retained(s, mask)
    rem = pairs[active.ravel()[pairs].all(1)]
    if len(rem):
        mask |= priced(s, build(s, rem), s.area * active, lock=lock)
    new = describe(s, mask, pairs)
    if new["unresolved_pairs"] or (mask & lock).any():
        raise ArithmeticError("Invalid alternative")
    now = supported(s, base, mask, phase)
    ok = now.ravel()[target].all(1)
    fraction = float(s.area[now].sum() / s.area.sum())
    if (original & ~ok).any():
        reason = "would sacrifice an existing request"
    elif not (ok & ~original).any():
        reason = "no additional steps"
    elif new["core_failed"] > old["core_failed"]:
        reason = "would lose a core component"
    elif not old["core_pass"] and new["min_core"] < old["min_core"] - 1.0e-10:
        reason = "weaker failed component"
    elif new["largest_retained"] < old["largest_retained"] - 0.0005:
        reason = "connected area limit"
    elif new["retained"] < old["retained"] - budget:
        reason = "raw area limit"
    elif fraction < original_area - budget:
        reason = "cleaned area limit"
    else:
        added = ok & ~original
        log.update(
            status="added",
            restored=int(added.sum()),
            restored_length=float(price[added].sum()),
            final=new,
            cleaned_after=fraction,
            recovered_vertices=int((prior & ~mask).sum()),
            new_omissions=int((mask & ~prior).sum()),
        )
        return mask, log
    return prior, dict(log, status=reason)
