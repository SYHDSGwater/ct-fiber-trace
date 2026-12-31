"""Solve joint local incidents with a full-grid acceptance test.

Trial evaluations can restrict work to a neighborhood. Every accepted result
is rechecked with both full tessellations, the six-edge support rule, the
motion bound and the operator locks after float32 rounding.
"""

from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from mesh_update import _intersections, _angle_and_scale
from motion_limit import travel
from separate import Attempt, _indices, make_problem, separation


def restrictions(reference, valid, free, threshold, global_indices, unit):
    """Keep all six edges of formerly eligible quads short enough.

    Keep one witness edge long for a quad already excluded by the length rule.
    Edges that the optimizer cannot affect require no constraint.
    """
    shape = valid.shape
    change = np.zeros(shape, bool)
    change.ravel()[free] = True
    ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    nearby = change[:-1, :-1] | change[:-1, 1:] | change[1:, :-1] | change[1:, 1:]
    i, j = np.nonzero(ok & nearby)
    w = shape[1]
    origin = i * w + j
    ids = origin[:, None] + np.array([0, 1, w, w + 1])
    a, b = np.triu_indices(4, 1)
    pairs = np.stack((ids[:, a], ids[:, b]), axis=2)
    xyz = reference.reshape(-1, 3).astype(float)
    length = np.linalg.norm(xyz[pairs[:, :, 0]] - xyz[pairs[:, :, 1]], axis=2)
    short = (length <= threshold).all(1)
    plus = pairs[short].reshape(-1, 2)
    minus = pairs[~short, length.argmax(1)[~short]]

    def remap(idx):
        idx = np.unique(idx, axis=0)
        rows = idx[change.ravel()[idx].any(1)]
        local = np.searchsorted(global_indices, rows)
        if len(local) and (
            np.any(local >= len(global_indices)) or not np.array_equal(global_indices[local], rows)
        ):
            raise ValueError("Incomplete incident faces")
        return local

    keep, bound = remap(plus), remap(minus)
    return (
        np.vstack((keep, bound)),
        np.r_[np.ones(len(keep)), -np.ones(len(bound))],
        threshold / unit,
    )


def _nearby(t, pivot, membership):
    left = np.flatnonzero(membership[:pivot])
    right = np.flatnonzero(membership[pivot:]) + pivot

    def find(x):
        events = set()
        for idx in (left, right):
            if not len(idx):
                continue
            observed, _ = _intersections(x, t[idx])
            events.update((int(idx[a]), int(idx[b])) for a, b in observed)
        return events

    return find


def repair_pair(*args, solver="scipy", **kwargs):
    """Keep the original trial available. Fixed mode uses two defined schedules."""
    if solver == "scipy":
        return _solve_local(*args, **kwargs)
    if solver != "fixed":
        raise ValueError("Unknown local solver")
    primary = _solve_local(*args, variant=1, tries=23, **kwargs)
    primary.summary["schedule"] = 1
    if primary.summary["status"] != "declined":
        return primary
    second = _solve_local(*args, variant=2, tries=24, **kwargs)
    second.summary.update(schedule=2, earlier_attempt=primary.summary)
    return second


def _solve_local(
    a,
    guard,
    valid,
    step,
    lock,
    limit,
    tri,
    pivot,
    first,
    screen,
    threshold,
    edge_support,
    *,
    tries=24,
    verbose=False,
    variant=0,
):
    unit = step / 4.0
    x0 = guard.reshape(-1, 3)
    ref = a.reshape(-1, 3)
    ledger = []

    def finish(x, status, reason):
        motion = travel(guard, x)
        return Attempt(
            x,
            motion,
            dict(
                status=status,
                reason=reason,
                attempts=ledger,
                original_conflicts=len(first.intersect),
                changed_vertices=int(np.sum(motion > 0.0)),
                maximum_addition=float(motion.max()),
                step_radius=unit,
                correction_type="local geometry, both diagonals, no CT or labels",
            ),
        )

    if not first.intersect:
        return finish(guard, "unneeded", "No intersections in either tessellation")
    if len(first.intersect) > 512:
        return finish(guard, "declined", "Reduce the incident region")
    original = edge_support(a, valid, threshold)
    constraints = set(first.intersect)
    contacts = set()
    rng = np.random.default_rng(77 if variant == 1 else 103)
    margins = (
        [0.01, 0.004, 0.002, 0.001, 0.003, 0.018]
        if variant == 1
        else [0.016, 0.01, 0.004, 0.002, 0.008, 0.012]
    )
    perturb = [0.06, 0.24, 0.15, 0.4] if variant == 1 else [0.036, 0.10, 0.20, 0.32]
    center = np.zeros_like(valid)
    center.ravel()[np.unique(tri[_indices(first.intersect)])] = True
    region = ndi.binary_dilation(center, iterations=3)
    find = _nearby(tri, pivot, region.ravel()[tri].any(1))
    best = guard.copy()
    top = (len(first.intersect) + 1, np.inf)
    near_faults = set(constraints)
    for trial in range(tries):
        if len(constraints) > 768 or len(contacts) > 512:
            return finish(guard, "declined", "Large or coupled incident")
        incident = tri[_indices(constraints)]
        free = np.unique(incident)
        free = free[~lock.ravel()[free]]
        if not len(free):
            return finish(guard, "declined", "Every incident vertex is protected")
        mask = np.zeros(valid.size, bool)
        mask[free] = True
        faces = tri[mask[tri].any(1)]
        close = _indices(contacts)
        candidates = np.unique(np.r_[free, faces.ravel(), incident.ravel(), close.ravel()])
        edges = restrictions(a, valid, free, threshold, candidates, unit)
        margin = margins[trial % 6]
        obj = make_problem(
            x0,
            ref,
            free,
            faces,
            incident,
            close,
            step,
            limit,
            gap_margin=margin,
            edge_constraint=edges,
            regularization=1.0e-6 if variant == 1 else (2.0e-7 if trial % 3 else 2.0e-6),
        )
        u = (best.reshape(-1, 3)[free].astype(float) - x0[free]) / unit
        if trial > 0 and trial % 7 == 0:
            u = rng.normal(0.0, 0.10, u.shape)
        elif trial >= 2 and near_faults:
            local = np.unique(tri[_indices(near_faults)])
            ids = np.isin(free, local)
            u[ids] += rng.normal(0.0, perturb[(trial - 2) % 4], (int(ids.sum()), 3))
        if variant:
            from fixed_search import propose

            ans = propose(obj, u.ravel())
        else:
            ans = minimize(
                obj,
                u.ravel(),
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=260, maxls=50, gtol=1.0e-9, ftol=1.0e-13, maxcor=14),
            )
        candidate = guard.copy()
        candidate.reshape(-1, 3)[free] = x0[free].astype(float) + unit * ans.x.reshape(-1, 3)
        if not np.isfinite(candidate).all() or (candidate[valid] < 0.0).any():
            continue
        gap, grad = separation(candidate.reshape(-1, 3)[incident].astype(float))
        actual = find(candidate)
        extra = actual - constraints
        tiny, tilt, scale, stats = _angle_and_scale(a, candidate, faces)
        blocked = int(np.count_nonzero(tiny | tilt | scale))
        motion = float(travel(x0[free], candidate.reshape(-1, 3)[free]).max())
        total = float(travel(ref[free], candidate.reshape(-1, 3)[free]).max())
        bounds = motion > unit or (limit is not None and total > limit)
        support = int(np.count_nonzero(edge_support(candidate, valid, threshold) != original))
        row = dict(
            source=trial,
            active_pairs=len(constraints),
            free_vertices=len(free),
            iterations=int(ans.nit),
            residual=len(actual),
            added_pairs=len(extra),
            support_change=support,
            overshoot=bool(bounds),
            bad_faces=blocked,
            maximum=motion,
            minimum_gap=float(gap.min()),
        )
        ledger.append(row)
        if verbose:
            print(row, flush=True)
        constraints.update(extra)
        if not actual and not bounds and not support and not blocked:
            full = screen(a, candidate, valid, step, tri)
            added = full.close - first.close
            row["full_residual"] = len(full.intersect)
            row["full_new_close"] = len(added)
            if not full.intersect and not added and not np.any(full.tilt | full.small | full.scale):
                if not np.array_equal(candidate[lock], a[lock]):
                    raise ArithmeticError("Protected input changed")
                return finish(
                    candidate, "applied", "Both full-grid screens accept the rounded result"
                )
            contacts.update(added)
            actual.update(full.intersect)
            constraints.update(actual)
            if full.intersect:
                region.ravel()[np.unique(tri[_indices(full.intersect)])] = True
                find = _nearby(tri, pivot, region.ravel()[tri].any(1))
        score = (
            len(actual) + 2 * blocked + support + int(bounds),
            float(np.minimum(gap, 0.0) @ np.minimum(gap, 0.0)),
        )
        if score < top:
            top = score
            best = candidate
            near_faults = actual
        elif trial % 4 == 0:
            near_faults |= actual
    return finish(guard, "declined", "No fully checked local solution in budget")
