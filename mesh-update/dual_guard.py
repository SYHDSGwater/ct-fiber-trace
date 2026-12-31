"""Conservative two-triangulation update with an explicit grid-support contract."""

from __future__ import annotations
import time
import numpy as np

from gaps.surface_views import faces
from mesh_update import (
    Applied,
    Flags,
    BITS,
    DEG,
    LOW,
    HIGH,
    ROUNDS,
    FEATHER,
    _angle_and_scale,
    _proximity,
    _intersections,
    _issues,
    _summarize,
    _clean,
    _mark,
    intervene,
    check_inputs,
)
from motion_limit import travel, limit_motion
from local_gap import repair_pair
from edge_project import restore_projected

REASONS = dict(BITS, edge_threshold=256, repair=512, rounded_motion=1024)


def edge_support(points, v, limit):
    """Six-edge criterion in working units. The raw grid may contain missing corners."""
    out = v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]
    x = points.astype(np.float64)
    a, b, c, d = x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:]
    for p, q in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
        out &= np.linalg.norm(p - q, axis=2) <= limit
    return out


def changed_support(old, current):
    return dict(
        quads=int(current.sum()),
        lost=int((old & ~current).sum()),
        added=int((current & ~old).sum()),
    )


def _propagate(a, x, scale, valid, old, target, limit):
    """Repair only changed pairs. Each round fixes at least one more vertex.

    A newly excluded quad has a witness edge that became too long. A newly
    included quad has a longest input edge that was originally too long.
    Fix that edge to the original coordinates. Only cells incident on these
    vertices can now require work. Never modify a fixed vertex again.
    """
    h, w = valid.shape
    edge_i, edge_j = np.triu_indices(4, 1)
    pos = np.flatnonzero(old.ravel() != target.ravel())
    history = []
    offsets = np.array([0, 1, w, w + 1])
    flat_a = a.reshape(-1, 3)
    if not x.flags.c_contiguous or not scale.flags.c_contiguous:
        raise ValueError("Expected a contiguous working grid")
    flat_x = x.reshape(-1, 3)
    v = valid.ravel()

    def corners(quad):
        r, c = np.divmod(quad, w - 1)
        return (r * w + c)[:, None] + offsets

    def lengths(z):
        return np.linalg.norm(z[:, edge_i] - z[:, edge_j], axis=2)

    while len(pos):
        history.append(len(pos))
        cells = corners(pos)
        # Choose a violating edge in the state in which this quad is excluded.
        pts = np.where(old.ravel()[pos, None, None], flat_x[cells], flat_a[cells]).astype(float)
        longest = lengths(pts).argmax(1)
        t = np.arange(len(pos))
        update = np.unique(np.r_[cells[t, edge_i[longest]], cells[t, edge_j[longest]]])
        update = update[np.any(flat_x[update] != flat_a[update], axis=1)]
        if not len(update):
            raise ArithmeticError("No progress on support constraints")
        flat_x[update] = flat_a[update]
        scale.ravel()[update] = 0.0
        yy, xx = np.divmod(update, w)
        r = yy[:, None] + np.array([-1, -1, 0, 0])
        c = xx[:, None] + np.array([-1, 0, -1, 0])
        legal = (r >= 0) & (c >= 0) & (r < h - 1) & (c < w - 1)
        pos = np.unique((r * (w - 1) + c)[legal])
        q = corners(pos)
        ok = v[q].all(1) & (lengths(flat_x[q].astype(float)) <= limit).all(1)
        pos = pos[ok != old.ravel()[pos]]
    return history


def two_splits(v):
    primary = np.ascontiguousarray(faces(v), dtype=np.int64)
    index = np.arange(v.size).reshape(v.shape)[:, ::-1]
    other = np.ascontiguousarray(index.ravel()[faces(v[:, ::-1])], np.int64)
    return np.concatenate([primary, other]), len(primary)


def joint_screen(cut):
    def screen(a, x, v, step, tri):
        tiny, turned, area, stats = _angle_and_scale(a, x, tri)
        near = _proximity(x, v, step)
        counts = []
        tests = 0
        hits = set()
        for off, sl in ((0, tri[:cut]), (cut, tri[cut:])):
            pairs, n = _intersections(x, sl) if len(sl) else (set(), 0)
            counts.append(len(pairs))
            hits.update((off + i, off + j) for i, j in pairs)
            tests += n
        stats.update(
            nonlocal_close=len(near),
            intersections=len(hits),
            by_diagonal=counts,
            candidate_pairs=tests,
        )
        return Flags(hits, near, tiny, turned, area, stats)

    return screen


def strict_update(pair, operator, limit=None, repair=False, solver="scipy"):
    if solver not in ("scipy", "fixed"):
        raise ValueError("Unknown local solver")
    start = time.perf_counter()
    a, b, v, step = pair.a, pair.b, pair.valid, pair.spacing
    check_inputs(a, b, v, operator, step)
    if type(pair.level) != int or not 0 <= pair.level <= 8:
        raise ValueError("Unknown native coordinate multiplier")
    threshold = 60.0 / (2**pair.level)
    old = edge_support(a, v, threshold)
    if not old.any():
        raise ValueError("The input has no complete quads within the native 60-voxel bound")
    proposal = edge_support(b, v, threshold)
    tri, pivot = two_splits(v)
    screen = joint_screen(pivot)
    baseline = screen(a, a, v, step, tri)
    capped, cap = (
        limit_motion(a, b, limit) if limit is not None else (b.copy(), np.ones_like(v, np.float32))
    )
    raw = screen(a, capped, v, step, tri)
    flags = np.zeros(v.shape, np.uint16)
    flags[operator] = BITS["operator"]
    for i, j in baseline.intersect:
        _mark(flags, tri[[i, j]], BITS["old_intersection"])
    _issues(flags, tri, raw, baseline)
    rounds = []
    x = a.copy()
    status = baseline
    weight = np.zeros_like(v, np.float32)
    failed = True
    for _ in range(ROUNDS):
        y, w = intervene(a, capped, flags, v)
        x, s, log = restore_projected(a, y, v, old, threshold)
        weight = cap * w * s
        if log["fallback"]:
            break
        status = screen(a, x, v, step, tri)
        err = ((travel(a, x) > limit) & v) if limit is not None else np.zeros_like(v)
        rounds.append(dict(**log, rounding_over=int(err.sum()), **_summarize(status, baseline)))
        if _clean(status, baseline) and not err.any():
            flags[(s < 1.0) & v] |= REASONS["edge_threshold"]
            failed = False
            break
        was = np.count_nonzero(flags)
        _issues(flags, tri, status, baseline)
        flags[err] |= REASONS["rounded_motion"]
        if np.count_nonzero(flags) == was:
            break
    if failed:
        x, status = a.copy(), baseline
        flags[v] |= BITS["fallback"]
        weight.fill(0.0)
    decision = dict(
        status="off" if not repair else "skipped", changed_vertices=0, maximum_addition=0.0
    )
    addition = np.zeros_like(v, np.float64)
    prior = _summarize(status, baseline)
    if repair and not failed:
        ans = repair_pair(
            a,
            x,
            v,
            step,
            operator,
            limit,
            tri,
            pivot,
            status,
            screen,
            threshold,
            edge_support,
            solver=solver,
        )
        decision = ans.summary
        if decision["status"] == "applied":
            check = screen(a, ans.points, v, step, tri)
            change = edge_support(ans.points, v, threshold) != old
            if change.any():
                decision = dict(
                    decision,
                    status="declined",
                    reason="Repair alters the six-edge eligibility mask",
                    rejected_vertices=decision["changed_vertices"],
                    changed_vertices=0,
                    maximum_addition=0.0,
                )
            elif check.intersect or not _clean(check, baseline) or check.close - status.close:
                raise ArithmeticError("Residual repair did not pass the joint geometry screen")
            else:
                addition = ans.moved
                flags[addition > 0.0] |= REASONS["repair"]
                x, status = ans.points, check
    decision["solver"] = solver
    final = edge_support(x, v, threshold)
    requested = travel(a, b)
    applied = travel(a, x)
    if (
        not _clean(status, baseline)
        or not np.array_equal(old, final)
        or not np.array_equal(x[operator], a[operator])
        or not np.array_equal(x[~v], a[~v])
        or (limit is not None and np.any(applied[v] > limit))
    ):
        raise ArithmeticError("Unsafe proposal after rounding")
    exact = np.all(x == b, axis=2) & v
    zero = (weight == 0.0) & v & (addition == 0.0)
    if not np.array_equal(x[zero], a[zero]):
        raise ArithmeticError("An original lock changed")
    changes = (requested > 0.0) & v
    stats = dict(
        format_version=2,
        shape=list(v.shape),
        policy=dict(
            rollback="projected",
            diagonals=2,
            normal_degrees=DEG,
            max_area=HIGH,
            min_area=LOW,
            feather_samples=FEATHER,
            max_rounds=ROUNDS,
            near_in_grid_steps=0.70,
            ignore_within_chebyshev=3,
            maximum_native_edge=60.0,
            check_partial_triangles=True,
        ),
        sites=int(v.sum()),
        valid_mask_preserved=True,
        operator_sites=int(operator.sum()),
        original_support=int(old.sum()),
        proposal_support=changed_support(old, proposal),
        output_support=changed_support(old, final),
        fallback_to_original=failed,
        repair=decision,
        guard_before_repair=prior,
        baseline=baseline.stats,
        proposal=_summarize(raw, baseline),
        output=_summarize(status, baseline),
        rounds=rounds,
        motion_limit=limit,
        limited_vertices=int((v & (cap < 1.0)).sum()),
        weight_scope="Interpolation before the optional repair. The proposal screen uses capped positions if selected.",
        reasons={k: int(((flags & bit) != 0).sum()) for k, bit in REASONS.items()},
        new_surface_requires_inspection=True,
        locked_sites=int(zero.sum()),
        blended_sites=int((v & (weight > 0) & (weight < 1) & (addition == 0.0)).sum()),
        proposal_exact=int(exact.sum()),
        proposal_exact_fraction=float(exact.sum() / v.sum()),
        requested_moves=int(changes.sum()),
        requested_moves_exact=int((changes & exact).sum()),
        applied_moves=int((applied[v] > 0).sum()),
        actual_mean_shift=float(applied[v].mean()),
        max_shift=float(applied[v].max()),
        proposed_mean_shift=float(requested[v].mean()),
        retained_shift_fraction=float(applied.sum() / requested.sum())
        if requested.sum() > 0.0
        else None,
        elapsed_sec=time.perf_counter() - start,
    )
    return Applied(x, weight, flags, stats), addition
