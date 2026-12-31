"""Project offending edge lengths by reducing the two endpoint steps."""

from __future__ import annotations
import numpy as np


def retreat(original, trial, edge, inclusion, threshold):
    """Return two per-vertex fractions of the current step to retain.

    For inclusion, linearize distance at the current long edge. For
    exclusion, require a long projection onto the original long edge.
    Minimize the squared retreat lengths for this one linear constraint
    with each endpoint confined to its own segment. Later passes address
    other edges and the actual distances after rounding to float32.
    """
    x = trial[edge].astype(float)
    a = original[edge].astype(float)
    now = x[:, 0] - x[:, 1]
    old = a[:, 0] - a[:, 1]
    direction = np.where(inclusion[:, None], now, old)
    length = np.linalg.norm(direction, axis=1)
    if (length <= threshold).any():
        raise ArithmeticError("Invalid support witness")
    normal = direction / length[:, None]
    sign = np.where(inclusion, 1.0, -1.0)
    needed = sign * ((normal * now).sum(1) - threshold)
    # Guard near-threshold rounding in CT coordinates. A saturated step
    # rounds back to the exact original endpoints whenever necessary.
    tol = np.maximum(0.0001, np.abs(x).max((1, 2)) * np.finfo(np.float32).eps * 3)
    needed = np.maximum(0.0, needed + tol)
    travel = x - a
    budget = np.linalg.norm(travel, axis=2)
    projection = np.einsum("ijk,ik->ij", travel, normal)
    projection *= sign[:, None] * np.array([1.0, -1.0])
    power = np.maximum(0.0, projection) / np.maximum(budget, 1.0e-20)
    loss = np.minimum(
        budget,
        needed[:, None] * power / np.maximum(np.square(power).sum(1, keepdims=True), 1.0e-20),
    )
    left = needed - (loss * power).sum(1)
    free = (loss < budget) & (power > 0.0)
    denom = (np.square(power) * free).sum(1, keepdims=True)
    loss += np.maximum(0.0, left[:, None]) * free * power / np.maximum(denom, 1.0e-20)
    stay = np.clip(1.0 - loss / np.maximum(budget, 1.0e-20), 0.0, 1.0)
    too_far = np.maximum(0.0, projection).sum(1) < needed
    stay[too_far] = 0.0
    return stay


def restore_projected(base, proposal, valid, old, threshold):
    from dual_guard import edge_support, changed_support, _propagate

    h, w = valid.shape
    out = proposal.copy(order="C")
    scale = valid.astype(np.float32, order="C")
    source = base.reshape(-1, 3)
    work = out.reshape(-1, 3)
    valid1 = valid.ravel()
    old1 = old.ravel()
    initial = edge_support(out, valid, threshold)
    diff = np.flatnonzero(initial.ravel() != old1)
    history = []
    offsets = np.array([0, 1, w, w + 1])
    u, v = np.triu_indices(4, 1)

    def corners(q):
        r, c = np.divmod(q, w - 1)
        return (r * w + c)[:, None] + offsets

    def lengths(coords):
        return np.linalg.norm(coords[:, u] - coords[:, v], axis=2)

    for _ in range(28):
        if not diff.size:
            break
        history.append(int(diff.size))
        sites = corners(diff)
        keep = old1[diff]
        picked = np.where(keep[:, None, None], work[sites], source[sites]).astype(float)
        dist = lengths(picked)
        # An excluded quad needs one long edge, an included one needs all
        # its edges to meet the limit.
        fixes = np.where(keep[:, None], dist > threshold, dist.argmax(1)[:, None] == np.arange(6))
        row, k = np.nonzero(fixes)
        edges = np.column_stack((sites[row, u[k]], sites[row, v[k]]))
        fraction = retreat(source, work, edges, keep[row], threshold)
        touched, inverse = np.unique(edges.ravel(), return_inverse=True)
        stay = np.ones(len(touched), float)
        np.minimum.at(stay, inverse.ravel(), fraction.ravel())
        change = touched[(stay < 1.0) & np.any(source[touched] != work[touched], axis=1)]
        if not len(change):
            break
        chosen = stay[np.searchsorted(touched, change)]
        a = source[change].astype(float)
        x = work[change].astype(float)
        y = (a + chosen[:, None] * (x - a)).astype(np.float32)
        if np.array_equal(y, work[change]):
            break
        work[change] = y
        scale.ravel()[change] *= chosen.astype(np.float32)
        j, i = np.divmod(change, w)
        rows = j[:, None] + np.array([-1, -1, 0, 0])
        cols = i[:, None] + np.array([-1, 0, -1, 0])
        legal = (rows >= 0) & (rows < h - 1) & (cols >= 0) & (cols < w - 1)
        q = np.unique(np.r_[diff, (rows * (w - 1) + cols)[legal]])
        patch = corners(q)
        ok = valid1[patch].all(1) & (lengths(work[patch].astype(float)) <= threshold).all(1)
        diff = q[ok != old1[q]]
    count = len(history)
    if len(diff):
        target = edge_support(out, valid, threshold)
        history.extend(_propagate(base, out, scale, valid, old, target, threshold))
    final = edge_support(out, valid, threshold) if history else initial
    fallback = not np.array_equal(old, final)
    if fallback:
        out = base.copy()
        scale.fill(0.0)
    return (
        out,
        scale,
        dict(
            history=history,
            local_passes=count,
            attempted=changed_support(old, initial),
            fallback=fallback,
        ),
    )
