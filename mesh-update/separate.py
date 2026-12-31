"""Try a small geometry-only correction at residual triangle intersections.

No CT intensities or evaluation points enter the optimization. A result is
returned only after a full screen of the stored coordinates. The analytic
derivatives are for one active separating axis at a time. They are subgradient
choices at ties. An optimizer stopping is not an acceptance criterion.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def separation(points):
    """Max signed gap and its derivative for pairs of nonadjacent triangles."""
    x = points - points[:, :1, :1]
    n = len(x)
    z = np.arange(n)
    edge = np.roll(x, -1, axis=2) - x
    normal = np.cross(edge[:, :, 0], edge[:, :, 1])
    ea, eb = edge[:, 0], edge[:, 1]
    axis = np.concatenate(
        [
            normal,
            np.cross(ea[:, :, None], eb[:, None]).reshape(n, 9, 3),
            np.cross(normal[:, :, None], edge).reshape(n, 6, 3),
        ],
        axis=1,
    )
    mag = np.linalg.norm(axis, axis=2)
    unit = axis / np.maximum(mag[:, :, None], 1.0e-15)
    projected = np.einsum("nsq,nkq->nsk", x.reshape(n, 6, 3), unit)
    p, q = projected[:, :3], projected[:, 3:]
    ab = p.min(1) - q.max(1)
    ba = q.min(1) - p.max(1)
    best = np.maximum(ab, ba)
    best[mag <= 1.0e-12] = -np.inf
    k = best.argmax(1)
    gap = best[z, k]
    if not np.isfinite(gap).all():
        raise ArithmeticError("Degenerate pair in separation objective")
    sign = np.where(ab[z, k] >= ba[z, k], 1.0, -1.0)[:, None]
    dv = unit[z, k]
    i = (p[z, :, k] * sign).argmin(1)
    j = (q[z, :, k] * sign).argmax(1)
    grad = np.zeros_like(x)
    grad[z, 0, i] = sign * dv
    grad[z, 1, j] = -sign * dv
    # Reverse-mode derivative of the selected normalized axis.
    g = ((x[z, 0, i] - x[z, 1, j]) * sign - gap[:, None] * dv) / mag[z, k, None]
    gn = np.zeros_like(normal)
    ge = np.zeros_like(edge)
    r = z[k < 2]
    gn[r, k[r]] = g[r]
    r = z[(k >= 2) & (k < 11)]
    u, v = np.divmod(k[r] - 2, 3)
    ge[r, 0, u] += np.cross(eb[r, v], g[r])
    ge[r, 1, v] += np.cross(g[r], ea[r, u])
    r = z[k >= 11]
    side, u = np.divmod(k[r] - 11, 3)
    gn[r, side] += np.cross(edge[r, side, u], g[r])
    ge[r, side, u] += np.cross(g[r], normal[r, side])
    ge[:, :, 0] += np.cross(edge[:, :, 1], gn)
    ge[:, :, 1] += np.cross(gn, edge[:, :, 0])
    grad += np.roll(ge, 1, axis=2) - ge
    return gap, grad


def _at_faces(x):
    return np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])


def distortion(points, normal0):
    """Interior margins aid convergence but never replace the external screen."""
    n = _at_faces(points)
    size = np.maximum(np.linalg.norm(n, axis=1), 1.0e-12)
    initial = np.maximum(np.linalg.norm(normal0, axis=1), 1.0e-12)
    ratio = size / initial
    cos = dot(n, normal0) / (size * initial)
    bad = np.minimum(cos - 0.505, 0.0)
    far = ratio - np.clip(ratio, 0.254, 3.98)
    gn = (
        bad[:, None] * (normal0 / (size * initial)[:, None] - (cos / size**2)[:, None] * n)
        + far[:, None] * n / (size * initial)[:, None]
    )
    g1 = np.cross(points[:, 2] - points[:, 0], gn)
    g2 = np.cross(gn, points[:, 1] - points[:, 0])
    return np.sum(bad * bad + far * far), 2.0 * np.stack([-g1 - g2, g1, g2], axis=1)


def make_problem(
    x0,
    reference,
    active,
    face_ids,
    pair_ids,
    close_ids,
    step,
    limit,
    *,
    gap_margin=0.02,
    edge_constraint=None,
    regularization=1.0e-5,
):
    """Compress the optimizer input to a small local set of constraints."""
    candidates = np.unique(
        np.concatenate([active, face_ids.ravel(), pair_ids.ravel(), close_ids.ravel()])
    )
    ix, ff, pp, cc = [
        np.searchsorted(candidates, ids) for ids in (active, face_ids, pair_ids, close_ids)
    ]
    # Use four optimization units per grid step.
    unit = step / 4.0
    start = x0[candidates].astype(float) / unit
    ref = reference[candidates].astype(float) / unit
    na = _at_faces(ref[ff])
    # Tiny buffer for the optional step and export rounding.
    margin = float(gap_margin)
    max_delta = 0.998
    cutoff = None if limit is None else limit / unit

    def evaluate(v):
        d = v.reshape(-1, 3)
        p = start.copy()
        p[ix] += d
        g = np.zeros_like(p)
        gap, derivative = separation(p[pp])
        w = np.minimum(gap - margin, 0.0)
        value = w @ w
        np.add.at(g, pp, (2.0 * w)[:, None, None, None] * derivative)
        quality, gradient = distortion(p[ff], na)
        value += 10.0 * quality
        np.add.at(g, ff, 10.0 * gradient)
        if len(cc):
            disp = p[cc[:, 0]] - p[cc[:, 1]]
            dist = np.maximum(np.linalg.norm(disp, axis=1), 1e-12)
            near = np.minimum(dist - 2.805, 0.0)
            value += 3.0 * (near @ near)
            push = ((6.0 * near) / dist)[:, None] * disp
            np.add.at(g, cc[:, 0], push)
            np.add.at(g, cc[:, 1], -push)

        def sphere(delta, radius):
            sizes = np.maximum(np.linalg.norm(delta, axis=1), 1e-12)
            cost = np.maximum(sizes - radius, 0.0)
            return 5.0 * (cost @ cost), ((10.0 * cost) / sizes)[:, None] * delta

        if edge_constraint is not None:
            e, sign, threshold = edge_constraint
            delta = p[e[:, 0]] - p[e[:, 1]]
            diff = np.maximum(np.linalg.norm(delta, axis=1), 1.0e-12)
            penalty = np.maximum((diff - threshold) * sign + 0.001, 0.0)
            value += 2.0 * (penalty @ penalty)
            edgegrad = ((4.0 * penalty * sign) / diff)[:, None] * delta
            np.add.at(g, e[:, 0], edgegrad)
            np.add.at(g, e[:, 1], -edgegrad)
        loss, grad = sphere(d, max_delta)
        value += loss
        grad += g[ix]
        if cutoff is not None:
            loss, deriv = sphere(p[ix] - ref[ix], max(0.0, cutoff - 0.002))
            value += loss
            grad += deriv
        value += regularization * (v @ v)
        grad += 2.0 * regularization * d
        return value, grad.ravel()

    return evaluate


def _indices(pairs):
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


@dataclass
class Attempt:
    points: np.ndarray
    moved: np.ndarray
    summary: dict
