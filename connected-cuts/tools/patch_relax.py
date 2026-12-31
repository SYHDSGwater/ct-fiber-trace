"""Optional on-surface refinement after a local patch declined.

Only vary new interior addresses, inside the same input squares. The loss is a
proposal heuristic. An independently evaluated certificate decides acceptance.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from chart_certificate import UNIT

TARGET = 1.235


def scale_penalty(points, pitch):
    """Squared distance to a singular value interval on both splits and gradient."""
    h, w = points.shape[:2]
    df = np.zeros_like(points, dtype=np.float64)
    across = np.diff(points, axis=1) * pitch
    down = np.diff(points, axis=0) * pitch
    loss = 0.0
    for r in [0, 1]:
        for c in [0, 1]:
            a = across[r : r + h - 1]
            b = down[:, c : c + w - 1]
            s = np.sum(a * a, axis=2)
            t = np.sum(b * b, axis=2)
            discriminant = np.sqrt((s - t) ** 2 + 4.0 * np.sum(a * b, axis=2) ** 2)
            active = (s + t + discriminant > 2 * TARGET**2) | (
                s + t - discriminant < 2.0 / TARGET**2
            )
            if not active.any():
                continue
            iy, ix = np.nonzero(active)
            m = np.stack([a[active], b[active]], axis=2)
            left, values, right = np.linalg.svd(m, full_matrices=False)
            gap = values - np.clip(values, 1.0 / TARGET, TARGET)
            loss += float(np.sum(gap**2))
            deriv = (left * gap[:, None, :]) @ right * (2.0 * pitch)
            df[iy + r, ix + 1] += deriv[:, :, 0]
            df[iy + r, ix] -= deriv[:, :, 0]
            df[iy + 1, ix + c] += deriv[:, :, 1]
            df[iy, ix + c] -= deriv[:, :, 1]
    return loss, df


def fixed(shape, k):
    lock = np.zeros(shape, bool)
    lock[::k, ::k] = True
    lock[[0, -1]] = True
    lock[:, [0, -1]] = True
    return lock


def containing(mask, uv):
    tiles = np.empty_like(uv)
    for i, (x, y) in enumerate(uv.tolist()):
        u, f = divmod(x, UNIT)
        v, g = divmod(y, UNIT)
        options = [
            (a, b)
            for a in ([u] if f else [u, u - 1])
            for b in ([v] if g else [v, v - 1])
            if 0 <= a < mask.shape[1] and 0 <= b < mask.shape[0] and mask[b, a]
        ]
        if not options:
            raise ValueError("Address outside input squares")
        tiles[i] = options[0]
    return tiles


def adjustment_ok(new, uv, reference, points, prior, k, pitch):
    lock = fixed(uv.shape[:2], k)
    if not np.array_equal(uv[lock], reference[lock]):
        raise ValueError("A coarse or boundary location moved")
    delta = uv[~lock] - reference[~lock]
    if np.any(np.abs(delta) * 8 * k > UNIT):
        raise ValueError("Excess address motion")
    start = containing(new, reference[~lock]) * UNIT
    local = uv[~lock] - start
    if (local < 0).any() or (local > UNIT).any():
        raise ValueError("Left input square")
    amount = np.linalg.norm(points.astype(float) - prior.astype(float), axis=-1).max()
    if float(amount) * pitch * k > 0.125:
        raise ValueError("Excess position motion")
    return float(amount)


def refine(source, new, before, uv, k, pitch):
    if k not in (2, 4):
        raise ValueError("Refine a twofold or fourfold trial")
    free = ~fixed(uv.shape[:2], k)
    current = uv[free]
    if not len(current):
        raise ValueError("No free addresses")
    tile = containing(new, current)
    u, v = tile.T
    a = source[v, u].astype(float)
    b = source[v, u + 1].astype(float)
    c = source[v + 1, u].astype(float)
    d = source[v + 1, u + 1].astype(float)
    gap = d - b - c + a
    local = current / UNIT - tile
    delta = 0.125 / k
    limits = np.stack([np.maximum(-local, -delta), np.minimum(1.0 - local, delta)], axis=-1)
    first = np.zeros_like(local).ravel()

    def fun(params):
        coords = params.reshape(-1, 2) + local
        x = coords[:, 0, None]
        y = coords[:, 1, None]
        far = (x + y > 1.0).astype(float)
        p = a + x * (b - a) + y * (c - a) + np.maximum(0.0, x + y - 1.0) * gap
        value = before.astype(np.float64)
        value[free] = p
        result, grad = scale_penalty(value, k * pitch)
        reg = 1.0e-5 * (k * pitch) ** 2
        changed = p - before[free]
        result += reg * float(np.sum(changed * changed))
        g = grad[free] + 2.0 * reg * changed
        jx = b - a + far * gap
        jy = c - a + far * gap
        return result, np.stack([np.sum(g * jx, axis=1), np.sum(g * jy, axis=1)], axis=1).ravel()

    initial = fun(first)[0]
    ans = minimize(
        fun,
        first,
        jac=True,
        method="L-BFGS-B",
        bounds=limits.reshape(-1, 2),
        options=dict(maxiter=64, ftol=1.0e-13, gtol=1.0e-10),
    )
    if not np.isfinite(ans.x).all():
        raise ValueError("Non-finite proposal")
    out = uv.copy()
    out[free] += np.rint(UNIT * ans.x.reshape(-1, 2)).astype(np.int64)
    return out, dict(
        start=initial, end=float(ans.fun), iterations=int(ans.nit), converged=bool(ans.success)
    )
