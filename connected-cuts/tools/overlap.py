"""Check possible spatial overlap between the changed parts of two grid cuts.

For each changed, bounded quad, price three interior samples of each triangle
in each of both diagonal splits. Compare each to the nearest triangle of the
other cut under the same split. This is a finite sample of geometric distance.
It cannot identify papyrus, text or which side of a sheet a point lies on.
"""

from __future__ import annotations
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from strip_cost import cells


@njit(inline="always")
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(inline="always")
def sub(p, q):
    return (p[0] - q[0], p[1] - q[1], p[2] - q[2])


@njit(inline="always")
def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@njit(inline="always")
def segment(p, a, b):
    v = sub(b, a)
    u = sub(p, a)
    s = dot(v, v)
    t = min(1.0, max(0.0, dot(u, v) / s)) if s > 0 else 0.0
    q = (u[0] - t * v[0], u[1] - t * v[1], u[2] - t * v[2])
    return dot(q, q)


@njit
def distance2(p, a, b, c):
    # The signs of the oriented edge planes test projection onto the face.
    n = cross(sub(b, a), sub(c, a))
    den = dot(n, n)
    if (
        den > 0
        and dot(cross(sub(b, a), sub(p, a)), n) >= 0
        and dot(cross(sub(c, b), sub(p, b)), n) >= 0
        and dot(cross(sub(a, c), sub(p, c)), n) >= 0
    ):
        value = dot(n, sub(p, a))
        return value * value / den
    return min(segment(p, a, b), segment(p, b, c), segment(p, c, a))


@njit
def positions(xyz, qids):
    out = np.zeros((len(qids), 3), np.float64)
    radius = np.zeros(len(qids), np.float64)
    w = xyz.shape[1] - 1
    for k in range(len(qids)):
        i = qids[k] // w
        j = qids[k] % w
        for d in range(3):
            s = 0.0
            for a in range(2):
                for b in range(2):
                    s += float(xyz[i + a, j + b, d])
            out[k, d] = s * 0.25
        r = 0.0
        for a in range(2):
            for b in range(2):
                t = sub(xyz[i + a, j + b], out[k])
                r = max(r, dot(t, t))
        radius[k] = np.sqrt(r)
    return out, radius


@njit
def _corners(xyz, ids, k, out):
    i = ids[k] // (xyz.shape[1] - 1)
    j = ids[k] % (xyz.shape[1] - 1)
    for a in range(4):
        for d in range(3):
            out[a, d] = xyz[i + a // 2, j + a % 2, d]


@njit
def _scan(xyz, ids, points, radii, which, others, neighbors, starts, high2, draws):
    weights = draws[0, 0]
    order = np.array([[0, 1, 3], [0, 3, 2], [0, 1, 2], [1, 3, 2]], np.int32)
    accum = np.zeros((2, len(high2)), np.float64)
    hit = np.empty((4, len(weights)), np.float64)
    ab = np.empty((4, 3), np.float64)
    cd = np.empty((4, 3), np.float64)
    x = np.empty((4, len(weights), 3), np.float64)
    total = 0.0
    for j in range(len(which)):
        m = which[j]
        _corners(xyz, ids, m, ab)
        hit[:] = 1.0e100
        for k in range(4):
            weights = draws[0, 0] if draws.shape[1] == 1 else draws[j, k]
            for v in range(len(weights)):
                for d in range(3):
                    x[k, v, d] = (
                        weights[v, 0] * ab[order[k, 0], d]
                        + weights[v, 1] * ab[order[k, 1], d]
                        + weights[v, 2] * ab[order[k, 2], d]
                    )
        for i in range(starts[j], starts[j + 1]):
            t = neighbors[i]
            if not others[t]:
                continue
            sep = sub(points[m], points[t])
            radius = radii[m] + radii[t] + np.sqrt(high2[-1])
            if dot(sep, sep) > radius * radius + 1.0e-7:
                continue
            _corners(xyz, ids, t, cd)
            for k in range(4):
                a = k // 2 * 2
                for v in range(len(weights)):
                    p = x[k, v]
                    err = sub(p, points[t])
                    r = radii[t] + np.sqrt(min(hit[k, v], high2[-1]))
                    if dot(err, err) > r * r + 1.0e-7:
                        continue
                    for u in range(a, a + 2):
                        cur = distance2(p, cd[order[u, 0]], cd[order[u, 1]], cd[order[u, 2]])
                        if cur < hit[k, v]:
                            hit[k, v] = cur
        for k in range(4):
            a, b, c = ab[order[k, 0]], ab[order[k, 1]], ab[order[k, 2]]
            n = cross(sub(b, a), sub(c, a))
            area = 0.25 * np.sqrt(dot(n, n))
            total += area
            for v in range(len(weights)):
                for threshold in range(len(high2)):
                    if hit[k, v] > high2[threshold]:
                        accum[k // 2, threshold] += area / len(weights)
    return total, accum


DEFAULT = np.array([[4, 1, 1], [1, 4, 1], [1, 1, 4]], np.float64) / 6.0


def bounded(s, shape):
    inside = s.valid.copy()
    for i, n in enumerate(shape[::-1]):
        inside &= (s.xyz[..., i] >= 0.0) & (s.xyz[..., i] < float(n) - 1.0)
    return cells(inside) & s.ok


def uniform_weights(rng, n, m):
    # Reflect a pair of uniform unit-square coordinates into a unit triangle.
    uv = rng.random((n, 4, m, 2))
    over = uv.sum(3) > 1.0
    uv[over] = 1.0 - uv[over]
    return np.concatenate((uv, 1.0 - uv.sum(3, keepdims=True)), axis=3)


def contrast(
    s, old, new, shape, pitch_um, radii_um=(10, 20, 40, 80), weights=DEFAULT, *, draws=0, seed=0
):
    """Use fixed quadrature by default. For sampling uncertainty use draws>0.

    Each changed triangle in each diagonal receives its own uniform samples.
    A union bound over the radii and Hoeffding's inequality bound the four net
    area integration errors simultaneously, conditional on independent draws
    and fixed surfaces. Squaring each whole quad weight is conservative for
    the sum of squares of the four smaller triangle weights in that quad.
    """
    if type(draws) != int or not 0 <= draws <= 512:
        raise ValueError("Use zero to 512 samples per triangle")
    rng = np.random.default_rng(seed)
    if not np.isfinite(pitch_um) or pitch_um <= 0:
        raise ValueError("Invalid pitch")
    band = np.array(radii_um, float)
    if (
        not len(band)
        or not np.isfinite(band).all()
        or not (band > 0).all()
        or np.any(np.diff(band) <= 0)
    ):
        raise ValueError("Specify ascending positive distances in micrometres")
    if (
        weights.ndim != 2
        or weights.shape[1] != 3
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.allclose(weights.sum(1), 1.0)
    ):
        raise ValueError("Invalid sample weights")
    inside = bounded(s, shape)
    eligible = (old | new) & inside
    ids = np.flatnonzero(eligible)
    p = old.ravel()[ids]
    q = new.ravel()[ids]
    if np.any(p != q):
        points, radii = positions(s.xyz, ids)
        tree = cKDTree(points)
        limit = band[-1] / pitch_um + float(radii.max()) + 1.0e-6

    def directed(mask, target):
        chosen = np.flatnonzero(mask & ~target)
        integral = np.zeros((2, len(band)), float)
        total = 0.0
        for begin in range(0, len(chosen), 1024):
            m = chosen[begin : begin + 1024]
            # A triangle lies inside the ball around its quad center because
            # the ball is convex and contains the four corners. This radius
            # therefore includes every opposing quad within the tested band.
            query = tree.query_ball_point(points[m], radii[m] + limit, return_sorted=False)
            starts = np.r_[0, np.cumsum([len(v) for v in query], dtype=np.int64)]
            other = np.concatenate(query).astype(np.int64, copy=False)
            sample = uniform_weights(rng, len(m), draws) if draws else weights[None, None, :, :]
            amount, value = _scan(
                s.xyz, ids, points, radii, m, target, other, starts, (band / pitch_um) ** 2, sample
            )
            integral += value
            total += amount
        counted = float(s.area.ravel()[ids[chosen]].sum())
        if abs(counted - total) > max(1.0e-6, 1.0e-9 * total):
            raise ArithmeticError("Area accounting changed")
        if np.any(np.diff(integral, axis=1) > 1.0e-8):
            raise ArithmeticError("Non-monotone distance count")
        return dict(
            quads=len(chosen),
            gross_vx2=counted,
            beyond_vx2=integral.sum(0).tolist(),
            split_contribution_vx2=integral.tolist(),
        )

    kept = directed(q, p)
    dropped = directed(p, q)
    scale = pitch_um * pitch_um * 1.0e-8
    error = {}
    if draws:
        wt = s.area.ravel()[ids[p != q]] * scale
        square = float((wt * wt).sum()) / draws
        error = dict(
            seed=seed,
            independent_draws=draws,
            squared_weight_upper_cm4=square,
            integration_error95_cm2=float(np.sqrt(0.5 * square * np.log(2 * len(band) / 0.05))),
        )
    return dict(
        added=kept,
        omitted=dropped,
        thresholds_um=list(radii_um),
        samples_per_triangle=draws or len(weights),
        **error,
        net_beyond_cm2=((np.array(kept["beyond_vx2"]) - dropped["beyond_vx2"]) * scale).tolist(),
        net_cm2=(kept["gross_vx2"] - dropped["gross_vx2"]) * scale,
    )
