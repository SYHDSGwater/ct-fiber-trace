"""A checkable area lower bound for cuts that keep all surviving coordinates.

For each transverse contact, at least one incident quad must be absent.
Packing integer charges on these edges cannot overstate lost area if the
charge incident to a quad does not exceed its original area. The certificate
uses integer lower/upper enclosures of the exact float32 geometry and no
optimality assertion. Counts apply to the measured tessellations only.
"""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from grid import read, conflicts

UNIT = 1000000


def difference(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def floor_part(a, b, c, divisor):
    x, y, z = difference(b, a)
    u, v, w = difference(c, a)
    square = (y * w - z * v) ** 2 + (z * u - x * w) ** 2 + (x * v - y * u) ** 2
    return math.isqrt(square * (UNIT**2)) // divisor


def enclose(grid, which):
    """Bound each quad's area, averaging the two diagonal choices.

    Convert binary32 coordinates to exact integers with a common power-of-two
    scale. Each triangle contributes one quarter of a cross-product length.
    Floor each contribution, so the error is strictly below four units per
    quad. Python integers avoid overflow in cross products and square roots.
    """
    h, w = grid.valid.shape
    rows, cols = np.nonzero(which)
    ids = rows * w + cols
    all_idx = np.column_stack((ids, ids + 1, ids + w, ids + w + 1))
    vertices, lookup = np.unique(all_idx.ravel(), return_inverse=True)
    data = grid.xyz.reshape(-1, 3)[vertices].astype(np.float64)
    # The two published cases need a small exponent. Reject unexpected inputs.
    for k in range(63):
        scaled = np.ldexp(data, k)
        if np.array_equal(scaled, np.rint(scaled)):
            break
    else:
        raise ValueError("Denominator outside the tested coordinate range")
    if np.max(abs(scaled)) >= 2**53:
        raise ValueError("Scaled values too large")
    positions = scaled.astype(np.int64).tolist()
    div = 4 * (1 << k) ** 2

    def areas():
        for i, j, k1, l in lookup.reshape(-1, 4).tolist():
            a, b, c, d = positions[i], positions[j], positions[k1], positions[l]
            yield (
                floor_part(a, b, c, div)
                + floor_part(b, d, c, div)
                + floor_part(a, b, d, div)
                + floor_part(a, d, c, div)
            )

    low = np.fromiter(areas(), np.int64, count=len(ids))
    if (low < 0).any() or int(low.max()) * len(low) > 2**62:
        raise OverflowError()
    lo = np.zeros(grid.area.size, np.int64)
    lo[which.ravel()] = low
    hi = sum(map(int, low)) + 4 * len(low)
    observed = grid.area[which] * UNIT
    if (observed < low - 0.0001).any() or (observed > low + 4.0001).any():
        raise ArithmeticError("Independent area accounting differs from bounds")
    return lo, hi, k


def check_integer_dual(ids, charge, capacity):
    if (
        ids.ndim != 2
        or ids.shape != (len(charge), 2)
        or not len(ids)
        or np.any(ids[:, 0] == ids[:, 1])
        or charge.dtype != np.int64
        or np.any(charge < 0)
    ):
        raise ValueError("Invalid edge charge")
    if sum(map(int, charge)) * 2 >= 2**63:
        raise OverflowError()
    used = np.zeros_like(capacity)
    np.add.at(used, ids[:, 0], charge)
    np.add.at(used, ids[:, 1], charge)
    if np.any(used > capacity):
        raise ArithmeticError("Overdrawn quad")
    return sum(map(int, charge))


def dual(ids, capacity):
    free = capacity.copy()
    greedy = np.empty(len(ids), np.int64)
    for i, (p, q) in enumerate(ids.tolist()):
        amount = min(free[p], free[q])
        free[p] -= amount
        free[q] -= amount
        greedy[i] = amount
    if len(ids) > 20000:
        return greedy, "integer greedy"
    # Solve only to suggest a feasible allocation. Round down, repair any
    # overdraft and validate entirely using integers before reporting.
    vert, rev = np.unique(ids.ravel(), return_inverse=True)
    mat = csr_matrix(
        (np.ones(len(rev)), (rev, np.repeat(np.arange(len(ids)), 2))), shape=(len(vert), len(ids))
    )
    result = linprog(-np.ones(len(ids)), A_ub=mat, b_ub=capacity[vert] / UNIT, method="highs")
    if not result.success:
        return greedy, "integer greedy"
    suggested = np.floor(np.maximum(result.x, 0.0) * UNIT).astype(np.int64)
    exact = np.zeros(len(ids), np.int64)
    free = capacity.copy()
    for i, (p, q) in enumerate(ids.tolist()):
        amount = min(suggested[i], free[p], free[q])
        free[p] -= amount
        free[q] -= amount
        exact[i] = amount
    return (
        (exact, "rounded linear program")
        if sum(exact) > sum(greedy)
        else (greedy, "integer greedy")
    )


def prove(surface, trace, component):
    s = read(surface, trace)
    pairs = conflicts(trace, s)
    if component not in s.core:
        raise ValueError("This label is outside the area core")
    inside = s.labels == component
    selected = pairs[inside.ravel()[pairs].all(axis=1)]
    if not len(selected):
        raise ValueError("No component-internal pairs")
    lo, hi, k = enclose(s, inside)
    charges, how = dual(selected, lo)
    lower = check_integer_dual(selected, charges, lo)
    # Material lost is at least the packing divided by the largest possible
    # area. To exclude the 90% core gate compare integers, not formatted text.
    return dict(
        component=int(component),
        positive_area_rank=int(np.flatnonzero(s.core == component)[0] + 1),
        core_size=len(s.core),
        quads=int(inside.sum()),
        conflicts=len(selected),
        nonzero_charges=int((charges > 0).sum()),
        denominator_exponent=k,
        all_input_vertices_positive_z=bool(np.all(s.xyz[..., 2][s.valid] > 0.0)),
        units_per_voxel_squared=UNIT,
        component_area_upper=hi,
        chargemethod=how,
        lost_area_lower=lower,
        strict_margin=10 * lower - hi,
        must_lose_fraction_at_least=lower / hi,
        upper_bound_on_largest_retained_fraction=1.0 - lower / hi,
        excludes_ninety_percent=bool(10 * lower > hi),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("component", type=int)
    print(json.dumps(prove(**vars(parser.parse_args())), indent=2))
