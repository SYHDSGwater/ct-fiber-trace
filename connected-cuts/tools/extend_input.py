"""Two flatboi inputs sharing an identical stride-four sample grid."""

from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from strip_cost import above, cleanup, cells, CROSS

STRIDE = 4


def vertices(quad):
    v = np.zeros((quad.shape[0] + 1, quad.shape[1] + 1), bool)
    v[:-1, :-1] |= quad
    v[1:, :-1] |= quad
    v[:-1, 1:] |= quad
    v[1:, 1:] |= quad
    return v


def pre_guard(g, prior, added, union):
    """Only withdraw proposals. No new long complete faces or union-pair exposure."""
    full = cells(prior | added)
    base = cells(prior)
    long = full & ~base & ~g.ok
    added = added & ~vertices(long)
    before = base & g.ok
    now = cells(prior | added) & g.ok
    prior_hit = before.ravel()[union].all(1)
    extra = now.ravel()[union].all(1) & ~prior_hit
    if extra.any():
        bad = np.zeros_like(g.ok)
        bad.flat[union[extra].ravel()] = True
        added &= ~vertices(bad & ~before)
    # A removal can detach an island. Only keep new cells connected by edges.
    working = prior | added
    accepted = ndi.binary_propagation(before, structure=CROSS, mask=cells(working) & g.ok)
    final = prior | (added & vertices(accepted))
    # A full quad may also form incidentally among surviving vertices.
    # It must still have an existing edge path or the additions are withdrawn.
    while True:
        actual = cells(final) & g.ok
        connected = ndi.binary_propagation(before, structure=CROSS, mask=actual)
        islands = actual & ~connected
        if not islands.any():
            break
        old = final.sum()
        final &= ~(vertices(islands) & ~prior)
        if final.sum() >= old:
            raise ArithmeticError("Detached input island")
    if (cells(final) & ~base & ~g.ok).any() or (actual.ravel()[union].all(1) & ~prior_hit).any():
        raise ArithmeticError("Input guard violated")
    growth = final & ~prior
    growth &= vertices(actual & ~before)
    out = prior | growth
    if not np.array_equal(cells(out) & g.ok, actual):
        raise ArithmeticError("Lost cell during pruning")
    return out, dict(
        original_union_pairs=int(prior_hit.sum()),
        blocked_pairs=int(extra.sum()),
        blocked_long_quads=int(long.sum()),
        added_vertices=int(growth.sum()),
        added_quads=int((actual & ~before).sum()),
    )


def expand(g, cut, union):
    if cut.shape != g.valid.shape or cut.dtype != bool or (cut & ~g.valid).any():
        raise ValueError("Expected a mask-only cut of this source")
    ok = above(g)
    regular, empty = cleanup(ok & ~cut, 3)
    if empty or not (cells(regular) & g.ok).any():
        raise ValueError("Need a nonempty cleaned strip")
    eligible = ndi.binary_erosion(ok, CROSS, iterations=3) & ~cut
    eligible[::STRIDE, ::STRIDE] = regular[::STRIDE, ::STRIDE]
    if (regular & ~eligible).any():
        raise ArithmeticError("Unexpected erosion")
    reached = ndi.binary_dilation(regular, CROSS, iterations=4, mask=eligible)
    proposed = reached & ~regular
    expanded, data = pre_guard(g, regular, proposed, union)
    if (
        (expanded & ~eligible).any()
        or (regular & ~expanded).any()
        or not np.array_equal(regular[::STRIDE, ::STRIDE], expanded[::STRIDE, ::STRIDE])
    ):
        raise ArithmeticError("Decimation support changed")
    data.update(
        original_sites=int(regular.sum()), initial_candidates=int(proposed.sum()), stride=STRIDE
    )
    return regular, expanded, data


def masked(g, valid):
    x = np.ascontiguousarray(g.xyz.copy())
    x[~valid] = -1.0
    return x


def alignment(a, b, scale_a, scale_b):
    if a.valid.shape != b.valid.shape or not np.array_equal(scale_a, scale_b):
        return dict(ok=False, reason="Raster extent or scale changed")
    common = a.valid & b.valid
    if not common.any():
        return dict(ok=False, reason="No common samples")
    delta = np.linalg.norm(a.xyz[common].astype(float) - b.xyz[common], axis=1)
    remaining = float(common.sum() / a.valid.sum())
    close = float((delta <= 0.01).mean())
    ok = remaining >= 0.999 and close >= 0.999
    return dict(
        ok=bool(ok),
        reason="pass" if ok else "Incompatible registrations",
        old_retained=remaining,
        within_tolerance=close,
        over_tolerance=int((delta > 0.01).sum()),
        changed=int((delta > 0.0).sum()),
        changed_over_one=int((delta > 1.0).sum()),
        max_move=float(delta.max()),
        extra=int((b.valid & ~a.valid).sum()),
    )
