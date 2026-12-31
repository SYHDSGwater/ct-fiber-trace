"""Measure support on two final rasters in a shared CT frame.

The charts need not have the same row and column addresses. In the special
extension case, use unchanged samples to avoid two full geometric queries.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from fiber_paths import TraceIndex, _lookup, links, keep_steps, to_high, RADIUS, PITCH
from grid import read
from late_cut import check_parent
from trace_tool import trace_data, offer, validate_output, fingerprint


def matched(lookup, distance, faces):
    ok = np.flatnonzero((faces >= 0).all(1))
    rows = ok[np.argsort(lookup.order[ok])]
    return lookup.order[rows], faces[rows], np.sqrt(distance[rows]) * PITCH


def same_chart(lookup, xyz, old, new, *, verify=False):
    """Use both diagonal minima. Ties prefer the smaller row-major quad ID."""
    if (
        old.dtype != bool
        or new.dtype != bool
        or old.shape != new.shape
        or (old & ~new).any()
        or old.shape != (xyz.shape[0] - 1, xyz.shape[1] - 1)
        or old.size >= 2**31
        or xyz.shape[-1] != 3
        or not np.isfinite(xyz).all()
        or (np.abs(xyz) > 1.0e8).any()
    ):
        raise ValueError("Need increasing eligible cells on a shared coordinate grid")

    def one(mask):
        return _lookup(xyz, mask, lookup.points, lookup.first, lookup.shape, lookup.origin, RADIUS)

    dist, index = one(old)
    original = matched(lookup, dist, index)
    extra = new & ~old
    if not extra.any():
        return original, original
    q, ids = one(extra)
    take = (q < dist) | ((q == dist) & (ids >= 0) & ((index < 0) | (ids < index)))
    index[take] = ids[take]
    dist[take] = q[take]
    final = matched(lookup, dist, index)
    if verify:
        direct = lookup.assign(xyz, new)
        for a, b in zip(direct, final):
            np.testing.assert_array_equal(a, b)
    return original, final


def supported(positions, steps, mask):
    return keep_steps(positions, steps, {"grid": mask})["grid"]


def run(args):
    validate_output(args.dest, args.prior, args.candidate, args.restrict)
    xyz, index, tags, reg = trace_data(args)
    step = links(xyz, index)
    lookup = TraceIndex(xyz)
    a, b = read(args.prior), read(args.candidate)
    if args.extension:
        check_parent(b, a)
        old, after = same_chart(lookup, to_high(b.xyz, reg), a.ok, b.ok, verify=args.verify)
    else:
        old = lookup.assign(to_high(a.xyz, reg), a.ok)
        after = lookup.assign(to_high(b.xyz, reg), b.ok)
    policies = dict(prior=supported(old, step, a.ok), candidate=supported(after, step, b.ok))
    if args.restrict:
        g = read(args.restrict)
        start = supported(lookup.assign(to_high(g.xyz, reg), g.ok), step, g.ok)
        policies = {
            "restricted_" + name: [
                np.intersect1d(t, h, assume_unique=True) for t, h in zip(start, ids)
            ]
            for name, ids in policies.items()
        }
    args.dest.mkdir(parents=True)
    return offer(args.dest, policies, step, index, tags, fingerprint(xyz, index, reg))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("prior", "candidate", "dest"):
        p.add_argument(arg, type=Path)
    how = p.add_mutually_exclusive_group(required=True)
    how.add_argument("--lines", type=Path)
    how.add_argument("--paris4", type=Path)
    p.add_argument(
        "--restrict", type=Path, help="Only steps also supported on this original surface"
    )
    p.add_argument(
        "--extension", action="store_true", help="Check that the second raster only adds sites"
    )
    p.add_argument(
        "--verify", action="store_true", help="For an extension, also repeat the full assignment"
    )
    run(p.parse_args())
