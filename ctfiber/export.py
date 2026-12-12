"""Check control-to-line correspondence in a fresh geometry-only export."""

from __future__ import annotations

import math

from .frames import Frame


def control_indices(doc):
    """Return the first exact occurrence of each control in a bounded line.

    VC3D looks up each control from the beginning of its line. It requires
    strictly increasing indices. Our proposals additionally begin and end at
    the outer controls, with no extrapolated tails.
    """

    def point(xs):
        if not (
            isinstance(xs, list)
            and len(xs) == 3
            and all(type(v) in (int, float) and math.isfinite(v) for v in xs)
        ):
            raise ValueError("Expected finite XYZ vertices")
        return tuple(xs)

    vertices, controls = doc["line_points"], doc["control_points"]
    if len(vertices) < 2 or len(controls) < 2:
        raise ValueError("Need a span with two distinct controls")
    first = {}
    for i, vertex in enumerate(vertices):
        first.setdefault(point(vertex), i)
    indices = []
    for control in controls:
        xyz = point(control["position"])
        if xyz not in first:
            raise ValueError("Each control must coincide exactly with a line vertex")
        if indices and first[xyz] <= indices[-1]:
            raise ValueError(
                "A control repeats or is out of order. Split this fiber into open spans"
            )
        indices.append(first[xyz])
    if indices[0] != 0 or indices[-1] != len(vertices) - 1:
        raise ValueError("Use separate open spans bounded by their first and last controls")
    return indices


def proposal(points, clicks, origin=(0, 0, 0), *, grid=Frame()):
    """Export an independent VC3D v4 proposal after checking its L0 coordinates."""
    doc = grid.export(points, clicks, origin)
    control_indices(doc)
    return doc
