"""Trace fibers between ordered clicks using only local CT data."""

from __future__ import annotations

import argparse
import time
import numpy as np

from .api import trace_chain
from .io import open_volume, write_new_json
from .frames import Frame, frame_options
from .export import proposal


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("volume", help="ZYX .tif/.tiff, .npy or 3-D Zarr array")
    p.add_argument("output", help="New file for VC3D v4 fiber JSON")
    p.add_argument(
        "--learned",
        action="store_true",
        help="Also use the bundled CT crop model within its training range",
    )
    p.add_argument(
        "--origin",
        type=float,
        nargs=3,
        default=(0, 0, 0),
        metavar=("Z", "Y", "X"),
        help="ZYX of [0,0,0] in the full array at the working resolution",
    )
    frame_options(p)
    p.add_argument(
        "--between",
        type=int,
        nargs=2,
        metavar=("FIRST", "LAST"),
        help="Only process this inclusive range of 1-based controls",
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--point",
        type=float,
        nargs=3,
        action="append",
        metavar=("Z", "Y", "X"),
        help="A local ZYX position. Supply once per click, in order",
    )
    group.add_argument("--controls", help="Read global XYZ controls from a VC3D fiber JSON")
    return p


def main():
    p = parser()
    args = p.parse_args()
    try:
        if not np.isfinite(args.origin).all():
            raise ValueError("Expected a finite origin")
        frame = Frame(args.base_step, args.volume_id)
        if args.between and not args.controls:
            raise ValueError("Use --between together with --controls")
        im = open_volume(args.volume)
        if args.controls:
            clicks, tags = frame.controls(args.controls, args.origin)
            if args.between:
                a, b = args.between
                if not 1 <= a < b <= len(clicks):
                    raise ValueError("Expected FIRST < LAST within the controls")
                clicks, tags = clicks[a - 1 : b], tags[a - 1 : b - 1]
            if any("gap" in t for t in tags):
                raise ValueError("Cannot fill a tagged gap. Trace only the verified spans")
        else:
            clicks = np.asarray(args.point)
        start = time.perf_counter()
        points, spans = trace_chain(im, clicks, learned=args.learned)
        elapsed = time.perf_counter() - start
        write_new_json(args.output, proposal(points, clicks, args.origin, grid=frame))
        print(f"{len(spans)} spans, {len(points)} vertices, {1000*elapsed:.1f} ms")
        for i, span in enumerate(spans, start=1):
            if span.fallback:
                print(f"Inspect span {i}. Used a straight line ({span.fallback}).")
            if span.score is not None:
                mode = "combined" if span.learned_score is not None else "registration"
                print(f"Span {i} · {mode} · link score {span.score:.2f}")
        print("Inspect the curve against the CT before using it as a constraint.")
    except (OSError, ValueError, TypeError, KeyError, ImportError, OverflowError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
