"""Use a selected omission mask after original-boundary cleanup, before resampling.

The source must be the uncut strip and the cut must be its saved, coordinate-
preserving derivative. Revisit this choice if erosion around every hole is
required in the downstream workflow. Compare the cleaned support in CT first.
"""

import argparse
import time
from pathlib import Path
import numpy as np

from component_cut import export
from fast_census import pairs_for
from finish import correct_flat, run_engine
from grid import read, retained
from run_cut import check_written, dump
from strip_cost import above, cells, cleanup


def check_parent(g, t):
    if g.valid.shape != t.valid.shape or np.any(t.valid & ~g.valid):
        raise ValueError("Expected a cut of this grid without added sites")
    if not np.array_equal(t.xyz[t.valid], g.xyz[t.valid]):
        raise ValueError("The cut moved vertices. Use the exact original and its mask-only cut.")
    missing = g.valid & ~t.valid
    if not np.array_equal(retained(g, missing), t.ok):
        raise ValueError("Support disagreement")
    return missing


def compare(g, missing):
    original = above(g)
    first, empty1 = cleanup(original, 3)
    early, empty2 = cleanup(original & ~missing, 3)
    if empty1 or empty2:
        raise ValueError("Empty component after shrinking")
    late = first & ~missing

    def row(v):
        q = cells(v) & g.ok
        return dict(vertices=int(v.sum()), quads=int(q.sum()), area=float(g.area[q].sum()))

    record = dict(early=row(early), late=row(late), boundary_only=row(first))
    if not record["late"]["quads"]:
        raise ValueError("Late strip has no complete eligible quads")
    return g.valid & ~late, record


def apply_order(source, cut, dest, kernel, workers=4, flatboi=None, appimage=None):
    start = time.monotonic()
    source, cut, dest, kernel = map(lambda x: Path(x).resolve(), (source, cut, dest, kernel))
    if dest.exists() or any(dest.is_relative_to(x) for x in (source, cut)):
        raise FileExistsError("Use a fresh destination outside both inputs")
    if flatboi is not None and appimage is not None:
        raise ValueError("Choose a single executable")
    if not 1 <= workers <= 16:
        raise ValueError("Choose 1 to 16 threads")
    g, t = read(source), read(cut)
    applied = check_parent(g, t)
    residual, check = pairs_for(t, workers, kernel)
    if len(residual):
        raise ValueError("Supplied cut has unresolved contacts")
    del t
    omitted, report = compare(g, applied)
    folder = export(
        source,
        dest / "before-flat",
        g,
        omitted,
        dict(rule="erode original and keep largest, then apply selected mask"),
    )
    # Independent recensus on this written input. It is a subset of the clean cut.
    review = check_written(g, folder, omitted, residual, kernel, workers)
    if review["measured"]["quads"] != report["late"]["quads"]:
        raise ArithmeticError("Wrong serialized strip")
    report.update(cut_check=check, late_check=review, final_surface="before-flat/review-cut.tifxyz")
    if flatboi is not None or appimage is not None:
        raw = dest / "resampled.tifxyz"
        report["seconds_flatboi"] = run_engine(
            flatboi or appimage, folder, raw, workers, appimage is not None
        )
        final = correct_flat(raw, dest / "post", kernel, workers)
        report.update(
            post=final,
            final_surface="resampled.tifxyz"
            if final["already_clean"]
            else "post/review-cut.tifxyz",
        )
    report["elapsed_seconds"] = time.monotonic() - start
    dump(dest / "order.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cut", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--kernel", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    engine = p.add_mutually_exclusive_group()
    engine.add_argument("--flatboi", type=Path)
    engine.add_argument("--appimage", type=Path)
    args = p.parse_args()
    result = apply_order(**vars(args))
    print(
        "Quads before resampling",
        result["early"]["quads"],
        "early and",
        result["late"]["quads"],
        "late",
    )
    print("Review", args.dest / result["final_surface"])
