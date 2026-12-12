"""Open any scored case in the correction viewer. Never serves a source file."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ctfiber import dataset
from ctfiber.api import trace, trace_chain
from ctfiber.metrics import errors
from ctfiber.frames import Frame
from ctfiber.viewer import Inspector, serve
from transfer_data import SOURCES, cases
from get_data import SHA256


def rank(items, scores, mode):
    """Sort every case. For the tail view, exclude only those at or below four."""
    if set(items) != set(scores):
        raise ValueError("Scores and identifiers differ")
    keys = list(items)
    if mode == "tail":
        keys = [k for k in keys if scores[k] > 4]
    if mode in ("tail", "worst"):
        keys.sort(key=lambda k: (-scores[k], k))
    elif mode == "median":
        import statistics

        center = statistics.median(scores.values())
        keys.sort(key=lambda k: (abs(scores[k] - center), k))
    if not keys:
        raise ValueError("No cases exceed four in this subset. Try --rank worst")
    return [items[k] for k in keys]


def ordered(image, chosen, method, order, *, omitted=False):
    """Read source order directly or rank newly computed scores on local CT."""
    if order == "source":
        return list(chosen.values())
    from transfer import distance

    scores = {}
    print(f"Scoring {len(chosen)} cases on this computer for {order} order.", flush=True)
    for key, case in chosen.items():
        curve = trace(image, *case.endpoints, learned=method == "combined").points
        scores[key] = (
            distance(case.omitted, curve) if omitted else errors(curve, case.reference)["error"]
        )
    return rank(chosen, scores, order)


def skeleton(archive, cube, span, method, order, record):
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Incorrect archive checksum")
    img = dataset.load_cube(archive, cube)
    paths, _ = dataset.make_cases(dataset.raw_bytes(archive, cube, "nml"), cube, span)
    chosen = {p.tree: p for p in paths if record is None or record == p.tree}
    if not chosen:
        raise ValueError("Unknown tree or ineligible span")
    return Inspector(
        img,
        dataset.origin(cube),
        f"{cube} · {span} vx",
        cases=ordered(img, chosen, method, order),
        solver=partial(trace_chain, learned=method == "combined"),
    )


def transfer(folder, source, method, order, record):
    src = SOURCES[source]
    img, paths = cases(folder, source, record)
    chosen = {p.tree: p for p in paths}
    ranked = ordered(img, chosen, method, order, omitted=True)
    items = [replace(c, tree=c.tree[:12]) for c in ranked]
    return Inspector(
        img,
        [0, 0, 0],
        src.name + " · level 2",
        cases=items,
        solver=partial(trace_chain, learned=method == "combined"),
        grid=Frame(4, src.uuid),
    )


def compare(session, archive, cube, method, neither=False):
    """Show both scored links without passing the omitted path into the tracer."""
    from alternatives import NearbyPaths, read_paths
    from ctfiber.choose import rank_endpoints

    case = session.cases[0]
    index = NearbyPaths(read_paths(dataset.raw_bytes(archive, cube, "nml"), cube))
    p, q = case.endpoints
    others = index.find(case.tree, p, q)
    if not others:
        raise ValueError("No matched alternative. Choose another tree with a nearby endpoint.")
    ends = [q, others[0].end]
    trees = [case.tree, others[0].tree]
    if neither:
        from screen_study import second

        extra = second(others)
        if extra is None:
            raise ValueError("This case lacks a second qualifying alternative")
        ends = [others[0].end, extra.end]
        trees = [others[0].tree, extra.tree]
    session.cases = rank_endpoints(session.image, p, ends, learned=method == "combined")
    session.choices = True
    # Only the terminal reveals the source annotations.
    print(f"Start from tree {case.tree}. End 1 from {trees[0]}. End 2 from {trees[1]}.")
    if session.info()["screen"]:
        print(session.info()["screen"])
    for option in session.cases:
        print(option.tree)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    opts = p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--archive", type=Path, help="Existing fiber-skeletons.zip")
    opts.add_argument("--transfer", type=Path, help="Transfer data folder from transfer_data.py")
    p.add_argument("--source", choices=SOURCES, help="Transfer collection")
    p.add_argument("--cube", choices=dataset.TEST, help="Archived test block")
    p.add_argument("--span", type=int, choices=(64, 128))
    p.add_argument("--method", choices=("combined", "registration"), default="combined")
    p.add_argument(
        "--rank",
        choices=("source", "median", "worst", "tail"),
        default="source",
        help="tail shows cases above four voxels, largest error first",
    )
    p.add_argument("--record", help="Exact archived tree ID or transfer manifest key")
    p.add_argument(
        "--compare", action="store_true", help="Inspect a matched alternative in an archived case"
    )
    p.add_argument(
        "--neither",
        action="store_true",
        help="With --compare, offer two different-tree neighbors and remove the original",
    )
    p.add_argument("--port", type=int, default=0)
    args = p.parse_args()
    if args.neither and not args.compare:
        p.error("Use --neither with --compare")
    if args.compare and (not args.record or not args.archive):
        p.error("Use --compare with --archive and --record")
    if args.archive:
        if args.source:
            p.error("Use --source with --transfer")
        session = skeleton(
            args.archive,
            args.cube or dataset.TEST[0],
            args.span or 128,
            args.method,
            args.rank,
            args.record,
        )
        if args.compare:
            compare(session, args.archive, args.cube or dataset.TEST[0], args.method, args.neither)
    else:
        if args.cube or args.span:
            p.error("Use --cube and --span with --archive")
        session = transfer(
            args.transfer, args.source or "0332", args.method, args.rank, args.record
        )
    print(f"{len(session.cases)} case(s) · {args.method} · {args.rank}")
    serve(session, args.port)


if __name__ == "__main__":
    main()
