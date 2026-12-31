"""Apply a proposed surface edit to a separate, unreviewed tifxyz output."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np

# Use the companion tools in a checkout of this repository.
for section in ("reconnect", "sheet-coverage"):
    sibling = Path(__file__).resolve().parent.parent / section
    if sibling.is_dir():
        sys.path.insert(0, str(sibling))

from gaps import leaf_geometry, tifxyz
from paired_io import read_pair, locks, compute, write_new, check_output


def demo_inputs(dest):
    roll = leaf_geometry.Phantom()
    pair = roll.surface()
    a, b = pair.before, pair.after.copy()
    # A local mistake moves the outer revolution onto its neighbor. Another
    # isolated ridge tests the angular check independently of the wrap.
    y, x = np.indices(a.shape[:2])
    d = (y - 70) ** 2 + (x - 388) ** 2
    window = np.clip((49 - d) / 40.0, 0.0, 1.0)
    wrong = np.roll(b, roll.grid.angular, axis=1).astype(float)
    b += (window[..., None] * (wrong - b)).astype(np.float32)
    b[81, 195, 1] += 14.0
    v = np.ones_like(y, bool)
    dest.mkdir(parents=True, exist_ok=False)
    for name, pts in [("original", a), ("proposal", b)]:
        tifxyz.store(dest / name, pts, v, roll.grid.step, level=0, volume="simulated", name=name)
    return dest / "original", dest / "proposal", roll


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    definitions = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("dest", type=Path, help="New output directory")
    common.add_argument(
        "--lock",
        nargs=3,
        type=int,
        action="append",
        default=[],
        metavar=("ROW", "COLUMN", "RADIUS"),
        help="Preserve a disk of original grid positions. Repeatable, indices start at 0",
    )
    common.add_argument(
        "--mask", type=Path, help="Integer lock TIFF. Nonzero marks valid vertices to keep"
    )
    common.add_argument(
        "--locks", type=Path, help="Lock selections exported from review.html for these inputs"
    )
    common.add_argument(
        "--max-shift", type=float, help="Optional displacement bound in working CT voxels"
    )
    common.add_argument(
        "--primary-only",
        action="store_true",
        help="Replay the earlier one-diagonal screen without the edge-length safeguard",
    )
    common.add_argument(
        "--repair",
        action="store_true",
        help="Try a local repair of existing intersections, rechecking both tessellations",
    )
    common.add_argument(
        "--solver",
        choices=("scipy", "fixed"),
        default="scipy",
        help="Local optimization for --repair. Fixed uses quantized proposals and a second schedule on a decline.",
    )
    common.add_argument(
        "--no-review", action="store_true", help="Only export the grid, masks and counts"
    )
    definitions.add_parser(
        "demo", parents=[common], help="Generate a synthetic case with a deliberate sheet crossing"
    )
    op = definitions.add_parser(
        "apply",
        parents=[common],
        help="Take aligned grids. Each row and column must already correspond.",
    )
    op.add_argument("--original", type=Path, required=True)
    op.add_argument("--proposal", type=Path, required=True)
    op.add_argument(
        "--level",
        type=int,
        required=True,
        help="Stored XYZ divided by 2**level is the working frame",
    )
    group = op.add_mutually_exclusive_group()
    group.add_argument(
        "--ct",
        type=Path,
        help="Local uint8 ZYX .npy file or Zarr array directory in the working frame",
    )
    group.add_argument(
        "--oxford-cache",
        type=Path,
        help="CT cache root used by JoinedWindows, for Oxford scan 20251211183505 only",
    )
    op.add_argument(
        "--origin",
        nargs=3,
        type=int,
        metavar=("Z", "Y", "X"),
        help="Low corner of a local --ct crop",
    )
    op.add_argument(
        "--fetch-oxford",
        action="store_true",
        help="Only after checking data terms, permit downloading missing CT chunks to this cache",
    )
    return parser


def run(args):
    if args.solver != "scipy" and not args.repair:
        raise ValueError("--solver fixed requires --repair")
    if args.primary_only and args.repair:
        raise ValueError("Local repair requires the joint screen")
    dest = args.dest
    vol = None
    if args.mode == "demo":
        check_output(dest, [args.mask, args.locks])
        a, b, vol = demo_inputs(dest / "inputs")
        pair = read_pair(a, b, 0)
        dest = dest / "edited"
    else:
        check_output(
            dest, [args.original, args.proposal, args.ct, args.oxford_cache, args.mask, args.locks]
        )
        pair = read_pair(args.original, args.proposal, args.level)
        if args.origin is not None and args.ct is None:
            raise ValueError("--origin requires --ct")
        if args.fetch_oxford and args.oxford_cache is None:
            raise ValueError("--fetch-oxford needs --oxford-cache")
        if args.no_review and (args.ct or args.oxford_cache):
            raise ValueError("Omit CT options for geometry-only export")
        if args.ct:
            from local_view import LocalVolume

            vol = LocalVolume(args.ct, args.origin or (0, 0, 0))
        if args.oxford_cache:
            if pair.level != 2 or pair.volume != "20251211183505":
                raise ValueError("Select the Oxford export in its L2 working frame")
            for p in (dest, args.original, args.proposal):
                if args.oxford_cache.resolve().is_relative_to(
                    p.resolve()
                ) or p.resolve().is_relative_to(args.oxford_cache.resolve()):
                    raise ValueError(
                        "Keep the CT cache separate from both input surfaces and output"
                    )
            from delivery.ox_volume import CT

            vol = CT(args.oxford_cache, fetch=args.fetch_oxford)
        if pair.volume == "simulated":
            if args.ct or args.oxford_cache:
                raise ValueError("Do not combine simulated grids with a real scan")
            vol = leaf_geometry.Phantom()
    fixed = locks(pair, args.lock, args.locks, args.mask)
    repair_motion = None
    if args.primary_only:
        result = compute(pair, fixed, args.max_shift)
    else:
        from dual_guard import strict_update

        result, repair_motion = strict_update(
            pair, fixed, args.max_shift, repair=args.repair, solver=args.solver
        )
    try:
        report = write_new(
            pair,
            result,
            dest,
            repair_motion=repair_motion,
            viewer=not args.no_review,
            volume=vol,
            example=(pair.volume == "simulated"),
        )
    finally:
        if args.mode == "apply" and args.ct:
            vol.close()
    if report["fallback_to_original"]:
        print("Fallback to original. Inspect warnings before proceeding.")
    print("New unreviewed surface", dest / report["edit_folder"])
    if not args.no_review:
        print("Review", dest / "review.html")
    print("Exact proposed vertices", report["proposal_exact"], "of", report["sites"])
    print("Residual intersecting pairs", report["output"]["intersections"])
    if report.get("policy", {}).get("diagonals") == 2:
        print(
            "Complete quads within 60 stored voxels", report["original_support"], "before and after"
        )
        print(
            "Optional separation",
            report["repair"]["status"],
            "additional movements",
            report["repair"]["changed_vertices"],
        )
    return report


if __name__ == "__main__":
    run(cli().parse_args())
