"""Connected Cuts. Keep selected regions together when resolving transverse contacts."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import time

import numpy as np
import tifffile

from acquire import EXAMPLES, BOUNDS, get_case
from grid import read, describe, retained
from checked_input import bound_pairs
from component_cut import export
from strip_cost import measure
from strip_solver import solve


def dump(path, data):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def load_locks(path, s):
    if path is None:
        return np.zeros_like(s.valid)
    a = tifffile.imread(path)
    if a.shape != s.valid.shape or a.dtype.kind not in "uib" or np.any(a < 0):
        raise ValueError("Locks require an aligned, nonnegative integer TIFF")
    if np.any((a > 0) & ~s.valid):
        raise ValueError("A protection mark refers to missing data")
    return a > 0


def check_written(s, output, mask, pairs, kernel, workers):
    t = read(output)
    keep = s.valid & ~mask
    if not np.array_equal(t.valid, keep) or not np.array_equal(t.xyz[keep], s.xyz[keep]):
        raise ArithmeticError("Kept coordinates changed")
    if not np.array_equal(t.ok, retained(s, mask)) or t.ok.ravel()[pairs].all(1).any():
        raise ArithmeticError("Invalid output support")
    result = dict(
        kept_vertices=int(keep.sum()),
        unchanged_coordinates=True,
        added_vertices=0,
        remaining_input_pairs=0,
        geometric_recheck=False,
    )
    if kernel is not None:
        from fast_census import pairs_for

        observed, stat = pairs_for(t, workers=workers, executable=kernel)
        if len(observed) or stat["positive"] == 0:
            raise ArithmeticError("Post-cut geometric check failed")
        result.update(geometric_recheck=True, measured=stat)
    return result


def execute(src, dest, trace=None, mode="strip", lock=None, kernel=None, workers=4, quick=False):
    """Plan from raw surfaces or a pre-measured input witness. No reference mask is loaded."""
    src, dest = Path(src), Path(dest)
    if dest.exists() or dest.resolve().is_relative_to(src.resolve()):
        raise ValueError("Choose an unused destination outside the input")
    if trace is not None and dest.resolve().is_relative_to(Path(trace).resolve()):
        raise ValueError("Output must be outside the witness directory")
    start = time.perf_counter()
    with tifffile.TiffFile(src / "x.tif") as tiff:
        dimensions = tiff.pages[0].shape
        if (
            len(dimensions) != 2
            or max(dimensions) > 200000
            or int(dimensions[0]) * int(dimensions[1]) > 18000000
        ):
            raise ValueError("Use large_cut.py for larger grids")
    s = read(src, trace)
    keep = load_locks(lock, s)
    if trace is None and kernel is None:
        raise ValueError("Supply --kernel for a generic grid, or a matching benchmark --trace")
    if trace is not None:
        pairs = bound_pairs(trace, s)
        preflight = dict(
            source="Input-bound Windcheck v0.3.2 conflict pairs", quad_pairs=len(pairs)
        )
    if kernel is not None:
        from fast_census import pairs_for

        observed, record = pairs_for(s, workers=workers, executable=kernel)
        if trace is not None and not np.array_equal(observed, pairs):
            raise ArithmeticError("Census differs from the benchmark pairs")
        if not record["positive"]:
            raise ValueError("The positive-Z support is empty")
        pairs = observed
        preflight = dict(
            source="Local sweep with the historical Villa predicate",
            quad_pairs=len(pairs),
            measured=record,
        )
    if quick:
        from paths import solve as routes

        cut, log = routes(s, pairs, keep)
        log["choice"]["strip"] = measure(s, cut)
        log["mode"] = "routes"
    else:
        cut, log = solve(s, pairs, keep, mode)
    if (keep & cut).any():
        raise ArithmeticError("A protected point was removed")
    target = export(src, dest, s, cut, log)
    checks = check_written(s, target, cut, pairs, kernel, workers)
    record = dict(
        profile=log["mode"],
        surface=target.name,
        input_check=preflight,
        after=log["choice"],
        check=checks,
        seconds=time.perf_counter() - start,
        requires_review=True,
    )
    dump(dest / "verification.json", record)
    return record


def example(
    case,
    dest,
    cache,
    fetch=False,
    review=False,
    kernel=None,
    mode="strip",
    spatial=False,
    workers=4,
):
    if Path(dest).exists():
        raise FileExistsError("Use an unused output folder")
    if spatial and not review:
        raise ValueError("--spatial requires --review")
    if case in BOUNDS and review:
        raise ValueError("No CT page is configured for this proof case")
    print("Keep all downloaded and derived data in your permitted environment.", flush=True)
    src, trace = get_case(cache, case, fetch)
    result = execute(src, dest, trace=trace, kernel=kernel, mode=mode, workers=workers)
    dest = Path(dest)
    # The output and its checks exist before the reference mask is first inspected.
    s = read(src, trace)
    pairs = bound_pairs(trace, s)
    with np.load(trace / "masks.npz", allow_pickle=False) as z:
        if z["changed"].any():
            raise ValueError("Expected an excision-only reference")
        original = z["removed"].astype(bool)
    baseline = describe(s, original, pairs)
    baseline["strip"] = measure(s, original)
    manifest = json.loads((trace / "fields.json").read_bytes())
    if (
        baseline["unresolved_pairs"]
        or abs(baseline["retained"] - manifest["retention"]["operational_retained_fraction"])
        > 1.0e-9
    ):
        raise ValueError("Unexpected reference geometry")
    result["reference"] = baseline
    result["case_id"] = src.name
    if case in BOUNDS:
        from area_bound import prove

        result["bound"] = prove(src, trace, BOUNDS[case])
    dump(dest / "comparison.json", result)
    if review:
        from real_review import prepare_review, deliver

        data = prepare_review(src, trace, dest, case, Path(cache) / "ct", fetch=fetch)
        if spatial:
            from scan_tiles import SCANS
            from overlap import contrast
            from strip_cost import above, cleanup, cells

            scan = SCANS[case]
            ours = tifffile.imread(dest / "removed.tif") > 0
            info = {}
            for j, which in enumerate(["strip", "direct"]):
                old, new = [
                    retained(s, m) if j else cells(cleanup(above(s) & ~m, 3)[0]) & s.ok
                    for m in (original, ours)
                ]
                info[which] = contrast(
                    s, old, new, scan.shape, scan.pitch, draws=128, seed=10 * int(src.name[:14]) + j
                )
            data["distance"] = info
            dump(dest / "sampled_area.json", info)
        print("Local comparison", deliver(data, dest / "local-ct"), flush=True)
    return result


def show(result):
    for name in ("reference", "after"):
        if name not in result:
            continue
        a = result[name]
        print(
            f"{name:10s}   core minimum {100 * a['min_core']:.3f}%    coverage {100 * a['retained']:.4f}%    after cleanup {100 * a['strip']['fraction']:.4f}%"
        )
    if "bound" in result:
        b = result["bound"]
        print(
            f"Fixed-geometry upper bound {100 * b['upper_bound_on_largest_retained_fraction']:.7f}% for core {b['component']}"
        )
    print(
        "Core gate",
        "PASS" if result["after"]["core_pass"] else "FAIL — inspect the missed components",
    )
    print(
        "Recomputed geometry"
        if result["check"]["geometric_recheck"]
        else "Checked the published input conflicts. Pass --kernel to recompute geometry."
    )
    print("Review the holes, remaining contacts and CT before any use.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    toy = tasks.add_parser("demo", help="Generate a synthetic example without network access")
    cut = tasks.add_parser("cut", help="Process your own tifxyz or a benchmark trace")
    cut.add_argument("src", type=Path)
    cut.add_argument("--trace", type=Path, help="Corresponding v0.3.2 trace if available")
    cut.add_argument("--lock", type=Path, help="Aligned TIFF of vertices to protect")
    cut.add_argument(
        "--quick",
        action="store_true",
        help="Use earlier route solver only, without the additional modes",
    )
    ex = tasks.add_parser("example", help="Replay one public case from verified files")
    ex.add_argument("case", choices=EXAMPLES)
    ex.add_argument("--cache", type=Path, required=True)
    ex.add_argument(
        "--fetch", action="store_true", help="Allow downloads only when permitted by the data terms"
    )
    ex.add_argument("--review", action="store_true", help="Build private matched CT views")
    ex.add_argument(
        "--spatial",
        action="store_true",
        help="Sample distances between changed areas in both directions",
    )
    for cmd in (toy, cut, ex):
        cmd.add_argument("dest", type=Path, help="New output directory")
        cmd.add_argument(
            "--kernel", type=Path, help="Optional sweep executable built with build_sweep.py"
        )
    for cmd in (cut, ex):
        cmd.add_argument(
            "--mode", choices=["area", "strip"], default="area" if cmd is cut else "strip"
        )
        cmd.add_argument("--workers", type=int, default=4)
    args = vars(parser.parse_args())
    task = args.pop("task")
    if args["kernel"] is not None:
        args["kernel"] = args["kernel"].resolve(strict=True)
    if task == "demo":
        from synthetic import demo

        data = demo(args["dest"], args["kernel"])
        for key, v in data.items():
            print(
                f"{key:12s}   retained {100 * v['retained']:.4f}%   weakest piece {100 * v['min_core']:.4f}%"
            )
        print(args["dest"] / "example.svg")
        return
    show(execute(**args) if task == "cut" else example(**args))


if __name__ == "__main__":
    main()
