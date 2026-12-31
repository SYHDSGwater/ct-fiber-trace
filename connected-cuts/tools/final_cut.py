"""Write a checked, separate surface after an application resampled the XYZ grid.

Input and output share the sampling grid. The pre-resampling file is not an
input to the cut. Locks, core areas and a comparison cut must all refer to this
resampled grid. The candidate is allowed to restore sites from the resampled
input that a separately supplied comparison cut omitted.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import time
import json

from component_cut import export
from component_retry import retry
from depth_cut import census
from grid import describe, read, retained
from large_grid import solve_sparse
from late_cut import check_parent
from run_cut import check_written, dump, load_locks
from scale_check import measure_output


def compare(g, prior, all_pairs, historical):
    mask = check_parent(g, read(prior))
    ok = retained(g, mask)
    if ok.ravel()[historical].all(1).any():
        raise ValueError("The comparison grid should have no historical contacts")
    residual = int(ok.ravel()[all_pairs].all(1).sum())
    return mask, dict(
        remaining_union_pairs=residual,
        omitted=int(mask.sum()),
        quads=int(ok.sum()),
        area=float(g.area[ok].sum()),
    )


def execute(src, dest, kernel, workers=2, prior=None, lock=None, seconds=12.0, no_retry=False):
    src, dest = Path(src), Path(dest)
    if (
        dest.exists()
        or dest.is_symlink()
        or any(dest.resolve().is_relative_to(p.resolve()) for p in (src, prior) if p is not None)
    ):
        raise ValueError("Use an unused destination outside both surfaces")
    start = time.monotonic()
    g = read(src)
    scale = json.loads((src / "meta.json").read_bytes())["scale"]
    operator = load_locks(lock, g)
    pairs, historical, _, before = census(g, kernel, workers)
    if not before["positive"]:
        raise ValueError("No usable positive-Z input")
    initial, info = solve_sparse(g, pairs, operator)
    proposed = describe(g, initial, pairs)
    if proposed["unresolved_pairs"]:
        raise ArithmeticError("Uncovered pair in initial cut")
    cut = initial
    supplement = dict(status="off" if no_retry else "already passes")
    if not no_retry and not proposed["core_pass"]:
        cut, supplement = retry(
            g, pairs, initial, adjacency=8, operator=operator, seconds=seconds, profile="area"
        )
    final = describe(g, cut, pairs)
    if (cut & operator).any() or final["unresolved_pairs"]:
        raise ArithmeticError("Inconsistent locks or uncovered contacts")
    note = dict(
        rule="union, sparse cut on the supplied final grid",
        operator_locks=int(operator.sum()),
        prior_to_retry=proposed,
        retry=supplement,
        choice=final,
    )
    # The comparison mask is consulted only after our result has been chosen.
    if prior is not None:
        old, exposure = compare(g, prior, pairs, historical)
        exposure.update(
            restored_from_input=int((old & ~cut).sum()), new_omissions=int((cut & ~old).sum())
        )
        note["comparison"] = exposure
    written = export(src, dest, g, cut, note)
    check = check_written(g, written, cut, pairs, None, workers)
    after_grid = read(written)
    _, _, _, after = census(after_grid, kernel, workers)
    if after["union_pairs"] or after["quads"] != final["quads"] or not after["positive"]:
        raise ArithmeticError("Failed after writing the new surface")
    quality = measure_output(after_grid, scale)
    report = dict(
        before=before,
        after=after,
        selection=note,
        quality=quality,
        verification=dict(check, geometric_recheck=True),
        elapsed_seconds=time.monotonic() - start,
    )
    dump(dest / "verification.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--kernel", required=True, type=Path, help="Executable from build_sweep.py --extended"
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--prior", type=Path, help="Optional historical cut for later comparison")
    p.add_argument("--lock", type=Path, help="TIFF lock in resampled coordinates")
    p.add_argument("--no-retry", action="store_true")
    p.add_argument("--seconds", type=float, default=12.0, help="Budget for local proposals")
    args = p.parse_args()
    d = execute(**vars(args))
    print(
        "Input pairs",
        d["before"]["union_pairs"],
        "including",
        d["before"]["additional_pairs"],
        "extra",
    )
    print("Checked pairs remaining", d["after"]["union_pairs"])
    print("Core pass", d["selection"]["choice"]["core_pass"])
    if not d["selection"]["choice"]["core_pass"]:
        print(
            "A required component is too small or disconnected. Inspect the trial and any bound in verification.json."
        )
    print("Inspect", args.dest / "review-cut.tifxyz")


if __name__ == "__main__":
    main()
