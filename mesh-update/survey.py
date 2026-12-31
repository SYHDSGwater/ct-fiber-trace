"""Materialize and check individual Oxford windows on CPU from a saved Band field.

This reads an existing local input installation. All resulting files, including
the per-window geometry, are for local inspection only. See REPRODUCE.md.
"""

from __future__ import annotations
from argparse import ArgumentParser
from dataclasses import asdict
from itertools import product
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np

# Resolve the original companion modules before importing their data loaders.
for section in ("reconnect", "sheet-coverage"):
    sibling = Path(__file__).resolve().parent.parent / section
    if sibling.is_dir():
        sys.path.insert(0, str(sibling))

from paired_io import Pair, check_output, write_new
from dual_guard import strict_update

REGULAR = {
    "near": tuple(product((2050, 3850), (44, 47, 54, 57))),
    "far": tuple(product((5430, 7050), (14, 20, 27, 34, 41, 47, 54, 61))),
}
FRESH = {
    "near": tuple(product((2450, 3302), (45, 48, 53, 56))),
    "far": tuple(product((5802, 6574), (17, 24, 30, 38, 44, 52, 57, 60))),
}
TARGETED = {"near": (), "far": ((6538, 21), (6098, 23), (5882, 32))}


def windows(region, group="all", only=None):
    rows = []
    for kind, plan in [("regular", REGULAR), ("targeted", TARGETED), ("fresh", FRESH)]:
        if group in ("all", kind):
            for start, turn in plan[region]:
                rows.append((kind, start, turn, 65))
    if group in ("large", "all"):
        rows.append(
            ("large", 1850 if region == "near" else 5350, 50, 651 if region == "near" else 501)
        )
    if only is not None:
        rows = [r for r in rows if tuple(only) == r[1:3]]
    if not rows:
        raise ValueError("No matching window in this plan")
    return rows


def save(p, d):
    with p.open("x", encoding="utf8") as stream:
        json.dump(d, stream, indent=2, allow_nan=False)


def materialize(data, plan, field, seed, threads):
    import torch
    from delivery import ox_data, ox_model, ox_sheet, ox_positions
    from pair_window import region_of
    from far_window import configure

    if not 1 <= threads <= 16:
        raise ValueError("Choose 1 to 16 threads")
    configure(threads)
    torch.set_num_threads(threads)
    chart, region, signature = region_of(plan)
    if region not in ("far", "full"):
        raise ValueError("Use the full or far plan")
    lift, meta, path = ox_sheet.read(plan, seed, field)
    if meta["channel"] != "band" or lift.chart != chart:
        raise ValueError("Expected matching Band field")
    ox_data.setup(data)
    net = ox_model.build(data, ox_model.state(data, seed))
    dr = float(net.get_dr_per_winding().detach())
    model = ox_sheet.attach(net.get_slice_to_spiral_transform(), dr, lift)
    info = dict(
        region="near" if region == "full" else "far",
        seed=seed,
        plan=signature,
        field=ox_positions.hash_file(path),
        state=ox_model.STATE[seed],
        pitch=dr,
    )
    return model, chart, info


def project(model, chart, pitch, start, turn, rows):
    from pair_window import select
    from delivery import ox_plan
    from gaps import sheet_precision

    domain = select(chart, turn, start, start + 4 * (rows - 1))
    sheet = sheet_precision.map_sheet(model, pitch, domain)
    for pts in (sheet.before, sheet.after):
        if (
            pts.dtype != np.float32
            or pts.shape != (rows, 1921, 3)
            or not np.isfinite(pts).all()
            or np.any(pts < 0)
            or np.any(pts >= np.asarray(ox_plan.SHAPE))
        ):
            raise ValueError("An input lies outside the expected Oxford grid")
    return sheet, domain


def one(pair, path, solver, cap, export):
    result, addition = strict_update(
        pair, np.zeros_like(pair.valid), cap, repair=True, solver=solver
    )
    z = result.report
    if export:
        write_new(pair, result, path, viewer=False, repair_motion=addition)
    z["points_sha256"] = hashlib.sha256(
        np.ascontiguousarray(result.points, dtype="<f4")
    ).hexdigest()
    return z


def run(
    data,
    plan,
    field,
    seed,
    dest,
    threads=2,
    group="all",
    only=None,
    solver="scipy",
    limit="both",
    export=False,
):
    from gaps import tifxyz

    check_output(dest, [data, plan, field])
    model, chart, meta = materialize(data, plan, field, seed, threads)
    site = meta["region"]
    items = windows(site, group, only)
    choices = {"free": None, "cap": 6.0}
    if limit != "both":
        choices = {limit: choices[limit]}
    dest.mkdir(exist_ok=False, parents=True)
    save(dest / "settings.json", dict(inputs=meta, windows=items, solver=solver, motion=choices))
    done = []
    failures = []
    for kind, start, turn, rows in items:
        tag = f"{kind}-{site}-{start}-{turn}"
        target = dest / tag
        target.mkdir()
        tick = time.monotonic()
        try:
            sheet, domain = project(model, chart, meta["pitch"], start, turn, rows)
            pair = Pair(
                sheet.before,
                sheet.after,
                np.ones(sheet.before.shape[:2], bool),
                domain.step,
                2,
                "20251211183505",
            )
            if export:
                for name, grid in [("original", pair.a), ("proposal", pair.b)]:
                    tifxyz.store(
                        target / name,
                        grid,
                        pair.valid,
                        pair.spacing,
                        level=pair.level,
                        volume=pair.volume,
                        name=tag + "-" + name,
                    )
            save(
                target / "domain.json", dict(domain=asdict(domain), pair_sha256=pair.fingerprint())
            )
            for name, bound in choices.items():
                record = one(pair, target / name, solver, bound, export)
                save(target / (name + ".json"), record)
                done.append((tag, name))
                print(
                    tag,
                    name,
                    record["output"]["by_diagonal"],
                    record["repair"]["status"],
                    round(100 * record["proposal_exact_fraction"], 4),
                    "percent",
                    round(time.monotonic() - tick, 2),
                    "s",
                    flush=True,
                )
        except Exception as exc:
            failures.append(dict(window=tag, reason=f"{type(exc).__name__} {exc}"))
            print(tag, failures[-1]["reason"], flush=True)
    save(dest / "finished.json", dict(completed=done, failed=failures))
    if failures:
        raise RuntimeError("Some windows failed. Inspect finished.json")
    return done


if __name__ == "__main__":
    op = ArgumentParser(description=__doc__)
    for name in ("data", "plan", "field", "dest"):
        op.add_argument("--" + name, required=True, type=Path)
    op.add_argument("--seed", choices=("s1", "s2"), required=True)
    op.add_argument(
        "--group", choices=("regular", "targeted", "fresh", "large", "all"), default="all"
    )
    op.add_argument("--only", nargs=2, type=int, metavar=("START", "TURN"))
    op.add_argument("--limit", choices=("free", "cap", "both"), default="both")
    op.add_argument("--solver", choices=("scipy", "fixed"), default="scipy")
    op.add_argument(
        "--export", action="store_true", help="Also write the paired inputs and checked surfaces"
    )
    op.add_argument("--threads", type=int, default=2)
    run(**vars(op.parse_args()))
