"""Compare two sample origins of an already cleaned strip for flatboi.

The inputs are separate tifxyz copies with no explicit mask. An optional paired
run measures the two *new* rasters. Do not apply another erosion in between.
Use the historical sweep binary for this comparison and check final_cut.py
separately when the extended criterion is desired.
"""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import tifffile

from fast_census import pairs_for
from finish import run_engine, correct_flat
from grid import read
from run_cut import dump
from sample_origin import choose, quads, padded, reader_mask, support, offset_score
from scale_check import measure_output


def rank(plan, v, keep_supported=False):
    baseline = plan["baseline"]
    if baseline["missing"] is None:
        raise ValueError("Original origin has no complete coarse cells")
    before = support(v, baseline)
    options = sorted(
        (q for q in plan["candidates"] if q["missing"] is not None),
        key=lambda q: (q["missing"], q["rows"] + q["cols"], q["rows"], q["cols"]),
    )
    for q in options:
        after = support(v, q)
        disappeared = before & ~after
        if keep_supported and disappeared.any():
            continue
        gained = after & ~before
        if int(gained.sum() - disappeared.sum()) != baseline["missing"] - q["missing"]:
            raise ArithmeticError("Wrong number of changed triangles")
        # Per-quad bits 0,1 indicate gains for the two faces. Bits 2,3 mark losses.
        delta = (
            gained[:, :, 0].astype(np.uint8)
            + gained[:, :, 1].astype(np.uint8) * 2
            + disappeared[:, :, 0].astype(np.uint8) * 4
            + disappeared[:, :, 1].astype(np.uint8) * 8
        )
        return q, delta, dict(gained=int(gained.sum()), lost=int(disappeared.sum()))
    raise ArithmeticError("Unchanged origin was not available")


def write_copy(folder, g, scale, option):
    points, valid = padded(g.xyz, g.valid, option)
    i, j = option["rows"], option["cols"]
    key = hashlib.sha256(points).hexdigest()
    name = "origin-" + key[:20]
    folder.mkdir(parents=True)
    bbox = [points[valid].min(0).tolist(), points[valid].max(0).tolist()]
    dump(
        folder / "meta.json",
        dict(type="seg", format="tifxyz", name=name, uuid=name, bbox=bbox, scale=scale),
    )
    for k, a in enumerate("xyz"):
        with (folder / (a + ".tif")).open("xb") as stream:
            tifffile.imwrite(stream, np.ascontiguousarray(points[:, :, k]), metadata=None)
    check = read(folder)
    if not (
        np.array_equal(check.valid, valid)
        and np.array_equal(check.xyz, points)
        and np.array_equal(check.ok[i:, j:], g.ok)
        and int(check.ok.sum()) == int(g.ok.sum())
    ):
        raise ArithmeticError("Geometry or sites changed after writing")
    view = reader_mask(check.xyz, check.valid)
    count = offset_score(view, quads(view), 0, 0)
    if (
        count["missing"] != option["missing"]
        or count["complete_coarse"] != option["complete_coarse"]
    ):
        raise ArithmeticError("Origin translation was not reproduced")
    return dict(
        rows=i,
        cols=j,
        predicted_missing=count["missing"],
        xyz_sha256=key,
        shape=list(valid.shape),
        eligible_quads=int(g.ok.sum()),
        preserved=True,
    )


def actual(parent, program, kernel, workers, appimage, expected):
    flat = parent / "resampled.tifxyz"
    seconds = run_engine(program, parent / "input.tifxyz", flat, workers, appimage)
    log = (parent / "flatboi.log").read_text("utf8", errors="replace")
    count = sum(map(int, re.findall(r"(\d+) triangle\(s\) had no flattened UVs", log)))
    error = re.search(r"Final stretch[^\n]*Area Error: (\S+)", log)
    if "stride 4)" not in log or not error or not np.isfinite(float(error[1])):
        raise ValueError(
            "Unsupported flatboi log. Inspect the settings, convergence and area error."
        )
    if count != expected:
        raise ArithmeticError("UV support prediction disagrees with the engine. Inspect the logs.")
    check = correct_flat(flat, parent / "post", kernel, min(workers, 3))
    target = flat if check["already_clean"] else parent / "post" / "review-cut.tifxyz"
    g = read(target)
    scale = json.loads((target / "meta.json").read_bytes())["scale"]
    quality = measure_output(g, scale)
    return dict(
        path=target.relative_to(parent).as_posix(),
        observed_missing=count,
        seconds=seconds,
        engine_area_error=float(error[1]),
        postcheck=check,
        quality=quality,
        largest_area=float(g.total.max()),
    )


def compare(src, dest, kernel=None, workers=4, flatboi=None, appimage=None, keep_supported=False):
    src, dest = Path(src).resolve(strict=True), Path(dest)
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(src):
        raise FileExistsError("Use an unused destination outside the source")
    if (flatboi and appimage) or not 1 <= workers <= 16:
        raise ValueError("Use one executable and 1 to 16 workers")
    program = flatboi or appimage
    if program and not kernel:
        raise ValueError("Provide the historical sweep binary with --kernel")
    g = read(src)
    scale = json.loads((src / "meta.json").read_bytes())["scale"]
    if (
        len(scale) != 2
        or any(type(a) not in (int, float) or a <= 0 or not np.isfinite(a) for a in scale)
        or scale[0] != scale[1]
    ):
        raise ValueError("This study requires an equal positive scale on both axes")
    if (g.xyz[g.valid, 2] < 0.0).any():
        raise ValueError("Clean the strip first. It still has negative Z sites.")
    view = reader_mask(g.xyz, g.valid)
    plan = choose(view)
    option, delta, turnover = rank(plan, view, keep_supported)
    report = dict(
        plan=plan,
        selected=option,
        keep_supported=keep_supported,
        turnover=turnover,
        excluded_from_reader=int((g.valid & ~view).sum()),
        input_sites=int(g.valid.sum()),
        arms={},
    )
    if kernel:
        pairs, stat = pairs_for(g, workers, kernel)
        if len(pairs) or not stat["positive"]:
            raise ValueError("Use a previously cleaned and checked strip. Inspect input geometry.")
        report["input_census"] = stat
    dest.mkdir(parents=True)
    with (dest / "changes.tif").open("xb") as f:
        tifffile.imwrite(f, delta, metadata=None)
    for name, q in [("original", plan["baseline"]), ("shifted", option)]:
        if name == "shifted" and not (q["rows"] or q["cols"]):
            continue
        parent = dest / name
        arm = write_copy(parent / "input.tifxyz", g, scale, q)
        report["arms"][name] = arm
    dump(dest / "plan.json", report)
    del g, view, delta
    if program:
        for name, arm in report["arms"].items():
            measurement = actual(
                dest / name, program, kernel, workers, bool(appimage), arm["predicted_missing"]
            )
            dump(dest / name / "measurement.json", measurement)
            arm["measured"] = measurement
        dump(dest / "measured.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path, help="Prepared strip immediately before flatboi")
    p.add_argument("dest", type=Path)
    p.add_argument("--kernel", type=Path, help="Historical sweep. Required for engine runs.")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--keep-supported",
        action="store_true",
        help="Exclude shifts losing previously UV-supported input triangles",
    )
    engine = p.add_mutually_exclusive_group()
    engine.add_argument("--flatboi", type=Path)
    engine.add_argument("--appimage", type=Path)
    args = p.parse_args()
    report = compare(**vars(args))
    print("Expected changed UV support on input triangles", report["turnover"])
    print("Excluded by the reader or Z condition", report["excluded_from_reader"])
    for name, a in report["arms"].items():
        print(
            name,
            "row and column offsets",
            a["rows"],
            a["cols"],
            "expected missing",
            a["predicted_missing"],
        )
        result = a.get("measured")
        if result:
            print(
                "Measured missing",
                result["observed_missing"],
                "area error",
                result["engine_area_error"],
                "post-check quads at 1.25",
                result["quality"]["within_scale_ratio"]["1.25"]["quads"],
            )
            print("Review", args.dest / name / result["path"])
    if len(report["arms"]) < 2:
        print("No preferred change. Only the original was written.")
