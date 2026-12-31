"""Keep existing samples and try to expose a fine margin at fixed sampling phase.

This path applies to a prepared mask-only excision of an ordinary strip. It
does not fill an input hole, claim the document is readable or authorize a
change to a reviewed surface. Both outputs still need inspection.
"""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import tifffile
from depth_cut import census
from extend_input import alignment, expand, masked
from final_cut import execute as check_raw
from fine_guard import guarded, same_components
from fine_register import translated
from finish import run_engine
from grid import read
from late_cut import check_parent
from run_cut import dump
from scale_check import measure_output, RATIOS
from strip_cost import cells


def scale(path):
    s = json.loads((path / "meta.json").read_bytes())["scale"]
    if len(s) != 2 or s[0] != s[1] or not np.all(np.isfinite(s)) or s[0] <= 0:
        raise ValueError("Expected a uniform raster pitch")
    return s


def write_surface(folder, xyz, valid, pitch, *, mask=True):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    if not valid.any() or not np.isfinite(xyz[valid]).all():
        raise ValueError("Invalid sample set")
    stored = xyz.copy()
    stored[~valid] = -1.0
    uid = "margin-" + hashlib.sha256(np.ascontiguousarray(stored)).hexdigest()[:20]
    bbox = [stored[valid].min(0).tolist(), stored[valid].max(0).tolist()]
    folder.mkdir(parents=True)
    dump(
        folder / "meta.json",
        dict(
            format="tifxyz",
            type="seg",
            uuid=uid,
            name=uid,
            bbox=bbox,
            scale=pitch,
            status="unreviewed",
        ),
    )
    for i, k in enumerate("xyz"):
        with (folder / (k + ".tif")).open("xb") as f:
            tifffile.imwrite(f, np.ascontiguousarray(stored[:, :, i]), metadata=None)
    if mask:
        with (folder / "mask.tif").open("xb") as f:
            tifffile.imwrite(f, valid.astype(np.uint8) * 255, metadata=None)
    g = read(folder)
    if not np.array_equal(g.valid, valid) or not np.array_equal(g.xyz, stored):
        raise ArithmeticError("Serialization altered the supplied samples")
    return g


def verify(base, after, index, points, pitch, report, kernel, workers):
    if after.valid.shape != base.valid.shape or (base.valid & ~after.valid).any():
        raise ArithmeticError("Old raster support changed")
    if not np.array_equal(after.xyz[base.valid], base.xyz[base.valid]):
        raise ArithmeticError("Old XYZ changed")
    ids = np.flatnonzero(after.valid & ~base.valid)
    where = np.searchsorted(index, ids)
    if (
        (where >= len(index)).any()
        or not np.array_equal(index[where], ids)
        or not np.array_equal(after.xyz.reshape(-1, 3)[ids], points[where])
    ):
        raise ArithmeticError("A new coordinate did not come from the second raster")
    cc = same_components(base.ok, after.ok)
    add = after.ok & ~base.ok
    if (cells(after.valid) & ~cells(base.valid) & ~after.ok).any():
        raise ArithmeticError("The delivery added overlong cells")
    if (
        int(add.sum()) != report["new_quads"]
        or len(ids) != report["surviving_vertices"]
        or cc != report["component_counts"]
    ):
        raise ArithmeticError("Mismatched addition counts")
    pairs, _, _, result = census(after, kernel, workers)
    if len(pairs) or not result["positive"]:
        raise ArithmeticError("Final geometry has a union pair or lacks valid faces")
    quality = measure_output(after, pitch)
    report.update(
        checked=True, coordinates_same=True, added_from_variant=True, counts=result, quality=quality
    )
    return report


def deliver(base, dest, index, points, pitch, kernel, workers=2, ratio=1.25):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    x, v, report = guarded(base, index, points, pitch, kernel, workers, ratio)
    final = write_surface(dest / "margin.tifxyz", x, v, pitch)
    verify(base, final, index, points, pitch, report, kernel, workers)
    with (dest / "added.tif").open("xb") as f:
        tifffile.imwrite(f, (v & ~base.valid).astype(np.uint8) * 255, metadata=None)
    dump(dest / "verification.json", report)
    return report, final


def compare(
    source,
    cut,
    dest,
    kernel,
    workers=4,
    ratio=1.25,
    flatboi=None,
    appimage=None,
    retry_registration=False,
):
    source, cut = Path(source), Path(cut)
    dest = Path(dest)
    if (
        dest.exists()
        or dest.is_symlink()
        or any(dest.resolve().is_relative_to(f.resolve()) for f in (source, cut))
    ):
        raise FileExistsError("Use a fresh destination outside both input surfaces")
    if (flatboi and appimage) or not 1 <= workers <= 16:
        raise ValueError("Choose one executable and 1 to 16 workers")
    t = time.monotonic()
    pitch = scale(source)
    g = read(source)
    drop = check_parent(g, read(cut))
    union, historical, _, pre = census(g, kernel, workers)
    if (cells(g.valid & ~drop) & g.ok).ravel()[historical].all(1).any():
        raise ValueError("The mask must already resolve historical transverse contacts")
    original, expanded, info = expand(g, drop, union)
    context = dict(source_census=pre, preparation=info)
    dest.mkdir(parents=True)
    x = masked(g, original)
    y = masked(g, expanded)
    if not np.array_equal(x[::4, ::4], y[::4, ::4]):
        raise ArithmeticError("Stride-four samples changed")
    v = write_surface(dest / "original" / "input.tifxyz", x, original, pitch, mask=False)
    w = write_surface(dest / "variant" / "input.tifxyz", y, expanded, pitch, mask=False)
    if not np.array_equal(v.xyz[::4, ::4], w.xyz[::4, ::4]):
        raise ArithmeticError("On-disk stride-four samples changed")
    del x, y, v, w, g
    dump(dest / "inputs.json", context)
    program = flatboi or appimage
    if not program:
        return context

    def flatten(label):
        d = dest / label
        out = d / "raw.tifxyz"
        secs = run_engine(program, d / "input.tifxyz", out, workers, bool(appimage))
        if "stride 4)" not in (d / "flatboi.log").read_text("utf8", errors="replace"):
            raise ValueError("The engine did not report stride four")
        context[label + "_seconds"] = secs
        return out

    original_path = flatten("original")
    p = check_raw(original_path, dest / "strict", kernel, min(2, workers))
    base = read(dest / "strict" / "review-cut.tifxyz")
    raw = read(original_path)
    check_parent(raw, base)
    s = scale(original_path)
    context["old_core_pass"] = p["selection"]["choice"]["core_pass"]
    context["old_quality"] = p["quality"]
    index = np.empty(0, np.int64)
    points = np.empty((0, 3), np.float32)
    if info["added_vertices"]:
        variant = flatten("variant")
        donor = read(variant)
        match = alignment(raw, donor, s, scale(variant))
        context["alignment"] = match
        if match["ok"]:
            new = donor.valid & ~raw.valid
            index = np.flatnonzero(new)
            points = donor.xyz[new]
        elif retry_registration:
            index, points, context["retry"] = translated(raw, donor, s, scale(variant))
        del donor
    if raw.valid.ravel()[index].any():
        raise ArithmeticError("Attempted to restore a removed sample")
    del raw
    result, _ = deliver(base, dest / "delivery", index, points, s, kernel, min(2, workers), ratio)
    context.update(result=result, elapsed_seconds=time.monotonic() - t)
    dump(dest / "report.json", context)
    return context


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cut", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--kernel", type=Path, required=True, help="Executable built with --extended")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ratio", type=float, default=1.25, choices=RATIOS)
    p.add_argument(
        "--retry-registration",
        action="store_true",
        help="Try the separate integer-crop rule on a rejected alignment",
    )
    engine = p.add_mutually_exclusive_group()
    engine.add_argument("--flatboi", type=Path)
    engine.add_argument("--appimage", type=Path)
    args = p.parse_args()
    res = compare(**vars(args))
    print("Same coarse coordinates. New fine input quads", res["preparation"]["added_quads"])
    if "alignment" in res:
        print("Registration", res["alignment"]["reason"])
    if "retry" in res:
        print("Crop test", res["retry"]["reason"])
    if "result" in res:
        print("New verified output quads", res["result"]["new_quads"])
        if not res["old_core_pass"]:
            print("The input to the extension had an unresolved component loss.")
        print("Compare strict/review-cut.tifxyz and delivery/margin.tifxyz in", args.dest)
    else:
        print("Inputs only. To render and recheck, supply --appimage or --flatboi in a fresh run.")
