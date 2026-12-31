"""Choose a feasible excision with a connected core, from an input and contacts.

No comparison mask, reference derivative or output label is read. This is an
alternative for a review queue, not a recommendation to replace every cut.
"""

from __future__ import annotations
import json
import hashlib

import numpy as np
import tifffile

from grid import read, retained


def choose_key(row):
    """First pass the published gate. For the remaining choices conserve area."""
    return (
        int(row["core_pass"]),
        -row["core_failed"],
        1.0 if row["core_pass"] else row["min_core"],
        row["retained"],
        row["largest_retained"],
        -row["removed_vertices"],
    )


def export(src, dest, grid, cut, summary):
    if dest.exists() or dest.resolve().is_relative_to(src.resolve()):
        raise ValueError("Specify an unused destination outside the source")
    dest.mkdir(parents=True, exist_ok=False)
    meta = json.loads((src / "meta.json").read_bytes())
    folder = dest / "review-cut.tifxyz"
    folder.mkdir()
    xyz = grid.xyz.copy()
    valid = grid.valid & ~cut
    xyz[~valid] = -1.0
    for k, x in zip("xyz", np.moveaxis(xyz, -1, 0)):
        with (folder / (k + ".tif")).open("xb") as f:
            tifffile.imwrite(f, np.ascontiguousarray(x), photometric="minisblack", metadata=None)
    for path, mask in [(dest / "removed.tif", cut), (folder / "mask.tif", valid)]:
        with path.open("xb") as f:
            tifffile.imwrite(f, mask.astype(np.uint8) * 255, metadata=None)
    sid = "review-" + hashlib.sha256(xyz.tobytes()).hexdigest()[:16]
    meta_out = dict(
        format="tifxyz",
        type="seg",
        uuid=sid,
        name=sid,
        scale=meta["scale"],
        bbox=[xyz[valid].min(0).tolist(), xyz[valid].max(0).tolist()],
        source_uuid=meta.get("uuid"),
        status="unreviewed",
    )
    for k in ("volume", "volume_uuid", "voxel_size_um", "scroll", "scan", "surface_side"):
        if k in meta:
            meta_out[k] = meta[k]
    with (folder / "meta.json").open("x", encoding="utf8") as f:
        json.dump(meta_out, f, allow_nan=False, indent=2)
    check = read(folder)
    if (
        not np.array_equal(check.valid, valid)
        or not np.array_equal(check.xyz[valid], grid.xyz[valid])
        or not np.array_equal(check.ok, retained(grid, cut))
    ):
        raise ValueError("Written coordinates, mask or quad support changed on reload")
    summary.update(
        original_area=float(grid.area.sum()),
        saved_area=float(check.area.sum()),
        coordinates_identical=True,
        added_vertices=0,
        plan_precedes_verification=True,
    )
    with (dest / "plan.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    return folder
