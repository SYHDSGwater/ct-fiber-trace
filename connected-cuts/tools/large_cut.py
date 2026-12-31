"""Out-of-core planes and sparse conflict pricing for large unmasked meshes.

Use a 64-bit Linux environment and a local sweep executable. Input and
output arrays stay on disk. Geometry indexing and metric arrays use RAM.
No path search or strip optimization is attempted in this memory profile.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import tifffile
from acquire import fetch_to, ROOT
from fast_census import command, check_record
from large_grid import planes, prepare, paired, solve_sparse

PARIS19 = (
    "PHercParis4/segments/20260926044226-spiral-output-generation-19/"
    "mesh/20260926044226-on-20230205180739-7.91um.tifxyz/"
)
DIGESTS = {
    "x.tif": "4781668ed80066a7acffe5c211f24d682566d1814374d887c98823f4ef5e8156",
    "y.tif": "49369686dcace26c39f2509ef01cdf8ec2e5083582f1544e71c372365ee800cc",
    "z.tif": "935115148d9369ccd184e6549e83a2982801e23ce8189bccf430d4db17e7c3be",
    "meta.json": "c4d4c84a93411fac3c4b4d2b1b08eb47407fe06f2d02eeeefedfbc9c503d2442",
}


def save(path, record):
    with path.open("x", encoding="utf8") as f:
        json.dump(record, f, allow_nan=False, indent=2)


def scan(p, kernel, threads, audit):
    h, w = p[0].shape
    args = command(h, w, threads, kernel)
    for f in p:
        if f.shape != (h, w) or f.dtype != np.dtype("<f4") or not f.flags.c_contiguous:
            raise ValueError("Need contiguous planes")
        args.extend([str(f.filename), str(f.offset)])
    with audit.open("xb") as out:
        proc = subprocess.run(args, stdout=out, stderr=subprocess.PIPE, timeout=7200)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode("utf8", "replace")[-400:])
    result = json.loads(proc.stderr)
    if audit.stat().st_size != 12 * result["pairs"]:
        raise ArithmeticError("Sweep output length mismatch")
    contacts = (
        np.memmap(audit, mode="r", dtype="<u4", shape=(result["pairs"], 3))
        if result["pairs"]
        else np.empty((0, 3), "<u4")
    )
    check_record(result, contacts, p[0].shape)
    return result, contacts


def write_same_grid(src, folder, dest, p, valid, mask, meta):
    """Write blanked coordinates and a 0/255 mask. Verify each plane in strips."""
    folder.mkdir()
    keep = valid & ~mask
    for path, array in ((folder / "mask.tif", keep), (dest / "removed.tif", mask)):
        with path.open("xb") as f:
            tifffile.imwrite(f, array.astype(np.uint8) * 255, metadata=None)
        if not np.array_equal(tifffile.imread(path), array.astype(np.uint8) * 255):
            raise ArithmeticError("Mask changed on reload")
    h = hashlib.sha256()
    bounds = [[], []]
    verified = []
    for axis, original in zip("xyz", p):
        path = folder / (axis + ".tif")
        if path.exists():
            raise FileExistsError(path)
        v = tifffile.memmap(
            path, shape=keep.shape, dtype="<f4", photometric="minisblack", metadata=None
        )
        v[:] = original
        v[~keep] = -1.0
        v.flush()
        h.update(v)
        del v
        c = tifffile.memmap(path, mode="r")
        if c.shape != keep.shape:
            raise ArithmeticError("Grid size changed")
        bounds[0].append(float(np.min(c, where=keep, initial=np.inf)))
        bounds[1].append(float(np.max(c, where=keep, initial=-np.inf)))
        stride = max(1, 1000000 // keep.shape[1])
        for i in range(0, len(keep), stride):
            sl = slice(i, i + stride)
            active = keep[sl]
            if not np.array_equal(c[sl][active], original[sl][active]) or np.any(
                c[sl][~active] != -1.0
            ):
                raise ArithmeticError("Coordinate check failed")
        verified.append(c)
    uid = "review-" + h.hexdigest()[:16]
    info = dict(
        format="tifxyz",
        type="seg",
        scale=meta["scale"],
        name=uid,
        uuid=uid,
        source_uuid=meta.get("uuid"),
        status="unreviewed",
        bbox=bounds,
    )
    save(folder / "meta.json", info)
    return verified


def run(src, dest, kernel, threads=4, positive=False, lock=None, fetch_paris19=False):
    src, dest, kernel = map(Path, (src, dest, kernel))
    if dest.exists() or dest.resolve().is_relative_to(src.resolve()):
        raise ValueError("Choose a fresh directory outside the input")
    if not kernel.is_file():
        raise FileNotFoundError(kernel)
    if fetch_paris19:
        print(
            "Downloading registered PHercParis4 files to the source path. About 985 MB.", flush=True
        )
        if src.exists() and (not src.is_dir() or any(x.name not in DIGESTS for x in src.iterdir())):
            raise ValueError("For --fetch-paris19 use a dedicated cache, with no unrelated files")
        for k, digest in DIGESTS.items():
            fetch_to(src / k, ROOT + PARIS19 + k, digest, 329000000, True)
    data = planes(src)
    meta = json.loads((src / "meta.json").read_bytes())
    scale = meta.get("scale")
    if (
        not isinstance(scale, list)
        or len(scale) != 2
        or not np.isfinite(np.array(scale, float)).all()
        or min(scale) <= 0
    ):
        raise ValueError("Expected two positive sampling scales")
    notes = []
    if meta.get("grid_shape") is not None and list(data[0].shape) != meta["grid_shape"]:
        notes.append(
            "The source grid_shape tag differs from the TIFF dimensions. Using measured grid size. Check physical units before any interpretation."
        )
    if meta.get("winding_id_map"):
        notes.append("The optional source winding map is outside this geometry-only export.")
    dest.mkdir(exist_ok=False, parents=True)
    folder = dest / "review-cut.tifxyz"
    start = perf_counter()
    pre, events = scan(data, kernel.resolve(), threads, dest / "input-conflicts.bin")
    target = perf_counter()
    print("Measured", pre["quads"], "quads and", len(events), "conflicting pairs", flush=True)
    mesh = prepare(data, positive_only=positive)
    pairs = paired(mesh, pre, events, positive_only=positive)
    if lock is not None:
        protect = tifffile.imread(lock)
        if protect.dtype.kind not in "iub" or np.any(protect < 0):
            raise ValueError("Use nonnegative integer locks")
        protect = protect > 0
    else:
        protect = None
    mask, plan = solve_sparse(mesh, pairs, protect)
    if protect is not None and (mask & protect).any():
        raise ArithmeticError("Protected vertex lost")
    q = plan["choice"]["quads"]
    good = int(mesh.valid.sum() - mask.sum())
    print("Selected", plan["choice"]["method"], "with", q, "retained quads", flush=True)
    valid = mesh.valid
    del mesh, pairs, events
    reloaded = write_same_grid(src, folder, dest, data, valid, mask, meta)
    del data, mask, valid, protect
    gc.collect()
    saved = perf_counter()
    post, _ = scan(reloaded, kernel.resolve(), threads, dest / "output-conflicts.bin")
    finish = perf_counter()
    if post["pairs"] or post["quads"] != q or not post["positive"]:
        raise ArithmeticError("On-disk surface failed geometric validation")
    if positive and q != post["positive"]:
        raise ArithmeticError("Positive-only output has extra support")
    report = dict(
        source_shape=list(reloaded[0].shape),
        valid_vertices_after=good,
        operator_alerts=notes,
        positive_only=positive,
        measured_input=pre,
        measured_output=post,
        positions_rechecked=True,
        planning=plan,
        timing_seconds=dict(
            input=target - start,
            plan_export_reload=saved - target,
            output_check=finish - saved,
            total=finish - start,
        ),
        threads=threads,
    )
    save(dest / "verification.json", report)
    return report


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("src", type=Path)
    cmd.add_argument("dest", type=Path)
    cmd.add_argument("--kernel", type=Path, required=True)
    cmd.add_argument("--threads", type=int, default=4)
    cmd.add_argument(
        "--positive",
        action="store_true",
        help="Invalidate Z <= 0 before planning. Scores use that subset.",
    )
    cmd.add_argument("--lock", type=Path)
    cmd.add_argument(
        "--fetch-paris19",
        action="store_true",
        help="Use only when authorized to download this dataset",
    )
    result = run(**vars(cmd.parse_args()))
    print(json.dumps(result["planning"]["choice"], indent=2))
    for note in result["operator_alerts"]:
        print("Review needed.", note)
    print("Verified zero transverse pairs on both diagonals. Inspect the CT before use.")
