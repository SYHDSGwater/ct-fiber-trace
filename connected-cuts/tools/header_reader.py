"""Read a surface, invoke the frozen Villa census core, emit an explicit adapter record."""

from pathlib import Path
import argparse, io, json, os, struct, subprocess
import numpy as np
import tifffile


def xyz(folder, certificate=False):
    raw = [tifffile.imread(folder / (a + ".tif")) for a in "xyz"]
    if any(v.dtype != np.float32 or v.ndim != 2 or v.shape != raw[0].shape for v in raw):
        raise ValueError("Expected native float32 XYZ planes of identical shape")
    g = np.stack(raw, axis=-1)
    for name in ("mask.tif", "mask.png"):
        p = folder / name
        if not p.exists():
            continue
        if name == "mask.tif":
            mask = tifffile.imread(p)
        else:
            from PIL import Image

            with Image.open(p) as f:
                mask = np.array(f)
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape != g.shape[:2]:
            raise ValueError("Mask and grids disagree")
        g[mask < 255] = -1.0
    g[~np.isfinite(g).all(2)] = -1.0
    if not certificate:
        g[g[..., 2] <= 0] = -1.0
    return g


def census(grid, detail=False, threads=4):
    if grid.dtype != np.float32 or grid.ndim != 3 or grid.shape[-1] != 3:
        raise ValueError("Expected an XYZ float32 grid")
    cmd = [os.environ["VC_CHECKED_KERNEL"]]
    cmd.extend(["pairs" if detail else "counts", str(threads)])
    result = subprocess.run(
        cmd,
        input=struct.pack("<ii", *grid.shape[:2])
        + np.ascontiguousarray(grid, dtype="<f4").tobytes(),
        capture_output=True,
        timeout=600,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Kernel exited {result.returncode}: " + result.stderr.decode(errors="replace")[-250:]
        )
    f = io.BytesIO(result.stdout)
    records = []
    pairs = []
    for diagonal in range(2):
        vals = list(map(int, f.readline().split()))
        if len(vals) != 6 or vals[0] != diagonal:
            raise ValueError("Invalid kernel record")
        records.append(
            dict(
                zip(
                    ("diagonal", "triangles", "transverse", "coplanar", "grazing", "quads_dropped"),
                    vals,
                )
            )
        )
        if detail:
            p = np.frombuffer(f.read(24 * vals[2]), dtype="<i4").reshape(vals[2], 6)
            pairs.append(np.column_stack((np.full(len(p), diagonal, np.int32), p)))
    if f.read():
        raise ValueError("Unexpected trailing bytes from kernel")
    record = dict(
        grid_rows=int(grid.shape[0]),
        grid_cols=int(grid.shape[1]),
        tool="Matched-grid adapter using the unmodified Villa header (not the packaged CLI)",
        villa_commit="6c180b1fb7fece631ee9affe7da0ef6f3d23109d",
        header_blob="acda4c2daa059f1cd2242de30f6224292c143a3d",
        parameters=dict(exclude=1, maxedge=60, cell=40, touch_tolerance=0.001),
        census=records,
    )
    return record, (np.concatenate(pairs, axis=0) if detail else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("surface", type=Path)
    p.add_argument("-o", required=True, type=Path)
    args = p.parse_args()
    record, _ = census(xyz(args.surface))
    with args.o.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2)
    print([(o["triangles"], o["transverse"]) for o in record["census"]])
