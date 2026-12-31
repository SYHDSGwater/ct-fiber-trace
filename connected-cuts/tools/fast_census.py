"""Python adapter for sweep.cpp. Use the signed input grid, with masks applied."""

from __future__ import annotations
import json
import os
import subprocess
import sys
import numpy as np

VERSION = "6c180b1fb7fece631ee9affe7da0ef6f3d23109d"
BLOB = "acda4c2daa059f1cd2242de30f6224292c143a3d"


def command(rows, cols, workers, tool=None):
    if tool is not None:
        args = [str(tool)]
    elif "VC_SWEEP" in os.environ:
        args = [os.environ["VC_SWEEP"]]
    elif sys.platform == "win32" and "VC_LINUX_TOOLING" in os.environ:
        src = os.environ["VC_LINUX_TOOLING"].rstrip("/")
        args = ["wsl.exe", "-d", "Ubuntu-24.04", "--exec", src + "/bin/sweep"]
    else:
        raise RuntimeError("Set VC_SWEEP to the executable you built from sweep.cpp")
    if not 1 <= workers <= 16:
        raise ValueError("Use 1 to 16 threads")
    return args + [str(int(rows)), str(int(cols)), str(int(workers))]


def check_record(meta, data, shape):
    n = (shape[0] - 1) * (shape[1] - 1)
    if data.shape != (meta["pairs"], 3) or data.dtype != np.dtype("<u4"):
        raise ValueError("Unexpected data type or size")
    if not 0 <= meta["positive"] <= meta["quads"] <= n or not meta["quads"]:
        raise ValueError("Invalid input support")
    counts = np.zeros((2, 2), np.int64)
    for start in range(0, len(data), 250000):
        a, b, bits = data[start : start + 250000].T
        if np.any((a >= b) | (b >= n) | (bits > 511) | ((bits & 255) == 0)):
            raise ValueError("Invalid event")
        for d in [0, 1]:
            for j in range(4):
                z = (bits >> (4 * d + j)) & 1
                counts[0, d] += int(z.sum())
                counts[1, d] += int((z & ((bits >> 8) & 1)).sum())
    for i, entry in enumerate(["both", "above"]):
        for d, y in enumerate(counts[i]):
            if y != meta[entry][d]["transverse"]:
                raise ValueError("Inconsistent contact count")


def unpack(data, shape):
    """Restore diagonal, quad row / col and incident face on both sides."""
    w = shape[1] - 1
    p, q, flags = data.T
    rows = []
    for i in range(8):
        take = ((flags >> i) & 1) != 0
        x = p[take].astype(np.int32)
        y = q[take].astype(np.int32)
        col = lambda k: np.full(len(x), k, np.int32)
        rows.append(
            np.column_stack(
                (col(i // 4), x // w, x % w, col((i // 2) % 2), y // w, y % w, col(i % 2))
            )
        )
    return np.concatenate(rows, axis=0)


def run(grid, workers=4, executable=None):
    if grid.dtype != np.float32 or grid.ndim != 3 or grid.shape[2] != 3 or min(grid.shape[:2]) < 2:
        raise ValueError("Expected float32 XYZ data")
    h, w = grid.shape[:2]
    if h * w > 18000000:
        raise ValueError("Use the planar file input for large arrays")
    payload = np.ascontiguousarray(np.moveaxis(grid, -1, 0), dtype="<f4")
    proc = subprocess.run(
        command(h, w, workers, executable),
        input=payload.tobytes(),
        capture_output=True,
        timeout=1200,
    )
    if proc.returncode:
        raise RuntimeError("Sweep failed. " + proc.stderr.decode("utf-8", "replace")[-300:])
    stat = json.loads(proc.stderr)
    data = np.frombuffer(proc.stdout, dtype="<u4").reshape(-1, 3)
    check_record(stat, data, (h, w))
    return stat, data


def pairs_for(grid, workers=4, executable=None):
    """The geometry, valid mask and measured conflict set travel together."""
    from grid import unique_pairs

    a = grid.xyz.copy()
    a[~grid.valid] = -1.0
    record, bits = run(a, workers, executable)
    if record["quads"] != int(grid.ok.sum()):
        raise ValueError("Grid support mismatch")
    h, w = grid.ok.shape
    p, q = bits[:, :2].astype(np.int64).T
    pairs = unique_pairs(grid, p // w, p % w, q // w, q % w)
    if len(pairs) != len(bits):
        raise ValueError("Duplicate pairs")
    return pairs, record
