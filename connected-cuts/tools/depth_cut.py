"""Cut the union of historical transverse witnesses and positive-depth contacts.

This interface consumes the extended 17-bit output stream only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from component_cut import export
from fast_census import command, check_record
from grid import read, unique_pairs
from run_cut import load_locks, check_written, dump
from strip_solver import solve


def decode(g, blob, info):
    rows = np.frombuffer(blob, dtype="<u4").reshape(-1, 3)
    if info.get("minimum_depth") != 1e-7 or len(rows) != info.get("pairs"):
        raise ValueError("Expected the output of build_sweep.py --extended")
    if np.any(rows[:, 2] >= (1 << 17)):
        raise ValueError("Unexpected mask bits")
    hist = rows[(rows[:, 2] & 255) != 0].copy()
    hist[:, 2] &= 511
    record = dict(info, pairs=len(hist))
    check_record(record, hist, g.valid.shape)
    flags = rows[:, 2] >> 9
    if np.any((flags == 0) & ((rows[:, 2] & 255) == 0)):
        raise ValueError("Blank conflict")
    counts = [sum(int(((flags >> k) & 1).sum()) for k in range(d, d + 4)) for d in (0, 4)]
    if counts != info.get("positive_penetration"):
        raise ValueError("Unexpected contact totals")
    w = g.ok.shape[1]

    def unique(a):
        p, q = a[:, :2].astype(np.int64).T
        out = unique_pairs(g, p // w, p % w, q // w, q % w)
        if len(out) != len(a):
            raise ValueError("Repeated conflict")
        return out

    pairs = unique(rows)
    old = unique(hist)
    deep = unique(rows[flags != 0])
    data = dict(
        info,
        historical_pairs=len(old),
        positive_depth_pairs=len(deep),
        union_pairs=len(pairs),
        additional_pairs=len(pairs) - len(old),
        historical_only=len(pairs) - len(deep),
    )
    return pairs, old, deep, data


def census(g, program, workers=2):
    if g.valid.size > 18000000:
        raise ValueError("This in-memory interface is for ordinary grids")
    x = g.xyz.copy()
    x[~g.valid] = -1.0
    planes = np.ascontiguousarray(np.moveaxis(x, -1, 0), dtype="<f4")
    result = subprocess.run(
        command(*g.valid.shape, workers, program),
        input=planes.tobytes(),
        capture_output=True,
        timeout=1200,
    )
    if result.returncode:
        raise RuntimeError(
            "Extended sweep failed. " + result.stderr.decode("utf8", "replace")[-260:]
        )
    meta = json.loads(result.stderr)
    if meta["quads"] != int(g.ok.sum()):
        raise ValueError("Support mismatch")
    return decode(g, result.stdout, meta)


def execute(src, dest, kernel, mode="area", lock=None, workers=2):
    if dest.exists() or dest.resolve().is_relative_to(src.resolve()):
        raise ValueError("Supply a fresh output directory outside the input")
    t = time.monotonic()
    g = read(src)
    fixed = load_locks(lock, g)
    pairs, _, _, before = census(g, kernel, workers)
    if not before["positive"]:
        raise ValueError("Empty positive-Z surface")
    mask, log = solve(g, pairs, fixed, mode)
    if np.any(mask & fixed):
        raise ArithmeticError("Lost operator lock")
    written = export(src, dest, g, mask, log)
    support = check_written(g, written, mask, pairs, None, workers)
    observed, _, _, after = census(read(written), kernel, workers)
    if len(observed) or not after["positive"]:
        raise ValueError("Post-cut check failed")
    support.update(geometric_recheck=True)
    out = dict(
        before=before,
        after=after,
        check=support,
        choice=log["choice"],
        elapsed_seconds=time.monotonic() - t,
    )
    dump(dest / "verification.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--mode", choices=("area", "strip"), default="area")
    p.add_argument("--lock", type=Path)
    p.add_argument("--kernel", type=Path, required=True, help="Executable produced with --extended")
    p.add_argument("--workers", type=int, default=2)
    result = execute(**vars(p.parse_args()))
    print(
        "Input conflicts",
        result["before"]["historical_pairs"],
        "additional pairs",
        result["before"]["additional_pairs"],
    )
    print(
        "Output conflicts",
        result["after"]["union_pairs"],
        "core gate",
        result["choice"]["core_pass"],
    )
