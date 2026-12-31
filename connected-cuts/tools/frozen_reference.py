"""Compare one input to the unmodified Windcheck v0.3.2 mask selector.

Supply your own trusted upstream source checkout and locally built sweep.
No displacement or upstream certificate generation is attempted.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

from component_cut import export
from fast_census import pairs_for
from grid import describe, read
from strip_cost import measure

UPSTREAM = "b9f5e1364bd624b9912db7743cc6d6ea66d6e090"
FILES = {
    "atlas": "da056bb805bcbe1263e63ea2f845b0c40c66a3ee",
    "intrinsic": "f3f7a9bc5f75d34b650806d1686a3a754479e60a",
    "certificate": "cb9a5717a5a4fbbdf1ac46af0533ff5fcd212854",
    "classify": "cc62752f9cb40a411e75421f2053f8ce82500ba0",
    "__init__": "68f8b66607a43b8fa11d75158793b9c57e582426",
    "tifxyz": "4afe37706b96d6aca0ecfb2dcc2a782714217a51",
    "excise": "546fa02c2efa83fce822639240bacdcdb5bcd054",
    "check": "d0db694faff83048cd77ed39e648f9d86b356837",
}


def engine(directory):
    directory = Path(directory).resolve()
    for mod, expected in FILES.items():
        body = (directory / (mod + ".py")).read_bytes()
        header = ("blob " + str(len(body))).encode() + bytes([0])
        if hashlib.sha1(header + body).hexdigest() != expected:
            raise ValueError("Use the original LF source file for " + mod)
    sys.path.insert(0, str(directory.parent))
    from windcheck import excise as selector

    if Path(selector.__file__).resolve().parent != directory:
        raise ValueError("Unexpected import path")
    return selector


def select(selector, g, pairs):
    start = time.monotonic()
    rec = dict(
        commit=UPSTREAM,
        solver_policy=selector.frozen_policy_hash(),
        constraints=len(pairs),
        already_clean=not len(pairs),
    )
    mask = np.zeros_like(g.valid)
    if len(pairs):
        source = g.xyz.astype(np.float64)
        support = selector.retained_quads(source, g.valid, 60.0)
        if not np.array_equal(support, g.ok):
            raise ValueError("Mismatched ground set")
        w = g.ok.shape[1]
        rows = []
        for a, b in pairs:
            p = selector.quad_corners(*divmod(int(a), w))
            q = selector.quad_corners(*divmod(int(b), w))
            positions = sorted(set(p) | set(q))
            if len(positions) != 8:
                raise ValueError("Adjacent quads")
            rows.append(dict(coverage=positions))
        result = selector.select_global_frozen(rows, source, support, (), area_grid=g.area)
        if result["status"] != "ok":
            raise RuntimeError("Mask selector returned " + str(result["status"]))
        if result["chosen"]:
            i, j = np.asarray(result["chosen"], dtype=np.int64).T
            mask[i, j] = True
        rec.update(
            scipy=result["scipy_version"],
            timings=result["timings"],
            methods=dict(Counter(x["method"] for x in result["components"])),
        )
    rec["seconds"] = time.monotonic() - start
    return mask, rec


def run_one(directory, dest, selector, kernel, threads=2):
    if dest.exists():
        raise FileExistsError("Use a fresh destination")
    g = read(directory)
    pairs, pre = pairs_for(g, threads, kernel)
    cut, note = select(selector, g, pairs)
    score = describe(g, cut, pairs)
    if score["unresolved_pairs"]:
        raise ArithmeticError("Unresolved transverse pairs")
    note.update(before=pre, score=score, trim=measure(g, cut))
    fresh = export(directory, dest, g, cut, dict(choice=score))
    checked = read(fresh)
    remaining, post = pairs_for(checked, threads, kernel)
    if len(remaining) or post["quads"] != score["quads"]:
        raise ArithmeticError("Export mismatch")
    note.update(after=post, area=float(g.area.sum()), identical_on_survivors=True)
    with (dest / "verification.json").open("x", encoding="utf-8") as target:
        json.dump(note, target, indent=2, allow_nan=False)
    return note


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--engine", type=Path, required=True, help="Trusted v0.3.2 src/windcheck")
    p.add_argument("--kernel", type=Path, required=True)
    args = p.parse_args()
    data = run_one(args.source, args.output, engine(args.engine), args.kernel)
    print(json.dumps(dict(score=data["score"], trim=data["trim"]), indent=2))


if __name__ == "__main__":
    main()
