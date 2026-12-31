"""Make or check a local omission-only obstruction on a supplied grid.

The proof contains no trusted area, coordinate, pair, or pass-count input.
The checker reconstructs the selected eight-connected core and remeasures
the contacts, using the historical diagonal tests unless --union is set.
"""

from __future__ import annotations
import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
from area_bound import check_integer_dual, dual, enclose, UNIT
from depth_cut import census
from grid import read
from small_core import audit, generate, Undecided


def inputs(g, pairs, label):
    if type(label) is not int or label not in g.core:
        raise ValueError("This must be an eight-connected core of the supplied grid")
    mask = g.labels == label
    ids = np.flatnonzero(mask)
    if not len(ids):
        raise ValueError("Missing label")
    internal = pairs[mask.ravel()[pairs].all(axis=1)]
    if not len(internal):
        raise ValueError("No internal contact for this core")
    uv = np.stack(np.divmod(ids, g.ok.shape[1]), axis=1)
    cost, upper, _ = enclose(g, mask)
    cost = cost[ids]
    if sum(map(int, cost)) + 4 * len(cost) != upper:
        raise ArithmeticError("Area mismatch")
    local = np.searchsorted(ids, internal)
    return uv, cost, local


def identity(uv, cost, local):
    h = hashlib.sha256()
    for a in (uv, cost, local):
        h.update(np.asarray(a.shape, dtype="<i8").tobytes())
        h.update(np.ascontiguousarray(a, dtype="<i8").tobytes())
    return h.hexdigest()


def prove(uv, cost, local, max_nodes=30000):
    charge, _ = dual(local, cost)
    lower = check_integer_dual(local, charge, cost)
    total = sum(map(int, cost)) + 4 * len(cost)
    if 10 * lower > total:
        data = dict(method="packing", charges=charge.tolist())
    else:
        tree, _ = generate(uv, cost, local, max_nodes)
        data = dict(method="corners", branches=tree)
    return dict(data, instance=identity(uv, cost, local))


def verify(uv, cost, local, proof):
    if proof["instance"] != identity(uv, cost, local):
        raise ValueError("Not the same weighted contact instance")
    total = sum(map(int, cost)) + 4 * len(cost)
    if proof["method"] == "packing":
        q = proof["charges"]
        if (
            type(q) is not list
            or len(q) != len(local)
            or any(type(i) is not int or not 0 <= i < 2**62 for i in q)
        ):
            raise ValueError("Expected one integer per edge")
        lower = check_integer_dual(local, np.asarray(q, np.int64), cost)
        info = dict(
            loss_lower=lower,
            area_upper=total,
            upper=1 - lower / total,
            positive_edges=sum(i > 0 for i in q),
        )
    elif proof["method"] == "corners":
        info = audit(uv, cost, local, proof["branches"])
    else:
        raise ValueError("Unknown certificate type")
    if info["area_upper"] != total or 10 * info["loss_lower"] <= total:
        raise ValueError("Failed the strict area threshold")
    return dict(
        info,
        method=proof["method"],
        cells=len(cost),
        internal_pairs=len(local),
        units_per_voxel_squared=UNIT,
        excludes_ninety=True,
    )


def run(mode, source, label, file, kernel, workers=2, union=False, max_nodes=30000):
    if mode not in ("make", "check"):
        raise ValueError("Expected make or check")
    if mode == "make" and (
        file.exists() or file.is_symlink() or file.resolve().is_relative_to(source.resolve())
    ):
        raise FileExistsError("Use a new proof path outside the input")
    if not 1 <= workers <= 16:
        raise ValueError("Choose 1 to 16 threads")
    g = read(source)
    combined, old, _, _ = census(g, kernel, workers)
    data = inputs(g, combined if union else old, label)
    if mode == "make":
        proof = dict(prove(*data, max_nodes=max_nodes), label=label, union=union)
        verify(*data, proof)
        with file.open("x", encoding="utf8") as out:
            json.dump(proof, out, allow_nan=False, separators=(",", ":"))
    with file.open(encoding="utf8") as f:
        proof = json.load(f)
    if type(proof["label"]) is not int or proof["label"] != label or proof["union"] is not union:
        raise ValueError("Core label or rule does not match the request")
    return dict(verify(*data, proof), label=label, union=union)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("make", "check"))
    p.add_argument("source", type=Path, help="Uncut XYZ at the stage to test")
    p.add_argument(
        "label",
        type=int,
        help="Core label at this stage, from the initial connected-component calculation",
    )
    p.add_argument("file", type=Path)
    p.add_argument(
        "--kernel", type=Path, required=True, help="Local executable built with --extended"
    )
    p.add_argument("--union", action="store_true", help="Also include positive-depth pairs")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-nodes", type=int, default=30000)
    try:
        print(json.dumps(run(**vars(p.parse_args())), indent=2))
    except Undecided as error:
        p.exit(2, "Undecided. " + str(error) + "\n")
