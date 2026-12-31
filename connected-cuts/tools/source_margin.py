"""Build or recheck a fixed-raster margin with a continuous error certificate.

Supply the directory produced by fine_strip.py. Both unflattened and both
flattened surfaces are required. No rerun of the flattener occurs here.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from chart_certificate import MICRO, UNIT
from chart_lift import LIMITS, domain, measure, prune, subset
from fine_guard import guarded
from fine_strip import deliver, scale, verify
from grid import read
from late_cut import check_parent
from run_cut import dump


def prepare(source, regular, expanded, base, full, limit=1.0, sensitivity=False):
    if limit not in LIMITS:
        raise ValueError("Unknown threshold")
    if (regular & ~expanded).any() or not np.array_equal(regular[::4, ::4], expanded[::4, ::4]):
        raise ValueError("Expected the same decimated support and a fine extension")
    old = domain(source, regular)
    offered = domain(source, expanded)
    added = check_parent(full, base)
    requested = full.ok & ~base.ok
    proposal, err, scores = measure(source.xyz, old, offered, full.xyz, base.valid, requested)
    screens = {}
    for t in LIMITS:
        if not sensitivity and t != limit:
            continue
        keep, change, stats = prune(base, full, added, err, t)
        screens[str(t)] = stats
        if t == limit:
            select = keep
            proof = subset(proposal, change)
    data = dict(selection=scores, retained=screens, limit=limit, units_per_cell=UNIT)
    return select, proof, data


def check_chart(source, regular, expanded, base, full, output, limit, proof):
    check_parent(full, output)
    active = check_parent(output, base)
    changed = output.ok & ~base.ok
    a, b = domain(source, regular), domain(source, expanded)
    _, error, stats = measure(source.xyz, a, b, output.xyz, base.valid, changed, proof)
    if (error < 0).any() or (error > limit * MICRO).any():
        raise ValueError("A new cell failed the source bound")
    return dict(
        verified_cells=len(error),
        verified_vertices=stats["vertices"],
        verified_sites=int(active.sum()),
        max_error_millionths=int(error.max()) if len(error) else None,
    )


def build(
    dest,
    source,
    regular,
    expanded,
    base,
    full,
    pitch,
    kernel,
    workers=2,
    limit=1.0,
    sensitivity=False,
):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    sites, proof, info = prepare(source, regular, expanded, base, full, limit, sensitivity)
    initial, out = deliver(
        base, dest, np.flatnonzero(sites), full.xyz[sites], pitch, kernel, workers
    )
    if not np.array_equal(out.valid, base.valid | sites):
        raise ArithmeticError("The geometry filter rejected a proposed addition")
    path = dest / "witness.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, ids=proof[0], uv=proof[1])
    with np.load(path, allow_pickle=False) as f:
        read_back = (f["ids"], f["uv"])
    check = check_chart(source, regular, expanded, base, full, out, limit, read_back)
    if check["verified_cells"] != initial["new_quads"] or not initial["checked"]:
        raise ArithmeticError("Proof does not cover the new surface")
    info.update(check=check)
    dump(dest / "source.json", info)
    return info, initial, out


def replay(dest, source, regular, expanded, base, full, pitch, kernel, workers, limit):
    path = dest / "margin.tifxyz"
    output = read(path)
    if not np.array_equal(scale(path), pitch):
        raise ValueError("Raster pitch changed")
    with np.load(dest / "witness.npz", allow_pickle=False) as f:
        witness = f["ids"], f["uv"]
    checks = check_chart(source, regular, expanded, base, full, output, limit, witness)
    add = output.valid & ~base.valid
    ids = np.flatnonzero(add)
    pts = output.xyz[add]
    x, v, report = guarded(base, ids, pts, pitch, kernel, workers)
    if not np.array_equal(v, output.valid) or not np.array_equal(x[v], output.xyz[v]):
        raise ValueError("A position failed the independent geometry check")
    verify(base, output, ids, pts, pitch, report, kernel, workers)
    return checks


def run(mode, fine, dest, kernel, workers=2, limit=1.0, sensitivity=False):
    if mode not in ("make", "check") or limit not in LIMITS or not 1 <= workers <= 16:
        raise ValueError("Unsupported mode, threshold or thread count")
    if mode == "make" and (
        dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(fine.resolve())
    ):
        raise FileExistsError("Choose a new destination outside the paired run")
    a = fine / "original" / "input.tifxyz"
    b = fine / "variant" / "input.tifxyz"
    c = fine / "strict" / "review-cut.tifxyz"
    d = fine / "delivery" / "margin.tifxyz"
    if not np.array_equal(scale(a), scale(b)) or not np.array_equal(scale(c), scale(d)):
        raise ValueError("Mismatch within a pair of scales")
    g = read(b)
    q = read(a)
    check_parent(g, q)
    if not np.array_equal(g.valid[::4, ::4], q.valid[::4, ::4]):
        raise ValueError("The decimated input masks differ")
    regular = q.valid
    del q
    base = read(c)
    full = read(d)
    check_parent(full, base)
    args = dest, g, regular, g.valid, base, full, scale(c), kernel, workers, limit
    if mode == "make":
        info, _, _ = build(*args, sensitivity=sensitivity)
        print("Original margin", info["selection"]["offered_cells"])
        return info["check"]
    return replay(*args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("make", "check"))
    for name in ("fine", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--kernel", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--limit",
        type=float,
        choices=LIMITS,
        default=1.0,
        help="Maximum native voxel error anywhere on each added quad",
    )
    p.add_argument(
        "--sensitivity",
        action="store_true",
        help="Also count support at the other limits during creation",
    )
    request = p.parse_args()
    counts = run(**vars(request))
    print("Covered by certificate", counts["verified_cells"], "new quads")
    if counts["verified_cells"]:
        print("Bound on maximum source error", counts["max_error_millionths"] / MICRO, "voxels")
    else:
        print("No new samples accepted")
