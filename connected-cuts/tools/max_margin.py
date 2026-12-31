"""Select a maximum number of additional cells from the frozen margin proposal.

The conservative answer, all positions and the source address witnesses
are fixed. The only remaining operation is choosing a subset of new sites.
A stopped search reports lower/upper bounds and never asserts optimality.
"""

from __future__ import annotations
from pathlib import Path
import argparse, json
import numpy as np
from chart_lift import measure, prune, subset, domain, LIMITS
from check_choices import audit
from fine_strip import scale, deliver
from grid import read
from late_cut import check_parent
from margin_choices import augment
from run_cut import dump
from source_margin import check_chart, replay
from strip_cost import cells


def verify_count(base, full, output, locked, errors, limit):
    prior = base.valid | locked
    protected = cells(prior) & full.ok
    optional = ~protected[full.ok & ~base.ok]
    return audit(protected, full.ok, prior, full.valid, output.valid, errors[optional], limit)


def extend(
    dest,
    source,
    old,
    new,
    base,
    full,
    pitch,
    kernel,
    workers,
    limit=1.0,
    budget=50000,
    proposed=None,
):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    delta = check_parent(full, base)
    requested = full.ok & ~base.ok
    guess, errors, scores = measure(
        source.xyz,
        domain(source, old),
        domain(source, new),
        full.xyz,
        base.valid,
        requested,
        proposed,
    )
    locked, _, prior = prune(base, full, delta, errors, limit)
    sites, accepted, search = augment(base, full, locked, errors, limit, budget)
    report, out = deliver(
        base, dest, np.flatnonzero(sites), full.xyz[sites], pitch, kernel, workers
    )
    if not np.array_equal(base.valid | sites, out.valid) or not np.array_equal(
        accepted, out.ok & ~base.ok
    ):
        raise ArithmeticError("An offered site failed the separate raster checks")
    ids, uv = subset(guess, accepted)
    for name, witness in [("offered", guess), ("witness", (ids, uv))]:
        with (dest / (name + ".npz")).open("xb") as f:
            np.savez_compressed(f, ids=witness[0], uv=witness[1])
    with np.load(dest / "witness.npz", allow_pickle=False) as f:
        proof = f["ids"], f["uv"]
    result = check_chart(source, old, new, base, full, out, limit, proof)
    if result["verified_cells"] != prior["added"] + search["further"]:
        raise ArithmeticError("Inconsistent count")
    test = dict(proved=False)
    if not search["limited"]:
        test = verify_count(base, full, out, locked, errors, limit)
        if test["checked_extra"] != search["further"]:
            raise ArithmeticError("Mismatched optimum")
    info = dict(
        limit=limit, offered=scores, prior=prior, search=search, independent=test, check=result
    )
    dump(dest / "source.json", info)
    return info, report, out


def check(dest, source, old, new, base, full, pitch, kernel, workers, limit):
    actual = replay(dest, source, old, new, base, full, pitch, kernel, workers, limit)
    out = read(dest / "margin.tifxyz")
    with np.load(dest / "offered.npz", allow_pickle=False) as f:
        guess = f["ids"], f["uv"]
    with np.load(dest / "witness.npz", allow_pickle=False) as f:
        expected = subset(guess, out.ok & ~base.ok)
        if not np.array_equal(f["ids"], expected[0]) or not np.array_equal(f["uv"], expected[1]):
            raise ValueError("Changed the witness at a retained point")
    _, errors, scores = measure(
        source.xyz,
        domain(source, old),
        domain(source, new),
        full.xyz,
        base.valid,
        full.ok & ~base.ok,
        guess,
    )
    locked, _, prior = prune(base, full, check_parent(full, base), errors, limit)
    if (locked & ~out.valid).any():
        raise ValueError("Lost a protected position")
    info = json.loads((dest / "source.json").read_bytes())
    if info["limit"] != limit or info["offered"] != scores or info["check"] != actual:
        raise ValueError("Unexpected summary")
    for key in ("sites", "added", "worst_micro"):
        if info["prior"][key] != prior[key]:
            raise ValueError("Unexpected starting point")
    extra = actual["verified_cells"] - prior["added"]
    if info["search"]["further"] != extra:
        raise ValueError("Incorrect added count")
    if info["independent"]["proved"]:
        checked = verify_count(base, full, out, locked, errors, limit)
        if checked != info["independent"] or extra != info["search"]["upper"]:
            raise ValueError("The proof does not match the claim")
    else:
        # Recompute bounds when capped. Do not treat them as an exact proof.
        _, _, stats = augment(
            base, full, locked, errors, limit, info["search"]["node_budget_per_region"]
        )
        if stats != info["search"]:
            raise ValueError("Mismatched limited search")
    return info


def run(mode, fine, dest, kernel, workers=2, limit=1.0, budget=50000):
    if (
        mode not in ("make", "check")
        or limit not in LIMITS
        or not 1 <= workers <= 16
        or not 1 <= budget <= 2000000
    ):
        raise ValueError("Unsupported mode, threshold or budget")
    if mode == "make" and (
        dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(fine.resolve())
    ):
        raise FileExistsError("Choose a new destination outside the paired run")
    a = fine / "original/input.tifxyz"
    b = fine / "variant/input.tifxyz"
    c = fine / "strict/review-cut.tifxyz"
    d = fine / "delivery/margin.tifxyz"
    if not np.array_equal(scale(a), scale(b)) or not np.array_equal(scale(c), scale(d)):
        raise ValueError("Mismatch within a pair of scales")
    src = read(b)
    earlier = read(a)
    check_parent(src, earlier)
    if not np.array_equal(src.valid[::4, ::4], earlier.valid[::4, ::4]):
        raise ValueError("Decimated supports differ")
    old = earlier.valid
    del earlier
    args = dest, src, old, src.valid, read(c), read(d), scale(c), kernel, workers, limit
    if mode == "make":
        return extend(*args, budget=budget)[0]
    return check(*args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("make", "check"))
    for key in ("fine", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--budget", type=int, default=50000)
    parser.add_argument("--limit", type=float, choices=LIMITS, default=1.0)
    data = run(**vars(parser.parse_args()))
    print(
        "Conservative",
        data["prior"]["added"],
        "Selected",
        data["check"]["verified_cells"],
        "Upper bound",
        data["prior"]["added"] + data["search"]["upper"],
    )
    print("Maximum verified for this locked set and these witnesses", data["independent"]["proved"])
