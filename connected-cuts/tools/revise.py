"""Revise a cut without sacrificing the declared coverage or component measures.

The uncut parent is required. Restored positions come from that parent only.
See UPGRADE.md for scope, including how numerical exposure is compared.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import time
import hashlib
import numpy as np
from scipy import ndimage as ndi
from component_cut import export
from depth_cut import census
from grid import read, retained
from late_cut import check_parent
from merge_graph import graph, offer
from run_cut import dump, load_locks
from strip_cost import measure, CROSS

TOL = 1e-12
FINE = 1e-9
PRICE = (0.0, 0.05, 0.25)


def amounts(g, keep, connection):
    child, n = ndi.label(keep, connection)
    labels = child[keep]
    parent = np.zeros(n + 1, np.int32)
    parent[labels] = g.labels[keep]
    mass = np.bincount(labels, weights=g.area[keep], minlength=n + 1)
    best = np.zeros_like(g.total)
    np.maximum.at(best, parent, mass)
    return dict(
        total=float(best.sum() / g.total.sum()),
        core=(best[g.core] / g.total[g.core]).tolist(),
        pieces=int((mass > 0.0).sum()),  # Positive-area pieces only, for backwards compatibility.
        components=int(n),  # Including zero-area pieces, as used by piece_guard.verify.
    )


def record(g, cut, keep):
    trim = measure(g, cut)
    eight = amounts(g, keep, np.ones((3, 3), bool))
    four = amounts(g, keep, CROSS)
    return dict(
        raw=float(g.area[keep].sum() / g.total.sum()),
        quads=int(keep.sum()),
        strip=trim["fraction"],
        trim_quads=trim["eligible"],
        fallback=trim["fallback"],
        omitted=int(cut.sum()),
        eight=eight,
        four=four,
    )


def core(a):
    return np.array(a["eight"]["core"] + a["four"]["core"])


def indicators(a):
    return np.r_[[a["raw"], a["strip"], a["eight"]["total"], a["four"]["total"]], core(a)]


def status(a, b):
    if b["fallback"] and not a["fallback"]:
        return "empty strip"
    if ((core(a) >= 0.9) & (core(b) < 0.9)).any():
        return "new failed component"
    delta = indicators(b) - indicators(a)
    if (delta < -TOL).any():
        return "coverage loss"
    if not (delta > FINE).any():
        return "tie"
    return "improves"


def score(r):
    return (-int((core(r) < 0.9).sum()), r["raw"] + 0.1 * r["strip"])


def exposure(keep, pairs):
    return keep.ravel()[pairs].all(axis=1)


def validate(g, prior, historical, union, locks):
    keep = retained(g, prior)
    if not keep.any() or exposure(keep, historical).any():
        raise ValueError("Expected a nonempty prior covering all historical pairs")
    if locks.dtype != bool or locks.shape != prior.shape or np.any(locks & (~g.valid | prior)):
        raise ValueError("Lock shape, validity or prior conflict")
    carried = exposure(keep, union)
    start = record(g, prior, keep)
    return start, carried


def revise(g, prior, candidates, historical, union, locks=None):
    if locks is None:
        locks = np.zeros_like(prior)
    start, carried = validate(g, prior, historical, union, locks)
    if len(candidates) < 1:
        raise ValueError("Supply at least one proposed cut")
    accepted = [("prior", prior, start)]
    seen = {hashlib.sha256(np.packbits(prior)).digest(): "prior"}
    events = []

    def consider(cut, name, kind, data=None):
        log = dict(name=name, source=kind)
        if data is not None:
            log["optimization"] = data
        events.append(log)
        if np.any(locks & cut):
            raise ValueError("Both masks must preserve operator locks")
        key = hashlib.sha256(np.packbits(cut)).digest()
        if key in seen:
            log.update(status="repeat", same_as=seen[key])
            return
        seen[key] = name
        keep = retained(g, cut)
        if exposure(keep, historical).any():
            raise ValueError("A supplied or recombined cut left historical contacts")
        if (exposure(keep, union) & ~carried).any():
            if kind == "combination":
                raise ArithmeticError("Unexpected exposure")
            log.update(status="new depth exposure")
            return
        if not keep.any():
            log.update(status="empty grid")
            return
        stat = record(g, cut, keep)
        decision = status(start, stat)
        log.update(status=decision)
        if decision == "improves":
            accepted.append((name, cut, stat))

    unique = []
    for i, mask in enumerate(candidates):
        if mask.shape != prior.shape or mask.dtype != bool or (mask & ~g.valid).any():
            raise ValueError("Invalid proposal")
        consider(mask, f"whole-{i}", "whole")
        if events[-1]["status"] != "repeat":
            unique.append((i, mask))
    _, naive, complete = max(accepted, key=lambda t: score(t[2]))
    for i, mask in unique:
        sys = graph(g, union, prior, mask)
        for cost in PRICE:
            cut, data = offer(prior, sys, cost)
            consider(cut, f"local-{i}-{cost:g}", "combination", data)
        del sys
    tag, winner, chosen = max(accepted, key=lambda t: score(t[2]))
    remain = exposure(retained(g, winner), union)
    if (remain & ~carried).any() or (tag != "prior" and status(start, chosen) != "improves"):
        raise ArithmeticError("Candidate failed the revision guard")
    summary = dict(
        baseline=start,
        whole=complete,
        selection=chosen,
        choice=tag,
        original_exposure=int(carried.sum()),
        final_exposure=int(remain.sum()),
        new_pairs=int((remain & ~carried).sum()),
        restored=int((prior & ~winner).sum()),
        newly_omitted=int((~prior & winner).sum()),
        locks=int(locks.sum()),
        offers=events,
    )
    return winner, naive, summary


def execute(
    source, prior, proposals, dest, kernel, workers=2, lock=None, keep_pieces=False, no_joins=False
):
    source, prior, dest = map(Path, (source, prior, dest))
    proposals = list(map(Path, proposals))
    if (
        dest.exists()
        or dest.is_symlink()
        or any(dest.resolve().is_relative_to(f.resolve()) for f in [source, prior, *proposals])
    ):
        raise ValueError("Choose a new destination outside all surfaces")
    begin = time.monotonic()
    g = read(source)
    initial = check_parent(g, read(prior))
    choices = [check_parent(g, read(x)) for x in proposals]
    operator = load_locks(lock, g)
    union, historical, _, before = census(g, kernel, workers)
    if not before["positive"]:
        raise ValueError("No eligible positive-Z input")
    cut, _, report = revise(g, initial, choices, historical, union, operator)
    if keep_pieces or no_joins:
        from piece_guard import protect

        cut, guard = protect(g, initial, cut, historical, union, operator, no_joins)
        report["unguarded"] = {
            key: report[key]
            for key in ("choice", "selection", "final_exposure", "restored", "newly_omitted")
        }
        report["pieces"] = guard
        report["choice"] = "preserved" if guard["accepted"] else "prior"
        for key in ("selection", "final_exposure", "restored", "newly_omitted"):
            report[key] = guard[key]
    target = export(source, dest, g, cut, dict(revision=report))
    delivered = read(target)
    if not np.array_equal(check_parent(g, delivered), cut):
        raise ArithmeticError("Different sites or coordinates after export")
    rest, base, _, after = census(delivered, kernel, workers)
    should = union[exposure(delivered.ok, union)]
    if len(base) or not np.array_equal(should, rest) or not after["positive"]:
        raise ArithmeticError("Delivered contact test failed")
    result = dict(
        before=before, after=after, revision=report, checked=True, seconds=time.monotonic() - begin
    )
    dump(dest / "verification.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Full uncut parent")
    p.add_argument("prior", type=Path, help="Existing mask-only derivative")
    p.add_argument("dest", type=Path)
    p.add_argument("proposals", nargs="+", type=Path, help="Alternative cuts of the same parent")
    p.add_argument("--kernel", type=Path, required=True, help="Executable built with --extended")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lock", type=Path)
    p.add_argument(
        "--keep-pieces", action="store_true", help="Prevent split, vanished or detached pieces"
    )
    p.add_argument(
        "--no-joins",
        action="store_true",
        help="Also prevent joining pieces. Implies --keep-pieces.",
    )
    args = p.parse_args()
    d = execute(**vars(args))
    v = d["revision"]
    print("Selection", v["choice"], "restored", v["restored"], "new omissions", v["newly_omitted"])
    print("Original and final extra pairs", v["original_exposure"], v["final_exposure"])
    if v["final_exposure"]:
        print("Some old depth contacts remain. This result is not clean under the union rule.")
    print("Review", args.dest / "review-cut.tifxyz")


if __name__ == "__main__":
    main()
