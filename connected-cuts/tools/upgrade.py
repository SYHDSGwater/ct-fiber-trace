"""One-command revision of an existing mask with no surviving union contacts.

This is deliberately allowed to decline. No surface is written when the
previous result cannot be improved under the requested checks.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import hashlib
import numpy as np

from component_cut import export
from depth_cut import census
from grid import read, retained
from late_cut import check_parent
from merge_graph import graph, offer
from piece_guard import protect, verify
from revise import record, score, status, validate, exposure, PRICE
from run_cut import dump, load_locks
from strip_solver import plan


def strict_starts(g, prior, alternative, left):
    """Two ways of covering old residual pairs using only new omissions."""
    if not len(left):
        yield "clean", prior
        return
    width = g.valid.shape[1]
    at = left + left // (width - 1)
    q = (at[:, :, None] + np.array([0, 1, width, width + 1])).reshape(-1, 8)
    choices = alternative.ravel()[q]
    if not choices.any(1).all():
        raise ValueError("A proposal has unresolved contacts")
    pick = np.arange(len(q))
    default = q[pick, np.argmax(choices, axis=1)]
    z = prior.copy()
    z.flat[default] = True
    yield "first", z
    # Count a witness only once per contact, even on touching corner indices.
    options = [np.unique(v[k]) for v, k in zip(q, choices)]
    count = np.bincount(np.concatenate(options), minlength=prior.size)
    area = g.area * retained(g, prior)
    weight = np.zeros_like(prior, dtype=float)
    for i, j in np.ndindex(2, 2):
        weight[i : i + len(area), j : j + area.shape[1]] += area
    cost = weight.ravel()
    sites = [min(row, key=lambda v: (-count[v], cost[v], int(v))) for row in options]
    better = prior.copy()
    better.flat[sites] = True
    if not np.array_equal(better, z):
        yield "shared", better


def propose(g, prior, alternatives, historical, union, locks):
    start, failed = validate(g, prior, historical, union, locks)
    left = union[failed]
    history = []
    seen = set()

    def digest(mask):
        return hashlib.sha256(np.packbits(mask).tobytes()).digest()

    seen.add(digest(prior))
    winner = None

    def consider(mask, label):
        nonlocal winner
        key = digest(mask)
        if key in seen:
            return
        seen.add(key)
        if (mask & locks).any():
            raise ArithmeticError("Lost a lock")
        ok = retained(g, mask)
        if exposure(ok, union).any():
            raise ArithmeticError("Not a clean offer")
        if not ok.any():
            history.append(dict(name=label, status="empty"))
            return
        current = record(g, mask, ok)
        verdict = status(start, current)
        history.append(dict(name=label, status=verdict))
        if verdict == "improves" and (winner is None or score(current) > score(winner[2])):
            winner = (label, mask, current)

    unique = []
    for name, offered in alternatives.items():
        if (
            offered.dtype != bool
            or offered.shape != prior.shape
            or (offered & ~g.valid).any()
            or (offered & locks).any()
            or exposure(retained(g, offered), union).any()
        ):
            raise ValueError("Expected a valid, fully checked alternative")
        if digest(offered) in seen:
            continue
        consider(offered, "whole-" + name)
        unique.append((name, offered))
    whole = winner
    for name, candidate in unique:
        for variant, first in strict_starts(g, prior, candidate, left):
            if exposure(retained(g, first), union).any():
                raise ArithmeticError("Missed a required corner")
            if np.array_equal(first, candidate):
                continue
            system = graph(g, union, first, candidate)
            for alpha in PRICE:
                m, _ = offer(first, system, alpha)
                consider(m, "local-" + name + "-" + variant + "-" + str(alpha))
            del system
    stats = dict(
        baseline=start, original_pairs=len(left), operators=int(locks.sum()), offers=history
    )

    def entry(value):
        if value is None:
            return dict(accepted=False, choice="decline", unresolved=len(left))
        label, m, data = value
        return dict(
            accepted=True,
            choice=label,
            unresolved=0,
            metrics=data,
            restored=int((prior & ~m).sum()),
            omitted=int((m & ~prior).sum()),
        )

    stats.update(whole=entry(whole), best=entry(winner))
    return (winner[1] if winner else None), (whole[1] if whole else None), stats


def guarded(g, prior, winner, hist, union, locks, separate=False):
    if winner is None:
        return None, dict(accepted=False, status="no winning revision")
    cut, report = protect(g, prior, winner, hist, union, locks, separate)
    if report["accepted"] and report["final_exposure"]:
        report.update(status="would restore old contact", accepted=False)
    return (cut if report["accepted"] else None), report


def execute(source, prior, dest, kernel, workers=2, lock=None, pieces="separate"):
    if (
        dest.exists()
        or dest.is_symlink()
        or any(dest.resolve().is_relative_to(x.resolve()) for x in (source, prior))
    ):
        raise FileExistsError("Provide a new destination outside the inputs")
    if pieces not in ("separate", "linked", "area") or not 1 <= workers <= 16:
        raise ValueError("Bad selection")
    g = read(source)
    first = check_parent(g, read(prior))
    limits = load_locks(lock, g)
    union, hist, _, initial = census(g, kernel, workers)
    if not initial["positive"]:
        raise ValueError("No positive-Z quads")
    validate(g, first, hist, union, limits)
    proposals, _ = plan(g, union, limits)
    choices = {name: proposals[name] for name in ("area", "strip")}
    best, _, analysis = propose(g, first, choices, hist, union, limits)
    if pieces != "area":
        best, check = guarded(g, first, best, hist, union, limits, pieces == "separate")
        analysis["guard"] = check
    output = dict(pieces=pieces, source=initial, analysis=analysis, accepted=best is not None)
    if best is not None:
        path = export(source, dest, g, best, dict(label="strict revision", pieces=pieces))
        written = read(path)
        if not np.array_equal(check_parent(g, written), best) or (best & limits).any():
            raise ArithmeticError("Mask or coordinates changed in transit")
        if pieces != "area" and not verify(retained(g, first), written.ok, pieces == "separate"):
            raise ArithmeticError("Component correspondence failed on disk")
        actual = record(g, best, written.ok)
        if status(analysis["baseline"], actual) != "improves":
            raise ArithmeticError("No verified improvement")
        remain, _, _, final = census(written, kernel, workers)
        if len(remain) or not final["positive"]:
            raise ArithmeticError("Geometry recheck failed")
        output.update(actual=actual, checked=final)
    else:
        dest.mkdir(parents=True)
    dump(dest / "verification.json", output)
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prior", "dest"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--kernel", type=Path, required=True)
    ap.add_argument("--lock", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--pieces",
        choices=("separate", "linked", "area"),
        default="separate",
        help="Separate preserves the component correspondence. Linked allows joins. Area uses the aggregate guards only.",
    )
    args = ap.parse_args()
    d = execute(**vars(args))
    print("Prior numerical pairs", d["analysis"]["original_pairs"])
    if d["accepted"]:
        print("Checked candidate", args.dest / "review-cut.tifxyz")
        for key in ("raw", "strip"):
            print(key, d["analysis"]["baseline"][key], "to", d["actual"][key])
    else:
        print("Declined. No alternative exported. See", args.dest / "verification.json")
