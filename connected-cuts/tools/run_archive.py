"""Reproduce the paired pre-flattening comparisons without editing the archive."""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
import json
import time
import numpy as np

from acquire import BENCHMARK
from checked_input import bound_pairs
from component_cut import export
from fast_census import pairs_for
from grid import read, describe
from strip_cost import measure
from strip_solver import plan
from run_cut import check_written, dump

EPS = 1.0e-9


def case(cache, sid, dest, kernel, workers):
    trace = cache / BENCHMARK / "traces" / sid
    source = cache / "bench-inputs" / sid
    g = read(source, trace)
    pairs = bound_pairs(trace, g)
    if kernel is not None:
        measured, meta = pairs_for(g, workers, kernel)
        if not np.array_equal(measured, pairs):
            raise ArithmeticError("Independent input measurement differs")
    masks, log = plan(g, pairs)
    record = dict(
        segment=sid,
        input_area=float(g.area.sum()),
        conflicts=len(pairs),
        planning_seconds=log["elapsed_sec"],
    )
    dest.mkdir(exist_ok=False, parents=True)
    dump(dest / "plans.json", log)
    for which, m in masks.items():
        row = log["candidates"][log["choices"][which]]
        if which == "strip" and np.array_equal(m, masks["area"]):
            record["strip"] = dict(record["area"], copy_of="area")
            continue
        target = export(source, dest / which, g, m, dict(choice=row))
        verification = check_written(g, target, m, pairs, kernel, workers)
        record[which] = dict(choice=row, check=verification)
    # Only now read the published deletion and run comparisons.
    with np.load(trace / "masks.npz", allow_pickle=False) as data:
        original = data["removed"].astype(bool)
        if data["changed"].any():
            raise ValueError("Reference has different coordinates")
    baseline = describe(g, original, pairs)
    info = json.loads((trace / "fields.json").read_bytes())
    external = info["fragmentation"]["core_gate"]
    r = external["min_R_main_core"] if external else 1.0
    if (
        abs(info["retention"]["operational_retained_fraction"] - baseline["retained"]) > EPS
        or abs(r - baseline["min_core"]) > EPS
        or baseline["unresolved_pairs"]
    ):
        raise ArithmeticError("Reference mismatch")
    record["reference"] = dict(choice=baseline)
    for which, m in dict(reference=original, **masks).items():
        score = record[which]
        score["radii"] = {str(n): measure(g, m, n) for n in (0, 1, 2, 3, 4, 6)}
    dump(dest / "metrics.json", record)
    return record


def compact(r):
    a = dict(segment=r["segment"], input_area=r["input_area"], quad_conflicts=r["conflicts"])
    for k in ("reference", "area", "strip"):
        for field in ("retained", "core_pass", "min_core", "core_failed", "removed_vertices"):
            a[k + "_" + field] = r[k]["choice"][field]
        for n, t in r[k]["radii"].items():
            a[f"{k}_trim{n}"] = t["fraction"]
            a[f"{k}_trim{n}_fallback"] = t["fallback"]
    return a


def report(rows):
    print(len(rows), "paired cases. Fractions use squared coordinate units.")
    w = [r["input_area"] for r in rows]
    for k in ("reference", "area", "strip"):
        passing = sum(t[k + "_core_pass"] for t in rows)
        print(k, passing, "passing")
        for field in ["retained", "trim3"]:
            r = np.array([t["reference_" + field] for t in rows])
            x = np.array([t[k + "_" + field] for t in rows])
            print(
                " ",
                field,
                f"{100 * np.average(x, weights=w):.6f}% pooled",
                int((x > r + EPS).sum()),
                "higher",
                int((x < r - EPS).sum()),
                "lower",
                int((abs(x - r) <= EPS).sum()),
                "tied",
            )


def sweep(cache, dest, kernel=None, workers=4, only=None):
    cache = Path(cache)
    dest = Path(dest)
    if dest.exists() or dest.resolve().is_relative_to(cache.resolve()):
        raise ValueError("Use a new destination outside the input cache")
    archive = json.loads((cache / BENCHMARK / "index.json").read_bytes())
    cases = [x["segment"] for x in archive["traces"] if x["scored"]]
    if only:
        if not set(only) <= set(cases):
            raise ValueError("Unknown input ID")
        cases = [s for s in cases if s in only]
    dest.mkdir(parents=True)
    start = time.monotonic()
    skipped = []
    rows = []
    for i, sid in enumerate(cases):
        if not (cache / "bench-inputs" / sid / "meta.json").is_file():
            skipped.append(sid)
            continue
        t = case(cache, sid, dest / sid, kernel, workers)
        rows.append(compact(t))
        print(i + 1, sid, round(time.monotonic() - start, 1), "s", flush=True)
    dump(dest / "missing.json", skipped)
    if not rows:
        raise ValueError("No prepared cases")
    with (dest / "paired.csv").open("x", encoding="utf8", newline="") as f:
        output = csv.DictWriter(f, list(rows[0]))
        output.writeheader()
        output.writerows(rows)
    report(rows)
    print("Missing", len(skipped))
    if kernel is None:
        print("Witness replay only. The optional sweep executable remeasures written geometry.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--kernel", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", action="append", help="One exact segment ID, repeatable")
    sweep(**vars(p.parse_args()))
