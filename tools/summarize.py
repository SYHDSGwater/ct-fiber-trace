"""Aggregate every case, preserving the cube as the unit for sensitivity checks."""

from __future__ import annotations
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


THRESHOLDS = {"registration": {64: -6.0, 128: -8.0}, "combined": {64: -3.5, 128: -6.0}}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group(rows, *cols):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in cols)].append(r)
    return result


def subsets(rows, *cols):
    for keys, values in sorted(group(rows, *cols).items()):
        label = dict(zip(cols, keys))
        yield dict(**label, cube="pooled"), values
        for (cube,), subset in sorted(group(values, "cube").items()):
            yield dict(**label, cube=cube), subset


def array(rows, key):
    values = np.array([float(r[key]) for r in rows])
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite {key}")
    return values


def identity(row):
    return row["cube"], row["span"], row["tree"]


def unique(rows):
    ids = {identity(r) for r in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate cases in a method")
    return ids


def paired_check(rows):
    seen = None
    for (name,), sub in group(rows, "method").items():
        ids = unique(sub)
        if seen is not None and seen != ids:
            raise ValueError(f"Unmatched cases for {name}")
        seen = ids
    return seen


def basic(rows):
    e = array(rows, "error")
    return dict(
        n=len(e),
        mean=e.mean(),
        median=np.median(e),
        p90=np.percentile(e, 90),
        over4=int((e > 4).sum()),
        rate4=float((e > 4).mean()),
        worst=float(e.max()),
    )


def curves(rows):
    for label, vals in subsets(rows, "span", "method"):
        blocks = group(vals, "cube")
        equal = np.mean([array(r, "error").mean() for r in blocks.values()])
        ms = array(vals, "ms")
        yield dict(
            **label,
            **basic(vals),
            macro=equal,
            symmetric=array(vals, "symmetric").mean(),
            mean_max=array(vals, "max_error").mean(),
            max_over4=int((array(vals, "max_error") > 4).sum()),
            median_ms=np.median(ms),
            p90_ms=np.percentile(ms, 90),
            fallback=sum(r["fallback"] not in ("", "0") for r in vals),
            used_model=sum(int(r.get("used_model", 0)) for r in vals),
        )


def pairwise(rows):
    for (s,), values in group(rows, "span").items():
        by = group(values, "method")
        for method in ("registration", "combined"):
            if (method,) not in by:
                continue
            index = {identity(r): float(r["error"]) for r in by[method,]}
            for (baseline,), base in by.items():
                if baseline == method:
                    continue
                diff_by_cube = defaultdict(list)
                for r in base:
                    diff_by_cube[r["cube"]].append(float(r["error"]) - index[identity(r)])
                diff = np.array([x for vals in diff_by_cube.values() for x in vals])
                delta = np.array([np.mean(vals) for vals in diff_by_cube.values()])
                k = len(delta)
                if k <= 6:
                    boot = np.array(list(product(delta, repeat=k))).mean(axis=1)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                else:
                    lo = hi = None
                leaveout = (
                    [np.delete(delta, i).mean() for i in range(k)] if k > 1 else [delta.mean()]
                )
                yield dict(
                    span=s,
                    method=method,
                    compared_to=baseline,
                    n=len(diff),
                    wins=int((diff > 1e-8).sum()),
                    ties=int((np.abs(diff) <= 1e-8).sum()),
                    losses=int((diff < -1e-8).sum()),
                    mean_gain=diff.mean(),
                    relative_gain=diff.mean() / max(1e-12, array(base, "error").mean()),
                    median_gain=np.median(diff),
                    macro_gain=delta.mean(),
                    cubes_better=int((delta > 0).sum()),
                    cubes=k,
                    resample_p025=lo,
                    resample_p975=hi,
                    leave_one_out_min=min(leaveout),
                    leave_one_out_max=max(leaveout),
                )


def matches(rows):
    for label, sub in subsets(rows, "span", "method"):
        vals = [r for r in sub if r["win"] != ""]
        limit = THRESHOLDS.get(label["method"], {}).get(int(label["span"]))
        row = dict(
            **label,
            n=len(vals),
            missing=len(sub) - len(vals),
            wins=None,
            ties=None,
            accuracy=None,
            auc=None,
            median_separation=None,
            threshold=limit,
            retain=None,
            distractor_pass=None,
        )
        if vals:
            p, q = array(vals, "positive"), array(vals, "negative")
            count = len(p)
            ranks = rankdata(np.r_[p, q])[:count]
            auc = (ranks.sum() - count * (count + 1) * 0.5) / count**2
            row.update(
                wins=int((p > q).sum()),
                ties=int((p == q).sum()),
                accuracy=array(vals, "win").mean(),
                auc=auc,
                median_separation=np.median(array(vals, "separation")),
            )
            if limit is not None:
                row.update(retain=np.mean(p >= limit), distractor_pass=np.mean(q >= limit))
        yield row


def coverage(rows):
    for label, sub in subsets(rows, "span", "method"):
        if label["method"] not in THRESHOLDS:
            continue
        ordered = sorted(
            sub,
            key=lambda r: (
                float("inf") if r["fallback"] else float(r["uncertainty"]),
                r["cube"],
                r["tree"],
            ),
        )
        for target in (0.50, 0.75, 0.90, 1.0):
            take = ordered[: int(np.ceil(target * len(ordered)))]
            yield dict(**label, coverage=target, eligible=len(ordered), **basic(take))


def review(rows):
    for label, vals in subsets(rows, "method", "location"):
        before = array(vals, "prior_error")
        after = array(vals, "error")
        yield dict(
            **label,
            **basic(vals),
            before=before.mean(),
            polyline=array(vals, "polyline").mean(),
            improved=int((after < before).sum()),
            worse=int((after > before).sum()),
            fallback=sum(bool(r["fallback"]) for r in vals),
            used_neural_spans=int(array(vals, "used_model").sum()),
        )


def summarize(folder, out, sd2=None):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    counts = read(folder / "counts.csv")
    rows = read(folder / "core.csv")
    ids = paired_check(rows)
    expected = sum(min(int(r["included"]), cfg["limit"] or int(r["included"])) for r in counts)
    if not ids or len(ids) != expected:
        raise ValueError(f"Incomplete main evaluation, expected {expected} cases")
    if sd2:
        ref = [r for cube in cfg["cubes"] for r in read(sd2 / (cube + ".csv"))]
        if unique(ref) != ids or len(group(ref, "method")) != 1:
            raise ValueError("SD2 coverage does not match main data")
        rows += ref
    out.mkdir(parents=True)
    write(out / "tracing.csv", curves(rows))
    write(out / "paired.csv", pairwise(rows))
    write(out / "coverage.csv", coverage(rows))
    if (folder / "alternatives.csv").exists():
        pairs = read(folder / "alternatives.csv")
        if pairs and not paired_check(pairs).issubset(ids):
            raise ValueError("Mismatched distractors")
        write(out / "connections.csv", matches(pairs))
    if (folder / "jitter.csv").exists():
        displaced = read(folder / "jitter.csv")
        if paired_check(displaced) != ids:
            raise ValueError("Mismatched jitter cases")
        write(out / "jitter.csv", curves(displaced))
    if (folder / "review.csv").exists():
        edited = read(folder / "review.csv")
        for sub in group(edited, "method", "location").values():
            if unique(sub) != {v for v in ids if v[1] == "128"}:
                raise ValueError("Mismatched correction cases")
        write(out / "review.csv", review(edited))
    print("Verified", len(ids), "tracing cases and", len(group(rows, "method")), "methods")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sd2", type=Path)
    args = parser.parse_args()
    summarize(args.scores, args.output, args.sd2)
