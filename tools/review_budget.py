"""Exploratory, post-protocol cost curves from previously scored 128-voxel arcs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import math


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def combine(original, corrections):
    def key(r):
        return r["cube"], r["tree"], r["method"]

    def valid(r):
        return r["span"] == "128" and r["method"] in ("registration", "combined")

    base = {}
    for r in original:
        if not valid(r):
            continue
        k = key(r)
        if k in base or r["fallback"]:
            raise ValueError("Non-unique input or unscored span")
        base[k] = r
    seen = set()
    groups = defaultdict(list)
    for e in corrections:
        if not valid(e) or e["fallback"]:
            raise ValueError("Review condition differs from the full published runs")
        k = key(e)
        pair = k, e["location"]
        if k not in base or pair in seen or e["location"] not in {"center", "review"}:
            raise ValueError("Unmatched, unknown or duplicate correction")
        seen.add(pair)
        r = base[k]
        x, y = float(r["error"]), float(e["error"])
        if not math.isclose(x, float(e["prior_error"]), abs_tol=1e-10):
            raise ValueError("Prior score mismatch")
        scores = (float(r["score"]), -float(r["uncertainty"]))
        a, b = float(r["max_error"]), float(e["max_error"])
        if not all(math.isfinite(v) for v in (*scores, x, y, a, b)) or not (
            0 <= x <= a and 0 <= y <= b
        ):
            raise ValueError("Invalid score")
        record = dict(
            key=k, weakest=scores[0], priority=scores[1], before=x, after=y, peak=a, edited=b
        )
        for group in ("pooled", e["cube"]):
            groups[e["method"], e["location"], group].append(record)
    if not base or len(seen) != len(base) * 2:
        raise ValueError("Require both kinds of correction per original arc")
    return groups


def compute(rows, policy, percent):
    """Uniform is an expectation over fixed-size subsets. Others use actual order."""
    if not 0 <= percent <= 100:
        raise ValueError("Choose a percentage from 0 to 100")
    n = len(rows)
    k = round(n * percent / 100)
    ordered = rows if policy == "uniform" else sorted(rows, key=lambda r: (r[policy], r["key"]))

    def amount(f):
        if policy == "uniform":
            return math.fsum(f(r) for r in rows) * (k / n)
        return sum(f(r) for r in ordered[:k])

    start = math.fsum(r["before"] for r in rows)
    previous = sum(r["before"] > 4 for r in rows)
    high = sum(r["peak"] > 4 for r in rows)
    gain = amount(lambda r: r["before"] - r["after"])
    resolved = amount(lambda r: r["before"] > 4 and r["after"] <= 4)
    introduced = amount(lambda r: r["before"] <= 4 and r["after"] > 4)
    reduced = amount(lambda r: int(r["peak"] > 4) - int(r["edited"] > 4))
    return dict(
        percent=percent,
        n=n,
        clicks=k,
        baseline=start / n,
        mean=(start - gain) / n,
        per_click=gain / k if k else None,
        prior_over4=previous,
        fixed=resolved,
        added=introduced,
        over4=previous - resolved + introduced,
        touched=amount(lambda r: r["before"] > 4),
        peak_over4=high - reduced,
        improved=amount(lambda r: r["after"] < r["before"]),
        worsened=amount(lambda r: r["after"] > r["before"]),
    )


def budget(core, review):
    groups = combine(core, review)
    for (method, location, cube), rows in sorted(groups.items()):
        for policy in ("weakest", "priority", "uniform"):
            for percent in (0, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100):
                yield dict(
                    method=method,
                    location=location,
                    cube=cube,
                    policy=policy,
                    **compute(rows, policy, percent),
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Full local four-part evaluation folder")
    p.add_argument("output", type=Path, help="New aggregate CSV")
    args = p.parse_args()
    rows = list(budget(read(args.source / "core.csv"), read(args.source / "review.csv")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(len(rows), "budget conditions")


if __name__ == "__main__":
    main()
