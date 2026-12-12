"""Additional endpoint-choice task. Reuse the original predictions and add new distractors."""

from __future__ import annotations

from collections import Counter, defaultdict
import argparse, csv, hashlib, math, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alternatives import NearbyPaths, read_paths
from get_data import SHA256
from ctfiber import dataset
from ctfiber.api import trace
from ctfiber.screen import Evidence, POLICIES, select

SCENARIOS = ("one", "matched", "neither")


def load(directory):
    def key(r):
        return (r["cube"], int(r["span"]), r["tree"])

    groups = defaultdict(dict)
    with (directory / "alternatives.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = key(r)
            if r["method"] in groups[k]:
                raise ValueError("Duplicate original comparison")
            groups[k][r["method"]] = r
    originals = {}
    with (directory / "core.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] == "combined":
                if key(r) in originals:
                    raise ValueError("Duplicate original fit")
                originals[key(r)] = r
    return dict(groups), originals


def earlier(group, length, name, n):
    for method in ("combined", "registration", "model"):
        row = group[method]
        if row["alternative"] != name or int(row["choices"]) != n:
            raise ValueError("Original candidate construction changed")

    def evidence(column):
        r = Evidence(length, float(group["registration"][column]), float(group["model"][column]))
        if not math.isclose(
            r.combined, float(group["combined"][column]), abs_tol=1e-10, rel_tol=1e-10
        ):
            raise ValueError("Inconsistent combined score")
        return r

    return evidence("positive"), evidence("negative")


def second(options):
    if not options:
        return None
    first = options[0]
    for item in options[1:]:
        if item.tree != first.tree and np.linalg.norm(item.end - first.end) >= 5.0:
            return item
    return None


def trials(archive, directory):
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Archive does not match")
    groups, originals = load(directory)
    start = time.perf_counter()
    for cube in dataset.TEST:
        raw = dataset.raw_bytes(archive, cube, "nml")
        paths = NearbyPaths(read_paths(raw, cube))
        image = dataset.load_cube(archive, cube)
        for span in (64, 128):
            tested = extra = 0
            collection, _ = dataset.make_cases(raw, cube, span)
            for case in collection:
                p, q = case.endpoints
                key = (cube, span, case.tree)
                original = originals.pop(key)
                length = float(np.linalg.norm(p - q))
                if abs(length - float(original["chord"])) > 1e-7:
                    raise ValueError("Original chord mismatch")
                opts = paths.find(case.tree, p, q)
                if not opts:
                    continue
                a, b = earlier(groups.pop(key), length, opts[0].tree, len(opts))
                if abs(float(original["score"]) - a.combined) > 1e-7:
                    raise ValueError("Original score mismatch")
                yield cube[:2], span, "one", (a, b)
                tested += 1
                other = second(opts)
                if other is None:
                    continue
                if abs(np.linalg.norm(other.end - p) - length) > 1e-6:
                    raise ValueError("Mismatched additional radius")
                extra += 1
                fit = trace(image, p, other.end, learned=True)
                c = Evidence(length, fit.log_support, fit.learned_score)
                if c.combined is None or not math.isfinite(c.combined):
                    raise ValueError("Missing score on the extra neighbor")
                yield cube[:2], span, "matched", (a, b)
                yield cube[:2], span, "neither", (b, c)
            print(cube, span, tested, extra, round(time.perf_counter() - start, 1), "s", flush=True)
    if groups or originals:
        raise ValueError("Unused local scores")


def summarize(examples):
    out = defaultdict(Counter)
    for source, span, task, pair in examples:
        if source not in ("s1", "s5") or task not in SCENARIOS:
            raise ValueError("Unexpected trial")
        for method in POLICIES:
            i = select(pair, method).index
            if i is None:
                k = "abstain"
            elif task != "neither" and i == 0:
                k = "correct"
            else:
                k = "wrong"
            for label in (source, "pooled"):
                out[label, span, task, method][k] += 1
    for (source, span, task, method), counts in sorted(out.items()):
        n = sum(counts.values())
        yield dict(
            source=source,
            span=span,
            task=task,
            method=method,
            n=n,
            correct=counts["correct"],
            wrong=counts["wrong"],
            abstain=counts["abstain"],
        )


def check(rows):
    by = {}
    cols = ["n", "correct", "wrong", "abstain"]
    for r in rows:
        key = (r["source"], int(r["span"]), r["task"], r["method"])
        if key in by:
            raise ValueError("Repeated screen row")
        n, c, w, x = by[key] = tuple(int(r[k]) for k in cols)
        if n != c + w + x or min(n, c, w, x) < 0 or (r["task"] == "neither" and c):
            raise ValueError("Bad screen counts")
    if len(by) != 54:
        raise ValueError("Expected 54 rows")
    for span, total, expected in ((64, 528, 509), (128, 602, 571)):
        if by["pooled", span, "one", "rank"][:2] != (total, expected):
            raise ValueError("Baseline changed")
        for task in SCENARIOS:
            for method in POLICIES:
                pooled = by["pooled", span, task, method]
                s1, s5 = [by[s, span, task, method] for s in ("s1", "s5")]
                if pooled != tuple(a + b for a, b in zip(s1, s5)):
                    raise ValueError("Scroll totals disagree")
            for s in ("pooled", "s1", "s5"):
                rank, unique, agree = [by[s, span, task, m] for m in POLICIES]
                if not rank[0] == unique[0] == agree[0] or not (0 < rank[0] <= total):
                    raise ValueError("Different populations")
                if not all(agree[k] <= unique[k] <= rank[k] for k in (1, 2)):
                    raise ValueError("Screen must select a subset")
                if by[s, span, "neither", "rank"][0] != by[s, span, "matched", "rank"][0]:
                    raise ValueError("Unmatched null task")
                if task == "matched":
                    for m in POLICIES:
                        if not all(
                            by[s, span, task, m][k] <= by[s, span, "one", m][k] for k in range(4)
                        ):
                            raise ValueError("Matched is a subset of all pairs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Expected a new output path")
    rows = list(summarize(trials(a.archive, a.runs)))
    check(rows)
    with a.output.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["source"] == "pooled":
            print(*r.values())


if __name__ == "__main__":
    main()
