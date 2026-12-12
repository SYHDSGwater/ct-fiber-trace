"""Offline cross-check of the published experiment. No downloads or writes."""

from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import summarize as stats
from audit_tables import audit
from screen_study import check as check_screen
from ctfiber import dataset
from transfer import summaries as transfer_summary

MAIN = {"chord", "brightness", "plain_ssd", "extra_tangents", "registration", "combined"}
RANK = {"length", "chord_brightness", "local_direction", "registration", "model", "combined"}
SPANS = {"64": 1083, "128": 1002}
TOTALS = dict(zip(dataset.TEST, (136, 89, 68, 515, 455)))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def check_lock(path, root):
    doc = load(path)
    check(bool(doc["sha256"]), "Empty protocol lock")
    for name, expected in doc["sha256"].items():
        data = (root / name).read_bytes()
        if not name.endswith(".npz"):
            data = data.replace(b"\r\n", b"\n")
        check(hashlib.sha256(data).hexdigest() == expected, f"Edited protocol input {name}")
    return doc


def close(a, b):
    return math.isfinite(float(a)) and math.isclose(
        float(a), float(b), rel_tol=1e-10, abs_tol=1e-10
    )


def compare(path, expected, keys):
    """All rows and columns must match, allowing roundoff but no NaNs."""
    rows = stats.read(path)

    def key(r):
        return tuple(str(r[k]) for k in keys)

    values = {key(r): r for r in rows}
    check(len(values) == len(rows), f"Duplicate in {path.name}")
    for r in expected:
        other = values.pop(key(r), None)
        check(
            other is not None and set(other) == set(r), f"Missing fields in {path.name} at {key(r)}"
        )
        for k, value in r.items():
            actual = other[k]
            same = actual == ("" if value is None else str(value))
            if not same and isinstance(value, (float, int)) and actual:
                same = close(value, actual)
            check(same, f"{path.name} {key(r)} {k}: expected {value}, found {actual}")
    check(not values, f"Extra rows in {path.name}")


def tracing(rows, methods):
    check({r["method"] for r in rows} == methods, "Unexpected tracer list")
    ids = stats.paired_check(rows)
    for r in rows:
        e = float(r["error"])
        check(
            0 <= e <= float(r["max_error"]) < math.inf and int(r["over4"]) == int(e > 4),
            "Invalid trace error",
        )
        check(
            0 <= float(r["symmetric"]) < math.inf
            and 0 <= float(r["ms"]) < math.inf
            and 0 < float(r["length"]) < math.inf,
            "Invalid distance or timing",
        )
        if "chord" in r:
            check(1 <= float(r["chord"]) <= int(r["span"]) + 1e-6, "Impossible chord")
        if "location" in r or "chord" not in r:
            continue
        check(
            not r["fallback"] and int(r["used_model"]) == int(r["method"] == "combined"),
            "Unexpected fallback or model use",
        )
        if r["method"] == "combined":
            check(
                close(r["score"], float(r["log_support"]) + 1.5 * float(r["learned_score"])),
                "Combined score mismatch",
            )
    return ids


def check_matches(rows, index):
    check({r["method"] for r in rows} == RANK, "Unexpected ranking method")
    ids = stats.paired_check(rows)
    check(Counter(t[1] for t in ids) == {"64": 528, "128": 602}, "Wrong alternative count")
    geometry = {}
    for r in rows:
        k = stats.identity(r)
        check(k in index, "Unmatched alternative")
        original = index[k]
        geom = r["alternative"], r["separation"], int(r["choices"])
        check(
            geometry.setdefault(k, geom) == geom and geom[0] != r["tree"] and geom[2] > 0,
            "Inconsistent alternative",
        )
        chord = float(original["chord"])
        check(
            chord >= 32 and 5 <= float(geom[1]) <= min(24, 0.35 * chord) + 1e-8,
            "Out-of-range alternative",
        )
        pos, neg = float(r["positive"]), float(r["negative"])
        check(
            math.isfinite(pos)
            and math.isfinite(neg)
            and float(r["win"]) == float(pos > neg) + 0.5 * float(pos == neg),
            "Wrong paired win",
        )
        if r["method"] == "length":
            check(pos == neg == 0, "Length should tie by construction")
        for name, column in [
            ("combined", "score"),
            ("registration", "log_support"),
            ("model", "learned_score"),
        ]:
            if r["method"] == name:
                check(close(original[column], pos), "First score must match original trace")


def external(home, lock):
    folder = home / "sd2"
    extra = []
    for cube in dataset.TEST:
        meta = load(folder / (cube + ".json"))
        check(
            meta["cube"] == cube
            and meta["shape"] == [int(cube.split("_")[-1])] * 3
            and meta["checkpoint_sha256"] == lock["sd2_sha256"],
            "Unexpected external volume or checkpoint",
        )
        check(
            (
                meta["inference_threads"],
                meta["tracing_threads"],
                meta["core"],
                meta["margin"],
                meta["beam"],
            )
            == (4, 1, 64, 32, 8)
            and 0 < meta["inference_seconds"] < math.inf,
            "External configuration changed",
        )
        rows = stats.read(folder / (cube + ".csv"))
        check(
            all(r["cube"] == cube and r["fallback"] in ("0", "1") for r in rows),
            "Unexpected external record",
        )
        extra.extend(rows)
    return extra


def verify(home, summary, with_external=True, aggregate_only=False):
    released = ROOT / "study"
    lock = check_lock(released / "lock.json", ROOT)
    check_lock(released / "transfer-lock.json", ROOT)
    check_screen(stats.read(released / "screen.csv"))
    print("Checked 54 aggregate rows for the additional endpoint screen.")
    src = home / "skeleton"
    cfg = load(src / "config.json")
    trained = load(released / "training" / "run.json")
    check(
        tuple(trained["blocks"]) == dataset.DEV and not set(dataset.DEV) & set(dataset.TEST),
        "Wrong training split",
    )
    check(
        cfg["weights"] == lock["sha256"]["ctfiber/bridge.npz"]
        and cfg["data"] == lock["data_sha256"],
        "Unexpected data or weights",
    )
    check(
        tuple(cfg["cubes"]) == dataset.TEST and cfg["split"] == "test" and cfg["limit"] is None,
        "Unexpected test split",
    )
    audit(home, summary, SPANS, TOTALS, MAIN, RANK, with_external)
    if aggregate_only:
        print("The protocol locks match. Use --runs for a local audit of the individual rows.")
        return
    main = stats.read(src / "core.csv")
    ids = tracing(main, MAIN)
    check(Counter(t[1] for t in ids) == SPANS, "Unexpected total by span")
    check(
        all((cube, "64", tree) in ids for cube, span, tree in ids if span == "128"),
        "Non-nested cases",
    )
    counts = stats.read(src / "counts.csv")
    observed = Counter(t[:2] for t in ids)
    check(len(counts) == len(observed) == 10, "Incomplete counts")
    for row in counts:
        key = (row["cube"], row["span"])
        check(observed.pop(key, None) == int(row["included"]), "Wrong inclusion count")
        check(
            sum(int(row[k]) for k in ("nonsimple", "outside", "short", "coincident", "included"))
            == TOTALS[key[0]],
            "Wrong exclusion count",
        )
    core = {(r["method"], stats.identity(r)): r for r in main}
    index = {k: core["combined", k] for k in ids}
    pairs = stats.read(src / "alternatives.csv")
    check_matches(pairs, index)
    noisy = stats.read(src / "jitter.csv")
    check(tracing(noisy, {"chord", "registration", "combined"}) == ids, "Jitter coverage")
    edits = stats.read(src / "review.csv")
    by = stats.group(edits, "location")
    check(set(by) == {("center",), ("review",)}, "Missing review condition")
    for vals in by.values():
        check(
            tracing(vals, {"registration", "combined"}) == {k for k in ids if k[1] == "128"},
            "Correction coverage",
        )
    for r in edits:
        check(
            close(r["prior_error"], core[r["method"], stats.identity(r)]["error"])
            and 0 < float(r["fraction"]) < 1,
            "Correction does not match prior fit",
        )
    if with_external:
        extra = external(home, lock)
        check(tracing(extra, {"sd2_beam8"}) == ids, "SD2 coverage")
        main += extra
    standard = ["span", "method", "cube"]
    for name, expected, keys in [
        ("tracing", stats.curves(main), standard),
        ("paired", stats.pairwise(main), ["span", "method", "compared_to"]),
        ("connections", stats.matches(pairs), standard),
        ("coverage", stats.coverage(main), standard + ["coverage"]),
        ("jitter", stats.curves(noisy), standard),
        ("review", stats.review(edits), ["method", "location", "cube"]),
    ]:
        compare(summary / (name + ".csv"), expected, keys)
    transfer = stats.read(home / "transfer" / "distances.csv")
    inventory = load(released / "transfer-index.json")
    planned = {
        (src, k)
        for src, doc in inventory.items()
        for k, f in doc["files"].items()
        if f.get("tiles")
    }
    check(
        len(planned) == len(transfer) and {(r["source"], r["record"]) for r in transfer} == planned,
        "Missing transfer records",
    )
    check(
        Counter(r["source"] for r in transfer) == {"0332": 43, "paris": 47}, "Wrong transfer sample"
    )
    for r in transfer:
        check(
            32 <= float(r["chord_voxels"]) <= 154 and not r["fallback"] and r["used_model"] == "1",
            "Unexpected transfer input or fallback",
        )
    compare(
        home / "transfer" / "summary.csv",
        transfer_summary(transfer),
        ["source", "subset", "method"],
    )
    print(
        f"Verified locks, {len(ids)} arcs, {len(main)//len(ids)} methods, {len(pairs)//len(RANK)} matched alternatives, {len(noisy)} jitter rows, {len(edits)} edits and {len(transfer)} omitted controls."
    )
    print(
        "All summary tables reproduced. No image data loaded. This checks consistency, not independent provenance."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Alternative summary directory")
    parser.add_argument(
        "--runs",
        type=Path,
        help="Check local individual results under skeleton, transfer and optionally sd2",
    )
    parser.add_argument(
        "--without-sd2",
        action="store_true",
        help="Use with a summary recomputed without the optional reference.",
    )
    args = parser.parse_args()
    root = args.runs or ROOT / "study"
    verify(root, args.summary or root / "summary", not args.without_sd2, args.runs is None)
