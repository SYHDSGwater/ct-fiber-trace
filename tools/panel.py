"""Build the offline results and review-cost dashboard from aggregate tables."""

from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

HOME = Path(__file__).resolve().parents[1] / "study"

TABLES = {
    "paths": (
        "summary/tracing.csv",
        "cube span method n mean median p90 over4 max_over4 median_ms",
    ),
    "links": (
        "summary/connections.csv",
        "cube span method n wins ties accuracy auc threshold retain distractor_pass",
    ),
    "budget": (
        "review-budget.csv",
        "cube method location policy percent n clicks baseline mean prior_over4 over4 peak_over4 fixed added touched improved worsened",
    ),
    "controls": (
        "transfer/summary.csv",
        "source method subset n mean median worst over4 wins_vs_chord",
    ),
}
STRINGS = {"cube", "method", "location", "policy", "source", "subset"}


def rows(path, fields):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if set(reader.fieldnames or []) & {
            "tree",
            "record",
            "points",
            "start",
            "end",
            "alternative",
        }:
            raise ValueError("Expected only aggregate tables")
        for r in reader:
            out = {}
            for k in fields.split():
                value = r[k]
                if k in STRINGS:
                    out[k] = value
                elif value == "":
                    out[k] = None
                else:
                    n = float(value)
                    if not math.isfinite(n):
                        raise ValueError("Nonfinite dashboard value")
                    out[k] = int(n) if n.is_integer() else round(n, 7)
            yield out


def make(root, summary=None):
    def table(file, fields):
        p = Path(file)
        path = summary / p.name if p.parent.name == "summary" and summary else root / p
        return list(rows(path, fields))

    data = {key: table(f, fields) for key, (f, fields) in TABLES.items()}
    if [len(data[x]) for x in ("links", "budget", "controls")] != [72, 936, 22] or len(
        data["paths"]
    ) not in (72, 84):
        raise ValueError("Incomplete dashboard tables")
    compact = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("panel_template.html").read_text(encoding="utf-8")
    if template.count("/*AGGREGATES*/") != 1:
        raise ValueError("Invalid template")
    return template.replace("/*AGGREGATES*/", compact)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--study", type=Path, default=HOME)
    p.add_argument("--summary", type=Path)
    args = p.parse_args()
    doc = make(args.study, args.summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(doc)
