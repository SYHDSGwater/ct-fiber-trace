"""Generate a network-free case explorer with scores, no image data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "study"


def csvrows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def skeletons(home):
    def addr(r):
        return r["cube"], int(r["span"]), r["tree"]

    table = {}
    source = home / "skeleton"
    for r in csvrows(source / "core.csv"):
        index = addr(r)
        item = table.setdefault(index, dict(cube=r["cube"], span=index[1], id=index[2]))
        item[r["method"]] = float(r["error"])
        if r["method"] == "combined":
            item.update(maxerr=float(r["max_error"]), score=float(r["score"]))
    for r in csvrows(source / "review.csv"):
        if r["method"] == "combined":
            table[addr(r)][r["location"]] = float(r["error"])
    for r in csvrows(source / "alternatives.csv"):
        if r["method"] == "combined":
            table[addr(r)].update(
                neg=float(r["negative"]),
                pos=float(r["positive"]),
                alt=r["alternative"],
                sep=float(r["separation"]),
            )
    external = home / "sd2"
    if external.is_dir():
        for p in sorted(external.glob("*.csv")):
            for r in csvrows(p):
                data = table[addr(r)]
                if "sd2" in data:
                    raise ValueError("Duplicate SD2 reference")
                data["sd2"] = float(r["error"])
        if not all("sd2" in r for r in table.values()):
            raise ValueError("Incomplete SD2 reference")
    return list(table.values())


def controls(home):
    data = []
    for r in csvrows(home / "transfer" / "distances.csv"):
        item = dict(
            cube=r["source"],
            span=0,
            id=r["record"],
            distance=float(r["chord_voxels"]),
            score=float(r["combined_score"]),
        )
        for k in ("chord", "registration", "brightness", "plain_ssd", "combined"):
            item[k] = float(r[k])
        data.append(item)
    return data


def make(home):
    rows = skeletons(home) + controls(home)
    data = json.dumps(rows, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    data = data.replace("<", "\\u003c")
    template = Path(__file__).with_name("explorer_template.html").read_text(encoding="utf-8")
    if template.count("/*CASES*/") != 1:
        raise ValueError("Invalid template")
    return template.replace("/*CASES*/", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--study", type=Path, default=HOME)
    args = p.parse_args()
    page = make(args.study)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(page)
