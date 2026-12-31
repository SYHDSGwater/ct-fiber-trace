"""Rebuild additional-export comparisons on matched, unmodified input coordinates."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import csv
import numpy as np

from acquire import ROOT, fetch_to
from grid import read, from_arrays
from cover import priced, build
from component_cut import export
from fast_census import pairs_for
from run_cut import dump, check_written
from strip_solver import plan, get_record
from run_archive import compact, report
from strip_cost import measure

CHECKSUM = "14bcd6831338dff8adafdc53d409812a6677b664a732760a0490f4ece1dafff0"


def index():
    body = Path(__file__).with_name("additional.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(body).hexdigest() != CHECKSUM:
        raise ValueError("Additional-export registry changed")
    return json.loads(body)


def source(root, entry, sid, fetch):
    prefix = entry["source"]
    if not re.fullmatch(
        r"PHerc[A-Za-z0-9]+/segments/[-_a-zA-Z0-9]+/mesh/[-_.a-zA-Z0-9]+um\.tifxyz/", prefix
    ):
        raise ValueError("Unexpected mesh path")
    if prefix.split("/")[2] != sid:
        raise ValueError("Wrong segment identifier")
    folder = root / sid
    for name in ("x.tif", "y.tif", "z.tif", "meta.json"):
        fetch_to(folder / name, ROOT + prefix + name, entry["digests"][name], 100000000, fetch)
    if any((folder / k).exists() for k in ("mask.tif", "mask.png")):
        raise ValueError("The registry does not include a sidecar mask")
    return folder


def run_one(folder, dest, kernel, threads=2, positive=False):
    g = read(folder)
    if positive:
        g = from_arrays(g.xyz, g.valid & (g.xyz[:, :, 2] > 0.0))
    pairs, pre = pairs_for(g, threads, kernel)
    choices, log = plan(g, pairs)
    baseline = priced(g, build(g, pairs), g.area) if len(pairs) else np.zeros_like(g.valid)
    dest.mkdir(parents=True)
    score = dict(
        segment=folder.name,
        conflicts=len(pairs),
        input_area=float(g.area.sum()),
        positive_only=positive,
        pre=pre,
        comparator="simple area price, no routes",
        planning_seconds=log["elapsed_sec"],
    )
    dump(dest / "plans.json", log)
    for name, cut in dict(reference=baseline, **choices).items():
        if name == "strip" and np.array_equal(cut, choices["area"]):
            score["strip"] = dict(score["area"], copy_of="area")
            continue
        record = (
            get_record(g, pairs, cut, "simple", "baseline")
            if name == "reference"
            else log["candidates"][log["choices"][name]]
        )
        saved = export(folder, dest / name, g, cut, dict(choice=record))
        checked = check_written(g, saved, cut, pairs, kernel, threads)
        score[name] = dict(
            choice=record,
            check=checked,
            radii={str(n): measure(g, cut, n) for n in (0, 1, 2, 3, 4, 6)},
        )
    dump(dest / "metrics.json", score)
    return score


def run(cache, dest, kernel, fetch=False, only=None, workers=2, positive=False):
    book = index()
    if dest.exists() or dest.resolve().is_relative_to(cache.resolve()):
        raise ValueError("Use a new output folder outside the input cache")
    if only and set(only) - set(book):
        raise ValueError("Unknown segment ID")
    rows = []
    dest.mkdir(parents=True)
    if fetch:
        print("Keep downloaded and computed material inside your permitted environment.")
    for sid, entry in book.items():
        if only and sid not in only:
            continue
        folder = source(cache, entry, sid, fetch)
        measured = run_one(folder, dest / sid, kernel, workers, positive)
        rows.append(compact(measured))
        print(len(rows), sid, flush=True)
    with (dest / "paired.csv").open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Here 'reference' is the internal greedy baseline.")
    report(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--kernel", type=Path, required=True)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Allow authorized downloads, about 703 MB for all 42 inputs",
    )
    p.add_argument("--only", action="append", help="Exact segment ID, option repeatable")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--positive", action="store_true", help="Solve on positive-Z input support only")
    run(**vars(p.parse_args()))
