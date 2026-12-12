"""Hide one existing control per file. See TRANSFER.md for the selection rule."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctfiber.geometry import hermite
from ctfiber.api import trace
from ctfiber import learned
from evaluate import BRIGHT, SSD
from transfer_data import cases, SOURCES


def distance(point, path):
    """Exact point-to-polyline distance, including zero-length segments."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Expected a finite polyline")
    x = point - path[:-1]
    edge = path[1:] - path[:-1]
    denom = np.sum(edge * edge, axis=1)
    t = np.divide(np.sum(x * edge, axis=1), denom, out=np.zeros_like(denom), where=denom > 0)
    diff = x - edge * np.clip(t, 0, 1)[:, None]
    return float(np.min(np.linalg.norm(diff, axis=1)))


def predict(volume, ends, extra):
    """No omitted coordinate is passed into any solver."""
    p, q = ends
    paths = {"chord": ends}
    for name, settings in (("brightness", BRIGHT), ("plain_ssd", SSD)):
        paths[name] = trace(volume, p, q, settings=settings).points
    reg = trace(volume, p, q)
    combo = learned.combine(volume, p, q, reg, learned.bundled())
    paths.update(registration=reg.points, combined=combo.points)
    if extra is not None:
        paths["extra_tangents"] = hermite(p, q, *extra)
    return paths, reg, combo


def evaluate(source, volume, case):
    paths, reg, combo = predict(volume, case.endpoints, case.extra)
    p, q = case.endpoints
    row = dict(
        source=source,
        record=case.tree,
        chord_voxels=float(np.linalg.norm(q - p)),
        fallback=reg.fallback,
        used_model=int(combo.learned_score is not None),
        registration_score=reg.log_support,
        combined_score=combo.score,
    )
    for key, curve in paths.items():
        if not np.allclose(curve[[0, -1]], case.endpoints, rtol=0, atol=1e-5):
            raise ValueError("A curve missed its clicks")
        row[key] = distance(case.omitted, curve)
    if "extra_tangents" not in row:
        row["extra_tangents"] = None
    return row


def summaries(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
    for source, group in groups.items():
        for label, sub in (
            ("all", group),
            (
                "with_outer_controls",
                [r for r in group if r.get("extra_tangents") not in (None, "")],
            ),
        ):
            if not sub:
                continue
            baseline = np.array([float(r["chord"]) for r in sub])
            combined = np.array([float(r["combined"]) for r in sub])
            methods = ["chord", "brightness", "plain_ssd", "registration", "combined"]
            if label != "all":
                methods.append("extra_tangents")
            for name in methods:
                e = np.array([float(row[name]) for row in sub])
                if not np.isfinite(e).all():
                    raise ValueError("Missing point distance")
                yield dict(
                    source=source,
                    subset=label,
                    method=name,
                    n=len(e),
                    mean=e.mean(),
                    median=np.median(e),
                    p90=np.percentile(e, 90),
                    worst=e.max(),
                    over4=int(np.sum(e > 4)),
                    wins_vs_chord=int(np.sum(e < baseline)),
                    ties_vs_chord=int(np.sum(e == baseline)),
                    wins_by_combined=int(np.sum(e > combined)),
                    ties_with_combined=int(np.sum(e == combined)),
                )


def save(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(folder, output):
    if output.exists():
        raise FileExistsError("Choose a new transfer output folder")
    rows = []
    started = time.perf_counter()
    for source in SOURCES:
        volume, sample = cases(folder, source)
        for i, case in enumerate(sample, 1):
            rows.append(evaluate(source, volume, case))
            if i % 10 == 0 or i == len(sample):
                print(
                    source, i, "/", len(sample), f"{time.perf_counter()-started:.2f} s", flush=True
                )
    summary = list(summaries(rows))
    output.mkdir(parents=True)
    save(output / "distances.csv", rows)
    save(output / "summary.csv", summary)
    for row in summary:
        if row["subset"] == "all":
            print(
                row["source"],
                row["method"],
                f'{row["mean"]:.3f}',
                row["over4"],
                "/",
                row["n"],
                "over four",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.folder, args.output)
