"""Run the regional evaluation from PROTOCOL.md and STRESS_TESTS.md."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctfiber import dataset, learned
from ctfiber.api import trace, trace_chain
from ctfiber.geometry import hermite, review_section, unit
from ctfiber.metrics import errors
from ctfiber.registration import Settings
from alternatives import NearbyPaths, read_paths
from get_data import SHA256

CONFIG = Settings()
BRIGHT = replace(CONFIG, flow=0.0, compensation=0.0)
SSD = replace(CONFIG, compensation=0.0)
SUITES = ("core", "alternatives", "jitter", "review")


def timed(func, *args, **kwargs):
    start = time.perf_counter()
    obj = func(*args, **kwargs)
    return obj, 1000 * (time.perf_counter() - start)


def assess(case, method, curve, ms, pred=None):
    row = dict(
        cube=case.cube,
        span=case.span,
        tree=case.tree,
        method=method,
        ms=ms,
        chord=float(np.linalg.norm(case.endpoints[1] - case.endpoints[0])),
        fallback="",
        log_support=None,
        learned_score=None,
        score=None,
        uncertainty=None,
        peak=None,
        boundary=None,
        used_model=0,
    )
    if pred is not None:
        row.update(
            fallback=pred.fallback,
            log_support=pred.log_support,
            learned_score=pred.learned_score,
            score=pred.score,
            uncertainty=float(pred.review.mean()),
            peak=float(pred.review.max()),
            boundary=float(pred.edge_mass.max()),
            used_model=int(pred.learned_score is not None),
        )
    return {**row, **errors(curve, case.reference)}


def basic(image, p, q):
    """Reuse the same classical fit for both variants. Report cumulative compute."""
    reg, ms = timed(trace, image, p, q)
    combo, extra = timed(learned.combine, image, p, q, reg, learned.bundled())
    return {"registration": (reg, ms), "combined": (combo, ms + extra)}


def core(image, case, fits):
    p, q = case.endpoints
    line, dt = timed(np.stack, [p, q])
    yield assess(case, "chord", line, dt)
    cubic, dt = timed(hermite, p, q, case.left, case.right)
    yield assess(case, "extra_tangents", cubic, dt)
    for name, cfg in [("brightness", BRIGHT), ("plain_ssd", SSD)]:
        pred, dt = timed(trace, image, p, q, settings=cfg)
        yield assess(case, name, pred.points, dt, pred)
    for name, (pred, dt) in fits.items():
        yield assess(case, name, pred.points, dt, pred)


def direction(image, x):
    """Smallest-eigenvalue direction of a local CT structure tensor."""
    p = np.round(x).astype(int)
    lo, hi = np.maximum(0, p - 12), np.minimum(image.shape, p + 13)
    roi = np.asarray(image[tuple(slice(a, b) for a, b in zip(lo, hi))], dtype=np.float32)
    g = np.stack(np.gradient(gaussian_filter(roi, 1.1)), axis=-1).reshape(-1, 3)
    r2 = np.sum((np.indices(roi.shape).reshape(3, -1) + (lo - x)[:, None]) ** 2, axis=0)
    w = np.exp(-r2[:, None] / (2 * 4.0**2))
    mat = g.T @ (w * g)
    return np.linalg.eigh(mat)[1][:, 0]


def scores(image, p, q, pred):
    d = unit(q - p)
    brightness = map_coordinates(
        image, np.linspace(p, q, 129).T, order=1, mode="nearest", output=np.float32
    )
    reg = pred["registration"][0]
    model = pred["combined"][0]
    return dict(
        length=0.0,
        chord_brightness=float(brightness.mean()),
        local_direction=0.5 * (abs(d @ direction(image, p)) + abs(d @ direction(image, q))),
        registration=reg.log_support,
        model=model.learned_score,
        combined=model.score,
    )


def alternatives(image, case, fits, paths):
    p, q = case.endpoints
    options = paths.find(case.tree, p, q)
    if not options:
        return
    chosen = options[0]
    if abs(np.linalg.norm(chosen.end - p) - np.linalg.norm(q - p)) > 1e-6:
        raise AssertionError("Matched chords differ in length")
    positive = scores(image, p, q, fits)
    negative = scores(image, p, chosen.end, basic(image, p, chosen.end))
    for key, a in positive.items():
        b = negative[key]
        win = None if a is None or b is None else float(a > b) + 0.5 * float(a == b)
        yield dict(
            cube=case.cube,
            span=case.span,
            tree=case.tree,
            alternative=chosen.tree,
            separation=chosen.separation,
            choices=len(options),
            method=key,
            positive=a,
            negative=b,
            win=win,
        )


def jitter(image, case):
    # Independent endpoint displacements of exactly 1.5 voxels, seeded per case.
    key = f"{case.cube}/{case.tree}/{case.span}"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    p, q = case.endpoints + 1.5 * unit(rng.normal(size=(2, 3)))
    line = np.stack([p, q])
    yield assess(case, "chord", line, 0.0)
    if np.linalg.norm(q - p) < 1.0:
        for name in ("registration", "combined"):
            row = assess(case, name, line, 0.0)
            row["fallback"] = "jittered clicks too close"
            yield row
    else:
        for name, (pred, ms) in basic(image, p, q).items():
            yield assess(case, name, pred.points, ms, pred)


def plane_point(case, fraction):
    """First forward crossing of the requested plane along the annotated path."""
    p, q = case.endpoints
    poly = case.reference
    projection = ((poly - p) @ (q - p)) / (np.sum((q - p) ** 2))
    j = np.flatnonzero((projection[:-1] < fraction) & (projection[1:] >= fraction))[0]
    t = (fraction - projection[j]) / (projection[j + 1] - projection[j])
    return poly[j] + t * (poly[j + 1] - poly[j])


def corrections(image, case, fits):
    if case.span != 128:
        return
    p, q = case.endpoints
    for method, (pred, _) in fits.items():
        i, n = review_section(pred.points, [pred])
        for label, ix in [("center", n // 2), ("review", i)]:
            t = ix / (n - 1)
            ctrl = plane_point(case, t)
            if min(np.linalg.norm(ctrl - p), np.linalg.norm(ctrl - q)) < 1.0:
                # Preserve the original fit when this control is too close to use.
                row = assess(case, method, pred.points, 0.0)
                row["fallback"] = "correction too close"
            else:
                (curve, segments), ms = timed(
                    trace_chain, image, [p, ctrl, q], learned=(method == "combined")
                )
                row = assess(case, method, curve, ms)
                row["used_model"] = sum(s.learned_score is not None for s in segments)
                row["fallback"] = " ".join(s.fallback for s in segments if s.fallback)
            poly = errors(np.stack([p, ctrl, q]), case.reference)
            yield dict(
                **row,
                location=label,
                fraction=t,
                polyline=poly["error"],
                prior_error=errors(pred.points, case.reference)["error"],
            )


def run(archive, folder, cubes, split, suites, limit):
    if not set(cubes).issubset(dataset.DEV if split == "dev" else dataset.TEST):
        raise ValueError("Unknown cube or wrong split")
    if folder.exists():
        raise FileExistsError("Choose a fresh output folder")
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Wrong data digest")
    learned.bundled()
    folder.mkdir(parents=True)
    info = dict(
        split=split,
        cubes=cubes,
        suites=suites,
        limit=limit,
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        data=SHA256,
        weights=learned.DIGEST,
        settings=asdict(CONFIG),
        thread_env={
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
    )
    (folder / "config.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    counts = []
    begin = time.perf_counter()
    from contextlib import ExitStack

    with ExitStack() as stack:
        out = {
            name: stack.enter_context(
                (folder / (name + ".csv")).open("x", newline="", encoding="utf-8")
            )
            for name in suites
        }
        writers = {}

        def save(name, rows):
            for row in rows:
                if name not in writers:
                    writers[name] = csv.DictWriter(out[name], fieldnames=list(row))
                    writers[name].writeheader()
                writers[name].writerow(row)

        for cube in cubes:
            im = dataset.load_cube(archive, cube)
            raw = dataset.raw_bytes(archive, cube, "nml")
            paths = NearbyPaths(read_paths(raw, cube)) if "alternatives" in suites else None
            for span in (64, 128):
                cases, stat = dataset.make_cases(raw, cube, span)
                counts.append(dict(cube=cube, span=span, **stat))
                cases = cases[:limit]
                for i, case in enumerate(cases, 1):
                    if any(x in suites for x in ("core", "alternatives", "review")):
                        fits = basic(im, *case.endpoints)
                    if "core" in suites:
                        save("core", core(im, case, fits))
                    if "alternatives" in suites:
                        save("alternatives", alternatives(im, case, fits, paths))
                    if "jitter" in suites:
                        save("jitter", jitter(im, case))
                    if "review" in suites:
                        save("review", corrections(im, case, fits))
                    if i == 1 or i % 50 == 0 or i == len(cases):
                        for stream in out.values():
                            stream.flush()
                        print(
                            cube,
                            span,
                            i,
                            "/",
                            len(cases),
                            round(time.perf_counter() - begin, 1),
                            "s",
                            flush=True,
                        )
    with (folder / "counts.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    print("Complete", folder, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--suite", choices=SUITES, action="append", dest="suites")
    p.add_argument("--cube", action="append")
    p.add_argument(
        "--limit", type=int, help="Quick check only. Cap the number of cases per cube and span"
    )
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("A positive limit is required")
    cubes = args.cube or (dataset.DEV if args.split == "dev" else dataset.TEST)
    run(args.archive, args.output, cubes, args.split, args.suites or SUITES, args.limit)


if __name__ == "__main__":
    main()
