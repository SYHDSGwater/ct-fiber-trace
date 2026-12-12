"""Local, optional protocol for SD2 as an external transfer reference.

Run after tools/prepare_villa.py. Uses a temporary memory-mapped prediction
field, up to 3.5 GiB per cube. Only the scores and timings persist.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ctfiber import dataset
from ctfiber.metrics import errors
import sd2_reference as ref


@torch.inference_mode()
def predict(ct, net, out, core=64, margin=32):
    """Per-block masked z-score, zero invalid voxels, store the interior."""
    size = core + 2 * margin
    if size % 16 or min(ct.shape) < size or any(s % core for s in ct.shape):
        raise ValueError("Expected cubes divisible by the core and tiles divisible by 16")
    start = time.perf_counter()
    starts = list(itertools.product(*(range(0, n, core) for n in ct.shape)))
    for count, lo in enumerate(starts, start=1):
        lo = np.asarray(lo, dtype=int)
        a = lo - margin
        b = a + size
        src = tuple(slice(max(0, i), min(n, j)) for i, j, n in zip(a, b, ct.shape))
        inner = tuple(slice(max(0, -i), min(size, n - i)) for i, n in zip(a, ct.shape))
        block = torch.zeros((size,) * 3)
        valid = torch.from_numpy(ct[src].astype(np.float32))
        block[inner] = (valid - valid.mean()) / valid.std(correction=0).clamp_min(1e-6)
        pred = net(block[None, None]).sigmoid()[0]
        cut = slice(margin, margin + core)
        dst = tuple(slice(i, i + core) for i in lo)
        out[dst] = pred[:, cut, cut, cut].permute(1, 2, 3, 0).numpy()
        del pred
        if count == 1 or count % 32 == 0 or count == len(starts):
            print(f"SD2 tiles {count}/{len(starts)}, {time.perf_counter()-start:.1f}s", flush=True)
    out.flush()
    return time.perf_counter() - start


def pair(api, field, case, beam):
    p, q = case.endpoints
    start = time.perf_counter()
    result = ref.run_pair(api, field, p, q, beam=beam)
    elapsed = time.perf_counter() - start
    path = result.fused_zyx
    reason = result.fusion.reason
    fallback = len(path) < 2 or not np.isfinite(path).all()
    if fallback:
        path = np.array([p, q])
    return dict(
        cube=case.cube,
        span=case.span,
        tree=case.tree,
        method=f"sd2_beam{beam}",
        ms=1000 * elapsed,
        fallback=int(fallback),
        reason=reason,
        start_error=float(np.linalg.norm(path[0] - p)),
        end_error=float(np.linalg.norm(path[-1] - q)),
        **errors(path, case.reference),
    )


def evaluate(api, net, img, tests, folder, *, threads, beam, core=64, margin=32):
    folder.mkdir(parents=True, exist_ok=True)
    cube = tests[0].cube
    csvpath = folder / f"{cube}.csv"
    done = set()
    if csvpath.exists():
        with csvpath.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["method"] != f"sd2_beam{beam}" or not row.get("length"):
                    raise ValueError(f"Incompatible or incomplete row in {csvpath}")
                done.add((int(row["span"]), row["tree"]))
    cases = [case for case in tests if (case.span, case.tree) not in done]
    if not cases:
        print(cube, "already scored")
        return
    print("SD2 transfer", cube, len(cases), flush=True)
    with tempfile.TemporaryFile(dir=folder) as cache:
        values = np.memmap(cache, dtype=np.float32, mode="w+", shape=img.shape + (7,))
        torch.set_num_threads(threads)
        elapsed = predict(img, net, values, core, margin)
        torch.set_num_threads(1)
        field = ref.ArrayField(torch.from_numpy(values).permute(3, 0, 1, 2))
        details = dict(
            cube=cube,
            shape=list(img.shape),
            inference_seconds=elapsed,
            inference_threads=threads,
            tracing_threads=1,
            beam=beam,
            core=core,
            margin=margin,
            checkpoint_sha256=ref.SHA256,
            torch=torch.__version__,
        )
        # Keep timings for prior runs when resuming a partial cube.
        info = folder / f"{cube}.json"
        restart = 0
        while info.exists():
            restart += 1
            info = folder / f"{cube}.resume-{restart}.json"
        with info.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(details, indent=2) + "\n")
        with csvpath.open("a", newline="") as f:
            writer = None
            for i, case in enumerate(cases, start=1):
                row = pair(api, field, case, beam)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if f.tell() == 0:
                        writer.writeheader()
                writer.writerow(row)
                f.flush()
                if i % 40 == 0 or i == 1 or i == len(cases):
                    print(cube, i, "/", len(cases), f"{row['ms']:.0f} ms", flush=True)
        del field, values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("villa", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--cube", action="append")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--beam", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    api = ref.setup(args.villa)
    net = ref.load_sd2(args.weights)
    cubes = dataset.DEV if args.split == "dev" else dataset.TEST
    if args.cube:
        if not set(args.cube) <= set(cubes):
            parser.error("Cube absent from requested split")
        cubes = args.cube
    for cube in cubes:
        img = dataset.load_cube(args.archive, cube)
        nml = dataset.raw_bytes(args.archive, cube, "nml")
        tests = [case for span in (64, 128) for case in dataset.make_cases(nml, cube, span)[0]]
        evaluate(api, net, img, tests, args.output, threads=args.threads, beam=args.beam)
