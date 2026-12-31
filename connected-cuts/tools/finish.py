"""An optional strip path through Villa flatboi, followed by a fresh contact check.

Use only on a strip. The full-scroll lasagna route has a different interface.
Coordinate fidelity is relative to each pass's own input. Flattening resamples.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import os
import subprocess
import time

import numpy as np
from component_cut import export
from fast_census import pairs_for
from grid import read
from large_grid import solve_sparse
from run_cut import check_written, dump
from strip_cost import above, cleanup


def correct_flat(src, dest, kernel, workers=4):
    """Check a flattened grid and make a new, excised copy only when needed."""
    src, dest = Path(src).resolve(), Path(dest).resolve()
    if dest.exists() or dest.is_relative_to(src):
        raise ValueError("Choose an unused output outside the input")
    g = read(src)
    pairs, stat = pairs_for(g, workers, kernel)
    if not stat["positive"]:
        raise ValueError("There is no usable positive-Z geometry")
    info = dict(before=stat, pre_area=float(g.area.sum()), pre_sites=int(g.valid.sum()))
    if not len(pairs):
        dest.mkdir(parents=True)
        info.update(
            already_clean=True,
            area_after=info["pre_area"],
            surviving=info["pre_sites"],
            removed=0,
            after=stat,
            kept_xyz_equal=True,
        )
    else:
        cut, log = solve_sparse(g, pairs)
        target = export(src, dest, g, cut, log)
        measure = check_written(g, target, cut, pairs, kernel, workers)
        info.update(
            already_clean=False,
            after=measure["measured"],
            surviving=measure["kept_vertices"],
            removed=int(cut.sum()),
            area_after=log["saved_area"],
            kept_xyz_equal=measure["unchanged_coordinates"],
            choice=log["choice"],
        )
    dump(dest / "postcheck.json", info)
    return info


def prepare_strip(src, out):
    """Use the same valid-mask operation as Villa render_ink's strip branch."""
    g = read(src)
    current = above(g)
    keep, fallback = cleanup(current, 3)
    if fallback:
        raise ValueError("Cleanup would remove the entire strip. Review the source.")
    if not np.any(keep[:-1, :-1] & keep[:-1, 1:] & keep[1:, :-1] & keep[1:, 1:] & g.ok):
        raise ValueError("The selected component has no complete eligible quads")
    return export(src, out, g, g.valid & ~keep, dict(action="strip cleanup"))


def run_engine(program, folder, out, workers, appimage=False):
    if not 1 <= workers <= 32:
        raise ValueError("Use 1 to 32 CPU threads")
    program = Path(program).resolve(strict=True)
    folder = Path(folder).resolve(strict=True)
    out = Path(out).resolve()
    if out.exists() or out.is_relative_to(folder):
        raise ValueError("Choose a new sibling output")
    if os.name != "posix":
        raise RuntimeError("Run the strip integration under Linux or WSL")
    temp = out.parent / "local-runtime"
    temp.mkdir()
    env = dict(
        PATH="/usr/bin:/bin",
        HOME=str(temp),
        TMPDIR=str(temp),
        WANDB_MODE="disabled",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        LANG="C.UTF-8",
        OPENBLAS_CORETYPE="Haswell",
        OPENBLAS_NUM_THREADS=str(workers),
        PASTIX_NUM_THREADS=str(workers),
        OMP_NUM_THREADS=str(workers),
    )
    cmd = [str(program)]
    if appimage:
        cmd.append("flatboi")
    cmd.extend([str(folder), "--output=" + str(out), "50", "symmetric_dirichlet", "--keep=6.2500"])
    start = time.perf_counter()
    log = out.parent / "flatboi.log"
    with log.open("xb") as f:
        job = subprocess.run(
            cmd,
            cwd=out.parent,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=2400,
        )
    if job.returncode:
        raise RuntimeError(f"flatboi stopped with status {job.returncode}. See {log}")
    return time.perf_counter() - start


def finish(src, dest, kernel, workers=4, flatboi=None, appimage=None):
    """If no flattener is given, check an already-flattened input."""
    src, dest = Path(src).resolve(), Path(dest).resolve()
    if dest.exists() or dest.is_relative_to(src):
        raise ValueError("Choose an unused output outside your surface")
    kernel = Path(kernel).resolve(strict=True)
    if flatboi is not None and appimage is not None:
        raise ValueError("Choose one executable")
    if flatboi is None and appimage is None:
        return correct_flat(src, dest, kernel, workers)
    initial = read(src)
    pairs, census = pairs_for(initial, workers, kernel)
    if len(pairs):
        raise ValueError("The source still has contacts. Run run_cut.py cut before flattening.")
    del initial
    dest.mkdir(parents=True)
    cleaned = prepare_strip(src, dest / "cleaned")
    raw = dest / "resampled.tifxyz"
    secs = run_engine(flatboi or appimage, cleaned, raw, workers, appimage is not None)
    result = correct_flat(raw, dest / "post", kernel, workers)
    result.update(
        seconds_flatboi=secs,
        initial_census=census,
        final_surface="resampled.tifxyz" if result["already_clean"] else "post/review-cut.tifxyz",
    )
    dump(dest / "report.json", result)
    return result


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("src", type=Path)
    cmd.add_argument("dest", type=Path)
    cmd.add_argument("--kernel", type=Path, required=True)
    cmd.add_argument("--workers", type=int, default=4)
    method = cmd.add_mutually_exclusive_group()
    method.add_argument(
        "--flatboi", type=Path, help="Clean a strip, run this flatboi executable, then check again"
    )
    method.add_argument(
        "--appimage", type=Path, help="Use a VC3D multi-tool or its extracted AppRun"
    )
    report = finish(**vars(cmd.parse_args()))
    print("After resampling", report["before"]["pairs"], "conflicting quad pairs")
    print(
        "After final check",
        report["after"]["pairs"],
        "pairs and",
        report["removed"],
        "additional omissions",
    )
    if "final_surface" in report:
        print("Inspect", report["final_surface"])
    elif report["already_clean"]:
        print("No copy needed. Results refer to the supplied surface.")
    else:
        print("Inspect the new review-cut.tifxyz")
