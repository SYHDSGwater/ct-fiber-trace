"""Equal samples for competing subsets of a margin in a common CT frame.

Each record consists of a chart ID, original checked raster, wider offer,
conservative subset and selected subset. The offer determines every sample
location, and all other offers remain competitors for both subsets.
"""

from pathlib import Path
import argparse
import gc
import json
import math
import numpy as np
from frame_union import Cloud, changed, integrate
from grid import read
from late_cut import check_parent
from run_cut import dump

ARMS = ("offer", "conservative", "selected", "extra")


def summarize(values, comparisons=48):
    if not values or comparisons < 1:
        raise ValueError("Need observations and a positive family size")
    result = {}
    for name in ARMS:
        v = [item[name] for item in values]
        squared = math.fsum(s["sum_squared_weights_cm4"] for s in v)
        item = dict(
            charts=len(v),
            charts_with_cells=sum(t["cells"] > 0 for t in v),
            cells=sum(t["cells"] for t in v),
            area_cm2=math.fsum(t["cm2"] for t in v),
            integration_bound_cm2=math.sqrt(0.5 * squared * math.log(2 * comparisons / 0.05)),
            distance_um=[10, 20, 40, 80],
        )
        for mode in ("same_split_cm2", "outside_prior_cm2", "outside_other_new_too_cm2"):
            item[mode] = [math.fsum(t[mode][j] for t in v) for j in range(4)]
            item[mode + "_positive_charts"] = [sum(t[mode][j] > 0 for t in v) for j in range(4)]
        result[name] = item
    for field in (
        "cells",
        "area_cm2",
        "same_split_cm2",
        "outside_prior_cm2",
        "outside_other_new_too_cm2",
    ):
        if not np.allclose(
            np.asarray(result["selected"][field]) - result["conservative"][field],
            result["extra"][field],
            rtol=1.0e-11,
            atol=1.0e-10,
        ):
            raise ArithmeticError("Inconsistent area decomposition")
    return result


def compare(entries, shape, pitch, draws=64):
    rows = list(entries)
    if not rows or len(shape) != 3 or any(type(t) is not int or t <= 1 for t in shape):
        raise ValueError("Expected rows and a positive Z,Y,X frame")
    if not 0 < pitch < 1000 or not 1 <= draws <= 512:
        raise ValueError("Invalid resolution or sample count")
    arrays = []
    parts = []
    seeds = []
    for label, a, b, c, d in rows:
        if not isinstance(label, str) or not label or "\x00" in label:
            raise ValueError("Expected a chart label")
        before = read(a)
        offer = read(b)
        check_parent(offer, before)
        index, coords, weights = changed(offer, before.ok, shape)
        frozen = read(c)
        chosen = read(d)
        check_parent(offer, chosen)
        check_parent(chosen, frozen)
        check_parent(frozen, before)
        was = frozen.ok.ravel()[index]
        now = chosen.ok.ravel()[index]
        if (was & ~now).any():
            raise ArithmeticError("A prior cell disappeared")
        arrays.append(coords)
        parts.append((weights, (np.ones(len(index), bool), was, now, now & ~was)))
        seeds.append(int.from_bytes(("margin-" + label).encode("utf8"), "little"))
        del before, offer, chosen, frozen
        gc.collect()
    if len(set(seeds)) != len(seeds):
        raise ValueError("Supply a distinct label per chart")
    if sum(map(len, arrays)):
        cloud = Cloud(arrays, seeds, pitch, draws)
        for j, row in enumerate(rows):
            cloud.old(read(row[1]), j, shape)
            gc.collect()
        counts = cloud.finish()
    else:
        counts = [np.zeros((0, 4, 3, 4), np.int32) for _ in rows]
    return {
        entry[0]: {
            name: integrate(weights[mask], score[mask], pitch, draws)
            for name, mask in zip(ARMS, groups)
        }
        for entry, (weights, groups), score in zip(rows, parts, counts)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, help="List of five-field rows, one CT frame at a time")
    p.add_argument("result", type=Path)
    p.add_argument("--zyx", type=int, nargs=3, required=True)
    p.add_argument("--pitch", type=float, required=True, help="Source spacing in micrometers")
    p.add_argument("--draws", type=int, default=64)
    a = p.parse_args()
    rows = [(key, *map(Path, files)) for key, *files in json.loads(a.inputs.read_bytes())]
    if (
        a.result.exists()
        or a.result.is_symlink()
        or any(
            a.result.resolve().is_relative_to(path.resolve()) for row in rows for path in row[1:]
        )
    ):
        raise FileExistsError("Choose a new output outside all inputs")
    by_chart = compare(rows, a.zyx, a.pitch, a.draws)
    results = summarize(list(by_chart.values()))
    dump(a.result, dict(aggregate=results, draws=a.draws))
    print(
        "Selected area beyond all previous charts and other offers at 40 microns",
        results["selected"]["outside_other_new_too_cm2"][2],
        "square centimeters",
    )
