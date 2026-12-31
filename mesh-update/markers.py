"""Measure the exported Oxford grids at fixed external reference positions.

Create a local index once for each fit and survey region. Then score only
windows present for both fits, on the same row and column correspondences.
No observations, surfaces or intermediate arrays belong in a public report.
"""

from __future__ import annotations
import argparse
import json
import hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np

from survey import windows, save
from paired_io import check_output, read_pair, checked_grid

SEEDS = ("s1", "s2")


def get(p):
    return json.loads(p.read_bytes())


def put(dest, loader, truth, tag):
    index = loader.lattice[loader.index]
    w = np.asarray(loader.weights, dtype=np.float64)
    if not (len(truth) == len(index) == len(w) == len(tag)) or index.shape[:2] != w.shape:
        raise ArithmeticError("Inconsistent reference positions")
    if not np.allclose(w.sum(1), 1.0) or not np.isfinite(truth).all():
        raise ArithmeticError("Invalid fixed interpolation")
    with dest.open("xb") as f:
        np.savez_compressed(f, truth=truth, tag=tag, ij=index, weights=w)


def build(data, measurements, seed, dest):
    import torch
    from delivery import ox_data, ox_model, ox_distance, ox_fibers, ox_positions
    from gaps import sheet_distance
    import graph_centers

    check_output(dest, [data, measurements])
    torch.set_num_threads(1)
    info = {s: get(measurements / s / "record.json") for s in SEEDS}
    region = info[seed]["scope"]
    if region not in ("near", "far"):
        raise ValueError("Unsupported scoring region")
    for s, v in info.items():
        if v["seed"] != s or v["state"] != ox_model.STATE[s] or v["scope"] != region:
            raise ValueError("Incompatible fitted observations")
        if v["hashes"]["quads.npz"] != ox_positions.hash_file(measurements / s / "quads.npz"):
            raise ValueError("Changed patch measurements")
    ox_data.setup(data)
    ck = ox_model.state(data, seed)
    net = ox_model.build(data, ck)
    tr = net.get_slice_to_spiral_transform()
    dr = net.get_dr_per_winding().detach()
    dest.mkdir(parents=True)
    recordings = json.loads(ox_data.read(data, "anchors/anchors_held_records.json"))
    x, t, z, u, _, reject = ox_fibers.locate(recordings, ck, tr, dr)
    if reject.any():
        raise ValueError("Some held positions could not be assigned")
    ref = sheet_distance.locate(np.tile(z, 2), u.ravel())
    put(dest / "fibers.npz", ref, np.tile(x, (2, 1)), np.tile(t, 2))
    if region == "near":
        import s1_score as prior

        ox_data.store(
            dest / "dataset/umbilicus.json", ox_data.read(data, "umbilicus/umbilicus.json")
        )
        with patch.object(prior.S, "D", str(dest.resolve())):
            lines = prior.S.load_lines(str(ox_data.lines(data)), 8, verbose=False)
        x, count, ref = ox_distance.locations(tr, float(dr), lines)
        put(
            dest / "lines.npz",
            ref,
            np.tile(x, (2, 1)),
            np.tile(np.repeat(np.arange(len(count)), count), 2),
        )
    x, _, tag, z, u, use, _ = graph_centers.assign(data, ck, tr, dr, seed)
    take = use.copy()
    for s in SEEDS:
        with np.load(measurements / s / "quads.npz", allow_pickle=False) as a:
            if not np.array_equal(tag, a["tag"]):
                raise ValueError("Different patch identities")
            if s == seed and not np.array_equal(use, a["eligible"]):
                raise ValueError("Different eligibility")
            take &= a["eligible"] & a["support"]
    loc = sheet_distance.locate(z[take], u[take])
    put(dest / "patches.npz", loc, x[take], tag[take])
    save(dest / "record.json", dict(seed=seed, region=region, correction=info[seed]["correction"]))
    print("Indexed", region, seed, int(take.sum()), "patch observations")


def rows_of(index, kind, second):
    with np.load(index / (kind + ".npz"), allow_pickle=False) as f:
        stop = len(f["tag"])
        at = slice(None)
        if kind != "patches":
            at = slice(stop // 2, None) if second else slice(None, stop // 2)
        ij, w, truth, tags = tuple(f[k][at] for k in ("ij", "weights", "truth", "tag"))
        if (
            ij.ndim != 3
            or ij.shape[-1] != 2
            or ij.shape[:2] != w.shape
            or ij.dtype.kind not in "iu"
            or not np.isfinite(w).all()
            or not np.allclose(w.sum(1), 1.0)
            or truth.shape != (len(w), 3)
            or not np.isfinite(truth).all()
            or len(tags) != len(w)
            or kind != "patches"
            and stop % 2
        ):
            raise ValueError("Unusable index")
        return ij, w, truth, tags


def observations(index, run, mode, kind, second=False):
    settings = get(run / "settings.json")
    meta = get(index / "record.json")
    region = meta["region"]
    if (
        meta["seed"] != settings["inputs"]["seed"]
        or region != settings["inputs"]["region"]
        or meta["correction"] != settings["inputs"]["field"]
    ):
        raise ValueError("Use the same input field for reference and export")
    points, w, truth, tag = rows_of(index, kind, second)
    seen = np.full(len(tag), -1, int)
    result = np.zeros((4, len(tag)), float)
    for num, (key, start, turn, rows) in enumerate(windows(region, mode)):
        folder = run / f"{key}-{region}-{start}-{turn}"
        if not (folder / "domain.json").exists():
            raise ValueError("Include all windows of the requested group and both limits")
        i = points[..., 0] - int((start - 1850) // 4)
        j = points[..., 1] - (turn * 1536 - 192)
        take = ((i >= 0) & (i < rows) & (j >= 0) & (j < 1921)).all(1)
        if not take.any():
            continue
        if (seen[take] >= 0).any():
            raise ValueError("Multiple assignments to one position")
        seen[take] = num
        pair = read_pair(folder / "original", folder / "proposal", 2)
        grids = [pair.a, pair.b]
        for limit in ("free", "cap"):
            record = get(folder / limit / "report.json")
            if record["pair_sha256"] != pair.fingerprint():
                raise ValueError("Mismatched export pair")
            rel = record["edit_folder"]
            if not rel.startswith("ctft-update-") or Path(rel).name != rel:
                raise ValueError("Expected a local output surface")
            grid = checked_grid(folder / limit / rel, 2)
            if not np.array_equal(grid.valid, pair.valid):
                raise ValueError("Altered surface support")
            digest = hashlib.sha256(np.ascontiguousarray(grid.points, dtype="<f4")).hexdigest()
            out = get(folder / (limit + ".json"))
            if (
                digest != record["output_sha256"]
                or digest != out["points_sha256"]
                or record["working_level"] != 2
            ):
                raise ValueError("Output positions or working frame changed")
            grids.append(grid.points)
        for k, g in enumerate(grids):
            fitted = np.einsum("ij,ijk->ik", w[take], g[i[take], j[take]].astype(float))
            result[k, take] = np.linalg.norm(fitted - truth[take], axis=1)
    return tag, seen, result


def summarize(a, b):
    tag, seen, x = a
    other, chosen, y = b
    if (
        not np.array_equal(tag, other)
        or x.shape != y.shape
        or x.shape != (4, len(tag))
        or seen.shape != chosen.shape
        or seen.shape != (len(tag),)
    ):
        raise ValueError("Different observation groups")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid distance measurements")
    mask = (seen == chosen) & (seen >= 0)
    n = int(mask.sum())
    if not n:
        return dict(sites=0, groups=0)
    values = np.stack([x[:, mask], y[:, mask]])
    result = dict(
        sites=n, groups=int(len(np.unique(tag[mask]))), windows=int(len(np.unique(seen[mask])))
    )
    for i, name in enumerate(("original", "band", "checked", "capped")):
        d = values[:, i]
        result[name] = dict(
            mean_cap24=float(np.minimum(d, 24.0).mean()),
            fraction_6_pct=float((d <= 6.0).mean() * 100.0),
        )
    return result


def check(indices, surveys, group, dest):
    check_output(dest, [indices, surveys])
    region = get(indices / "s1" / "record.json")["region"]
    kinds = ["patches", "fibers"] + (["lines"] if region == "near" else [])
    out = {}
    for kind in kinds:
        for second in [False, True] if group == "large" and kind != "patches" else [False]:
            rec = [observations(indices / s, surveys / s, group, kind, second) for s in SEEDS]
            row = summarize(*rec)
            name = kind + ("_nearest" if second else "")
            print(
                name,
                row["sites"],
                [
                    round(row[k]["mean_cap24"], 5)
                    for k in ("original", "band", "checked", "capped")
                    if k in row
                ],
            )
            out[name] = row
    save(dest, out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    ops = p.add_subparsers(dest="op", required=True)
    q = ops.add_parser("index")
    for k in ("data", "measurements", "dest"):
        q.add_argument(k, type=Path)
    q.add_argument("--seed", required=True, choices=SEEDS)
    t = ops.add_parser("measure")
    for k in ("indices", "surveys", "dest"):
        t.add_argument(k, type=Path)
    t.add_argument("--group", required=True, choices=("regular", "targeted", "fresh", "large"))
    args = vars(p.parse_args())
    action = args.pop("op")
    (build if action == "index" else check)(**args)
