"""Select unique seed locations from the public STOS archive. No model is run."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from label_space import checked, mapper, deform, PITCH

ARCHIVE = "cca25004a999cf847677d3979f6c4ab192ee7705f20236da3703e9bdae3151b8"
PITCHES = {
    "PHerc0139": 2.399,
    "PHerc1667": 2.399,
    "PHercParis4": 2.400,
    "PHerc0814": 2.399,
    "PHerc0009B": 2.401,
    "PHerc0500P2": 2.215,
}
CATEGORIES = ("ink", "no_ink", "verso", "verso_fibre", "air")
# Match the named transform and direction to each benchmark frame.
REGISTRATIONS = {
    "20250728140407": (
        "PHerc0139",
        "07879b588bd883d45722d11a1d7fabd291938eef9e7a96da45adba8e6d749db2",
        True,
    ),
    "20250804134230": (
        "PHerc0814",
        "e7fdd041bd1c10ea325f0219d0d3474bbb20314380b3c241856c9a48e768d532",
        True,
    ),
    "20250528085330": (
        "PHerc0500P2",
        "c217f032d0e76e894c74db712c3ff815b5b2e009f062a0fd30f5ec5e174b59e2",
        False,
    ),
    "20250820143440": (
        "PHerc0500P2",
        "6d2f92e46ba6aca96f67152a458934430a14572ab32e36d0ebf9c2a9b24ff349",
        True,
    ),
}


def batches(path):
    import pyarrow.parquet as pq

    table = pq.ParquetFile(checked(path, ARCHIVE))
    meta = table.read(columns=["scroll", "label", "scribble_id", "grown"], use_threads=False)
    seeds = [i for i, v in enumerate(meta["grown"].to_pylist()) if not v]
    if len(seeds) != 9263 or table.metadata.num_rows != 19094:
        raise ValueError("Unexpected STOS row count")
    # Read the coordinate column in small batches. Stop after the last seed.
    first = 0
    for chunk in table.iter_batches(batch_size=32, columns=["points_zyx"], use_threads=False):
        q = chunk.column(0)
        for i in range(len(q)):
            key = first + i
            if meta["grown"][key].as_py():
                continue
            name = meta["scroll"][key].as_py()
            c = CATEGORIES.index(meta["label"][key].as_py())
            ident = meta["scribble_id"][key].as_py()
            if not ident or name not in PITCHES:
                raise ValueError("Unrecognized seed row")
            v = q[i].values.values.to_numpy(zero_copy_only=False)
            pts = q[i].values
            # The inner fixed-size list can share its parent buffer.
            j = int(pts.offset) * 3
            x = np.ascontiguousarray(v[j : j + 3 * len(pts)].reshape(-1, 3)[:, ::-1])
            if not len(x) or not np.isfinite(x).all():
                raise ValueError("Missing coordinates")
            if not np.array_equal(x[0], np.asarray(pts[0].as_py())[::-1]) or not np.array_equal(
                x[-1], np.asarray(pts[-1].as_py())[::-1]
            ):
                raise ArithmeticError("Incorrect nested location offsets")
            yield name, ident, c, x
        first += len(q)
        if first > seeds[-1]:
            break


def locations(parts):
    labels = {}
    for ident, c, x in parts:
        if ident in labels and labels[ident] != c:
            raise ValueError("One scribble has two classes")
        labels[ident] = c
    xyz = np.concatenate([x for _, _, x in parts])
    cls = np.repeat(np.array([c for _, c, _ in parts], np.int8), [len(x) for _, _, x in parts])
    unique, idx, inv = np.unique(xyz, axis=0, return_inverse=True, return_index=True)
    inv = inv.ravel()
    ambiguous = np.zeros(len(unique), bool)
    ambiguous[inv[cls != cls[idx][inv]]] = True
    keep = ~ambiguous
    stats = dict(
        seed_rows=len(parts),
        ids=len(labels),
        observations=len(xyz),
        distinct=len(unique),
        ambiguous=int(ambiguous.sum()),
        used=int(keep.sum()),
    )
    return unique[keep], cls[idx[keep]], stats


def prepare(path, dest):
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(path.resolve()):
        raise ValueError("Choose a fresh output folder")
    by_scan = {s: [] for s in PITCHES}
    for name, key, c, x in batches(path):
        by_scan[name].append((key, c, x))
    if sum(len(parts) for parts in by_scan.values()) != 9263:
        raise ValueError("Incomplete STOS collection")
    dest.mkdir(parents=True)
    summary = {}
    for name, parts in by_scan.items():
        x, c, stats = locations(parts)
        data = x.astype(np.float64) * (PITCHES[name] / PITCH)
        counts = np.bincount(c, minlength=len(CATEGORIES))
        with (dest / (name + ".npz")).open("xb") as f:
            np.savez_compressed(f, x=data, tag=c, names=CATEGORIES)
        stats.update(counts=dict(zip(CATEGORIES, counts.tolist())))
        summary[name] = stats
        print(name, stats, flush=True)
    with (dest / "summary.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    return summary


def registration(path, frame):
    if frame == "20230205180739":
        return "PHercParis4", mapper(path, "paris4")
    if frame == "20231117161658":
        return "PHerc1667", mapper(path, "1667")
    if frame not in REGISTRATIONS:
        raise ValueError("Unsupported source frame")
    name, digest, invert = REGISTRATIONS[frame]
    data = json.loads(checked(path, digest).read_bytes())
    t = np.asarray(data["transformation_matrix"], float)
    correction = data["deformation"]
    if correction["kernel"] != "-r":
        raise ValueError("Unknown residual model")
    if invert:
        t = np.linalg.inv(np.vstack([t, [0.0, 0.0, 0.0, 1.0]]))[:3]
        correction = correction["inverse"]

    def to_frame(g):
        out = np.zeros_like(g.xyz, dtype=float)
        for i in range(0, len(g.valid), 64):
            mask = g.valid[i : i + 64]
            if not mask.any():
                continue
            x = deform(g.xyz[i : i + 64][mask], t, correction)
            out[i : i + 64][mask] = x * (PITCHES[name] / PITCH)
        return out

    return name, to_frame


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    prepare(args.archive, args.dest)
