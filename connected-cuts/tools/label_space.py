"""Local coordinates for two sets of external annotations, with pinned source files.

Output positions are in the trace engine's 2.4-micrometer working units. This
normalization matters for the 2.399-micrometer surface and winding records.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

from fiber_paths import PITCH, to_high

INK = "1bf04b8ebf457286c88e627b575a30f8bb35b3a5953874b52f70ffdd185b7be1"
FACE = "769447044cda0f8e9e60df054a445d231fdeb586bdf5769c6358907cf611c8de"
REG_P4 = "d9443fc545b5e53cec50b1e65a284679ba18c4293cd3efa354b939d0b2c477c4"
REG_1667 = "2936b1cbf903ad32ee555d578560222b3324a14cb35462c5468147760c715578"
GROUPS = (
    "boundary",
    "recto",
    "verso",
    "scribble.recto",
    "scribble.verso",
    "scribble.recto_fibre",
    "scribble.verso_fibre",
    "scribble.air",
)


def checked(path, digest):
    path = Path(path)
    with path.open("rb") as f:
        seen = hashlib.file_digest(f, "sha256").hexdigest()
    if seen != digest:
        raise ValueError("Different source file for " + path.name)
    return path


def ink(path):
    obj = json.loads(checked(path, INK).read_bytes())
    if obj["vc_open_data_coordinate_space"] != "PHercParis4/20260411134726@L0":
        raise ValueError("Unknown ink coordinates")
    by_class = {r["name"]: r["points"] for r in obj["collections"].values()}
    order = ["ink", "noink"]
    if [len(by_class[k]) for k in order] != [2929, 6698]:
        raise ValueError("Unexpected point count")
    q = [np.asarray([row["p"] for row in by_class[key].values()], dtype=float) for key in order]
    return np.concatenate(q), np.repeat(np.arange(2, dtype=np.int8), [len(a) for a in q]), order


def selected(lengths, full):
    """Take all scribble marks and up to three quartile indices per other line."""
    if (lengths <= 0).any() or lengths.ndim != 1 or lengths.shape != full.shape:
        raise ValueError("Invalid polyline lengths")
    first = np.cumsum(lengths.astype(np.int64)) - lengths
    three = first[:, None] + (lengths[:, None] - 1) * np.arange(1, 4) // 4
    part = three[~full].ravel()
    offsets = (
        np.concatenate([np.arange(first[i], first[i] + lengths[i]) for i in np.flatnonzero(full)])
        if full.any()
        else np.empty(0, np.int64)
    )
    indices = np.unique(np.r_[part, offsets])
    rows = np.searchsorted(first, indices, side="right") - 1
    return indices, rows


def faced_rows(path):
    """One Parquet row group at a time. Keep group and turn IDs only locally."""
    import pyarrow.parquet as pq

    data = pq.ParquetFile(checked(path, FACE))
    offset = 0
    for i in range(data.num_row_groups):
        batch = data.read_row_group(
            i, columns=["group", "label", "winding", "points_zyx"], use_threads=False
        )
        points = batch["points_zyx"].combine_chunks()
        lengths = np.diff(points.offsets.to_numpy()).astype(np.int64)
        groups = batch["group"].to_pylist()
        labels = batch["label"].to_pylist()
        types = np.array(
            [
                GROUPS.index("scribble." + name if k == "scribble" else k)
                for k, name in zip(groups, labels)
            ],
            np.int8,
        )
        winding = np.array(
            [-1000 if t is None else t for t in batch["winding"].to_pylist()], np.int16
        )
        q, line = selected(lengths, types >= 3)
        coord = points.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3)
        if len(coord) != lengths.sum():
            raise ValueError("Inconsistent nested offsets")
        xyz = coord[q, ::-1].astype(float)
        if not np.isfinite(xyz).all():
            raise ValueError("Missing face positions")
        yield xyz * (2.399 / PITCH), types[line], winding[line], (line + offset).astype(np.int32)
        offset += len(lengths)
        del points, batch, coord
    if offset != 296339:
        raise ValueError("Unexpected row count")


def faces(path):
    items = list(faced_rows(path))
    x, c, _, _ = [np.concatenate(t) for t in zip(*items)]
    return x, c, list(GROUPS)


def deform(q, affine, record):
    """Affine map with the published residual thin-plate term, in XYZ order."""
    norm = (np.asarray(q, dtype=float) - record["centre"]) / record["scale"]
    centers = (np.asarray(record["control_points"], float) - record["centre"]) / record["scale"]
    a = np.asarray(record["affine"], float)
    v = np.asarray(record["weights"], float)
    result = np.empty_like(norm)
    for start in range(0, len(q), 4096):
        end = start + 4096
        u = norm[start:end]
        t = np.asarray(q[start:end], float)
        result[start:end] = (
            t @ affine[:, :3].T + affine[:, 3] + a[0] + u @ a[1:] - cdist(u, centers) @ v
        )
    return result


def mapper(path, scan):
    if scan == "paris4":
        info = json.loads(checked(path, REG_P4).read_bytes())
        fixed = np.asarray(info["transformation_matrix"], float)
        return lambda g: to_high(g.xyz, fixed)
    if scan != "1667":
        raise ValueError("Unknown coordinate system")
    info = json.loads(checked(path, REG_1667).read_bytes())
    if info["fixed_volume"] != "20231117161658-7.910um-53keV-masked.zarr":
        raise ValueError("Wrong reference volume")
    t = np.asarray(info["transformation_matrix"], float)
    inverse = np.linalg.inv(np.vstack([t, [0.0, 0.0, 0.0, 1.0]]))[:3]
    correction = info["deformation"]
    if correction["model"] != "thin-plate-spline" or correction["kernel"] != "-r":
        raise ValueError("Unexpected residual model")

    def project(g):
        out = np.zeros_like(g.xyz, dtype=np.float64)
        for i in range(0, len(g.valid), 64):
            m = g.valid[i : i + 64]
            if m.any():
                high = deform(g.xyz[i : i + 64][m], inverse, correction["inverse"])
                out[i : i + 64][m] = high * (2.399 / PITCH)
        return out

    return project
