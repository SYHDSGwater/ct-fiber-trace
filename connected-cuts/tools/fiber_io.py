"""Read the PHercParis4 evaluation traces or a set of local operator lines.

Only the explicit acquisition command can access the public server. Raw JSON
metadata is not retained in the analysis bundle. Keep that bundle private.
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import threading
import xml.etree.ElementTree as ET

import numpy as np
from fiber_paths import PITCH

ORIGIN = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
DIR = "PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/eval_fibers/"
REG = "PHercParis4/transforms/20260411134726-to-20230205180739-r1/fit/transform.json"
GROUP = "f91a2620c6fb2a9397bbe34a333350037b7e2a4ff68c3a438610b1b33c991a85"
MAPPING = "d9443fc545b5e53cec50b1e65a284679ba18c4293cd3efa354b939d0b2c477c4"
ARRAYS = {
    "xyz": ("<f8", "f5692d3efd36b40d7dc40b22e9194839ba3e4606343a35dbef3245d6aa7eec72"),
    "index": ("<i4", "5f6ce869b1a7541f1c56f14991b6ea4bb3c20d05483e7cbeac5b5d6249634f25"),
    "tags": ("u1", "b45a9c08257c46a6ba25194e0cfcce392f326e41e75213286a2a226094dcea90"),
    "transform": ("<f8", "e4040e6c9353d13acb200f7dec750a7aa746f264510efae4cd11eb52fb05af4f"),
}
SESSION = threading.local()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def get(path, limit, params=None):
    import requests

    if not hasattr(SESSION, "client"):
        SESSION.client = requests.Session()
    for attempt in range(3):
        try:
            with SESSION.client.get(
                ORIGIN + path, params=params, stream=True, allow_redirects=False, timeout=(15, 80)
            ) as r:
                if r.status_code != 200:
                    raise OSError("Missing registered object")
                data = r.raw.read(limit + 1, decode_content=True)
                if not data or len(data) > limit:
                    raise ValueError("Unexpected response size")
                return data
        except (OSError, requests.RequestException):
            if attempt == 2:
                raise


def manifest():
    body = get("", 1500000, {"prefix": DIR, "list-type": "2"})
    if b"<!DOCTYPE" in body.upper() or b"<!ENTITY" in body.upper():
        raise ValueError("Unexpected XML declaration")
    root = ET.fromstring(body)
    names = []
    for item in root.findall("{*}Contents"):
        path = item.findtext("{*}Key")
        length = int(item.findtext("{*}Size"))
        if not path.startswith(DIR) or not 0 < length < 50000000:
            raise ValueError("Unknown registry")
        filename = path[len(DIR) :]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.json", filename):
            raise ValueError("Unexpected name")
        names.append(filename)
    if len(names) != 645 or len(set(names)) != 645:
        raise ValueError("Published collection changed")
    return sorted(names)


def read_trace(body):
    obj = json.loads(body)
    if obj.get("type") != "vc3d_fiber":
        raise ValueError("Not a fiber trace")
    x = np.asarray(obj["line_points"], float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Invalid polyline")
    tag = obj.get("vc_open_data_coordinate_space")
    if tag not in (None, "PHercParis4/20260411134726@L0"):
        raise ValueError("Unexpected volume")
    return x, (1 if tag else (2 if obj.get("coordinate_base_shape_zyx") else 0))


def validate(arrays):
    if set(arrays) != set(ARRAYS):
        raise ValueError("Wrong bundle fields")
    out = []
    for k, (dtype, digest) in ARRAYS.items():
        a = np.ascontiguousarray(arrays[k])
        if a.dtype != np.dtype(dtype) or sha(a) != digest:
            raise ValueError("Changed trace data in " + k)
        out.append(a)
    x, ix, tags, t = out
    if x.shape != (3006208, 3) or ix.shape != (646,) or tags.shape != (645,) or t.shape != (3, 4):
        raise ValueError("Invalid trace bundle dimensions")
    return tuple(out)


def prepare(out, cache=None):
    """Optional offline cache contains eval_fibers/ and transform.json."""
    if out.exists() or out.suffix != ".npz":
        raise FileExistsError("Use a new .npz output")
    if cache is not None:
        names = sorted(x.name for x in (cache / "eval_fibers").glob("*.json"))
        raw = (cache / "transform.json").read_bytes()
    else:
        names = manifest()
        raw = get(REG, 1000000)
    if sha(raw) != MAPPING:
        raise ValueError("Wrong registration")
    reg = json.loads(raw)
    if reg["fixed_volume"] != "PHercParis4-20230205180739_masked":
        raise ValueError("Wrong volume")

    def one(name):
        data = (
            (cache / "eval_fibers" / name).read_bytes()
            if cache is not None
            else get(DIR + name, 50000000)
        )
        grid, tag = read_trace(data)
        return grid, tag, name + " " + sha(data) + "\n"

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, names))
    if len(rows) != 645 or sha("".join(r[2] for r in rows).encode("ascii")) != GROUP:
        raise ValueError("The curves do not match the measured release")
    arrays = dict(
        xyz=np.vstack([r[0] for r in rows]).astype("<f8"),
        index=np.cumsum([0] + [len(r[0]) for r in rows], dtype="<i4"),
        tags=np.array([r[1] for r in rows], np.uint8),
        transform=np.array(reg["transformation_matrix"], "<f8"),
    )
    validate(arrays)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as w:
        np.savez(w, **arrays)
    return load(out)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return validate(z)


def read_own(path):
    """XYZ in the stored coordinate space, physical scale in micrometers."""
    obj = json.loads(path.read_bytes())
    pitch = float(obj["voxel_um"])
    curves = [np.asarray(x, dtype=float) for x in obj["lines"]]
    if (
        not 0.0 < pitch < 1.0e4
        or not curves
        or any(
            x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or not np.isfinite(x).all() for x in curves
        )
    ):
        raise ValueError("Expected lines of XYZ points and a positive pitch")
    x = np.vstack(curves) * (pitch / PITCH)
    offsets = np.cumsum([0] + [len(x) for x in curves], dtype=np.int64)
    matrix = np.eye(3, 4) * (PITCH / pitch)
    return x, offsets, np.zeros(len(curves), np.uint8), matrix
