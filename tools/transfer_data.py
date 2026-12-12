"""Pinned 2026 VC3D controls and local sparse CT data for TRANSFER.md.

Without a subcommand that downloads data, this module only reads local files.
The transfer cache contains 128³ raw tiles from two specific Zarr v2 arrays.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from html.parser import HTMLParser
from itertools import product
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD = "https://dl.ash2txt.org/datasets/spiral_datasets/"
BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
INDEX = ROOT / "study" / "transfer-index.json"
SIDE = 128


@dataclass(frozen=True)
class Collection:
    name: str
    uuid: str
    directory: str
    volume: str
    shape: tuple[int, int, int]
    um: float
    controls: str
    cache: str
    count: int


SOURCES = {
    "0332": Collection(
        "PHerc0332",
        "20251211183505",
        "PHerc0332/20251211183505/fibers/manual/hub_fibers_266/",
        "PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2/",
        (8398, 3941, 3941),
        9.596,
        "hub",
        "ox",
        43,
    ),
    "paris": Collection(
        "PHercParis4",
        "20260411134726",
        "PHercParis4/eval_fibers/",
        "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2/",
        (18946, 8174, 8174),
        9.600,
        "paris",
        "paris",
        47,
    ),
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def record_id(filename):
    return sha(("v1/controls/" + filename).encode("utf-8"))[:20]


class DirectoryParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            name = dict(attrs).get("href")
            if name and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,110}\.json", name):
                self.names.add(name)


def directory_names(data):
    parser = DirectoryParser()
    parser.feed(data.decode("utf-8"))
    ids = {record_id(f): f for f in parser.names}
    if len(ids) != len(parser.names):
        raise ValueError("Duplicate record identifiers")
    return ids


def tile_key(index):
    return "z" + "_".join(str(t) for t in index)


def tile_path(folder, source, key):
    if not re.fullmatch(r"z[0-9]+_[0-9]+_[0-9]+", key):
        raise ValueError("Unexpected tile ID")
    return Path(folder) / "tiles" / source.cache / key


def check_digest(data, expected):
    if sha(data) != expected:
        raise ValueError("Data checksum mismatch. Use the published source revision.")


class LocalTiles:
    """Read a bounded box without interpreting absent chunks as air."""

    dtype = np.dtype("u1")

    def __init__(self, folder, src, digests):
        self.folder = folder
        self.src = src
        self.shape = src.shape
        self.digests = digests

    @lru_cache(maxsize=12)
    def tile(self, key):
        if key not in self.digests:
            raise ValueError(f"Tile {key} is outside the study cache")
        path = tile_path(self.folder, self.src, key)
        if not path.is_file() or path.stat().st_size != SIDE**3:
            raise ValueError(f"Missing or incomplete tile {key}. Download this case first.")
        data = path.read_bytes()
        check_digest(data, self.digests[key])
        return np.frombuffer(data, dtype=self.dtype).reshape((SIDE,) * 3)

    def __getitem__(self, box):
        if len(box) != 3 or not all(isinstance(s, slice) and s.step in (None, 1) for s in box):
            raise IndexError("Use three unit-stride slices")
        limits = [s.indices(n) for s, n in zip(box, self.shape)]
        lo = np.array([r[0] for r in limits])
        hi = np.array([r[1] for r in limits])
        dims = np.maximum(0, hi - lo)
        if dims.max() > 1024 or np.prod(dims) > 128**3 * 48:
            raise ValueError("Use a local box to read the sparse study cache")
        out = np.empty(tuple(dims), dtype=self.dtype)
        if not out.size:
            return out
        for idx in product(*(range(a // SIDE, (b - 1) // SIDE + 1) for a, b in zip(lo, hi))):
            origin = np.asarray(idx) * SIDE
            left = np.maximum(origin, lo)
            right = np.minimum(origin + SIDE, hi)

            def cut(offset):
                return tuple(slice(a, b) for a, b in zip(left - offset, right - offset))

            out[cut(lo)] = self.tile(tile_key(idx))[cut(origin)]
        return out


@dataclass
class ControlCase:
    tree: str
    index: int
    endpoints: np.ndarray
    omitted: np.ndarray
    extra: tuple | None
    reference: None = None


def choose(doc, key):
    """Select by spacing and span tags only, before looking at any CT evidence."""
    controls = doc["control_points"]
    xyz = [c["position"] for c in controls]
    if len(xyz) < 3:
        return None
    pts = np.array(xyz, dtype=float)[:, ::-1] / 4
    if pts.shape != (len(xyz), 3) or not np.isfinite(pts).all():
        raise ValueError("Expected finite VC3D controls")

    def clean(start, stop):
        return not any(c.get("tags") for c in controls[start : stop + 1]) and not any(
            (c.get("segment_to_next") or {}).get("tags") for c in controls[start:stop]
        )

    candidates = []
    for i in range(1, len(pts) - 1):
        if not clean(i - 1, i + 1):
            continue
        p, r, q = pts[i - 1 : i + 2]
        d = np.linalg.norm(q - p)
        if not 32 <= d <= 154:
            continue
        t = (q - p) @ (r - p) / (d * d)
        if 0.15 <= t <= 0.85:
            candidates.append((abs(96 - d), abs(t - 0.5), i))
    if not candidates:
        return None
    i = min(candidates)[-1]
    p, r, q = pts[i - 1 : i + 2]
    extra = None
    if 2 <= i < len(pts) - 2 and clean(i - 2, i + 2):
        tangents = (p - pts[i - 2], pts[i + 2] - q)
        if min(np.linalg.norm(x) for x in tangents) > 0:
            extra = tangents
    return ControlCase(key, i, np.stack([p, q]), r, extra)


def inventory(source):
    return json.loads(INDEX.read_text(encoding="utf-8"))[source]


def local_files(folder, src):
    files = [f for f in (Path(folder) / src.controls).glob("*.json") if f.is_file()]
    names = {record_id(f.name): f for f in files}
    if len(names) != len(files):
        raise ValueError("Duplicate record identifier")
    return names


def cases(folder, source, only=None):
    src = SOURCES[source]
    info = inventory(source)
    names = local_files(folder, src)
    selected = []
    from ctfiber.frames import binding

    if only and only not in info["files"]:
        raise ValueError("Unknown control example")
    for key, row in info["files"].items():
        if only and key != only:
            continue
        if key not in names:
            raise ValueError(f"Missing annotation {key}. Run transfer_data.py first.")
        raw = names[key].read_bytes()
        check_digest(raw, row["sha256"])
        doc = json.loads(raw)
        uuid, scale = binding(doc)
        if uuid not in (src.uuid, None) or scale not in (None, 1):
            raise ValueError("Unexpected source coordinates")
        case = choose(doc, key)
        if (case is not None) != bool(row.get("tiles")):
            raise ValueError("Selected cases differ from TRANSFER.md")
        if case is not None:
            selected.append(case)
    if len(selected) != (1 if only else src.count):
        raise ValueError("Incomplete set of transfer examples")
    return LocalTiles(folder, src, info["hashes"]), selected


def retrieve(url, limit):
    last = None
    for delay in (0, 2, 6, 15):
        if delay:
            time.sleep(delay)
        try:
            req = Request(
                url, headers={"User-Agent": "CTFiberTrace/0.1 (public study reproduction)"}
            )
            with urlopen(req, timeout=60) as resp:
                if not resp.geturl().startswith((BUCKET, DOWNLOAD)):
                    raise ValueError("Unexpected download redirect")
                data = resp.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("Unexpected size")
                return data
        except OSError as e:
            last = e
    raise OSError(f"Could not download {url}") from last


def implicit_fill(metadata, listing):
    """Require a complete listing. Never replace a failed download with a guess."""
    expected = SOURCES["0332"].volume + "48/23/"
    doc = ET.fromstring(listing)
    array = json.loads(metadata)
    if (
        array.get("zarr_format") != 2
        or array.get("fill_value") != 0
        or array.get("dtype") != "|u1"
        or array.get("chunks") != [SIDE] * 3
        or tuple(array.get("shape", ())) != SOURCES["0332"].shape
        or doc.findtext("{*}Prefix") != expected
        or doc.findtext("{*}IsTruncated") != "false"
    ):
        raise ValueError("Unexpected PHerc0332 volume or incomplete listing")
    keys = {entry.text for entry in doc.iterfind(".//{*}Key")}
    if expected + "12" not in keys or expected + "11" in keys:
        raise ValueError("The Zarr chunk listing has changed")
    return bytes(SIDE**3)


def sparse_chunk():
    src = SOURCES["0332"]
    query = urlencode({"list-type": "2", "prefix": src.volume + "48/23/", "max-keys": 60})
    return implicit_fill(
        retrieve(BUCKET + src.volume + ".zarray", 65536), retrieve(BUCKET + "?" + query, 262144)
    )


def cache_file(path, url, limit, digest, *, implicit=False):
    if path.exists():
        if path.stat().st_size > limit:
            raise ValueError("Unexpected local file size")
        check_digest(path.read_bytes(), digest)
        return
    data = sparse_chunk() if implicit else retrieve(url, limit)
    check_digest(data, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def download(folder, source, only=None):
    src = SOURCES[source]
    info = inventory(source)
    files = info["files"]
    if only:
        if not files.get(only, {}).get("tiles"):
            raise ValueError("Choose an eligible record ID from the scores")
        files = {only: files[only]}
    folder = Path(folder)
    existing = local_files(folder, src)
    names = {}
    if not set(files).issubset(existing):
        names = directory_names(retrieve(DOWNLOAD + src.directory, 2 * 1024**2))
    keys = sorted(set(t for f in files.values() for t in f.get("tiles", [])))
    print(src.name, len(files), "records", len(keys), "chunks", 2 * len(keys), "MiB of CT")
    for key, row in files.items():
        path = existing.get(key)
        if path is None:
            if key not in names:
                raise ValueError(f"Record {key} no longer present in public index")
            path = folder / src.controls / names[key]
        cache_file(path, DOWNLOAD + src.directory + path.name, 4_000_000, row["sha256"])
    for i, tile in enumerate(keys, 1):
        path = tile_path(folder, src, tile)
        url = BUCKET + src.volume + tile[1:].replace("_", "/")
        cache_file(
            path,
            url,
            SIDE**3,
            info["hashes"][tile],
            implicit=(source == "0332" and tile == "z48_23_11"),
        )
        if i % 25 == 0 or i == len(keys):
            print("Checked", i, "/", len(keys), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fetch a verified private cache of the transfer study.")
    p.add_argument("folder", type=Path)
    p.add_argument("--source", choices=SOURCES)
    p.add_argument("--record", help="One eligible ID only, with --source")
    args = p.parse_args()
    if args.record and not args.source:
        p.error("Choose --source with --record")
    print("Data terms https://dl.ash2txt.org/LICENSE.txt. Do not redistribute this cache.")
    for source in [args.source] if args.source else SOURCES:
        download(args.folder, source, args.record)
