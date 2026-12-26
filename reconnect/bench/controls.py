"""Transfer test on a disjoint sample of recent PHerc. 0332 control files.
Reuses the checked sparse volume reader from CT Fiber Trace.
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
INDEX = ROOT / "study" / "external.json"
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
        "controls",
        "ox",
        186,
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


def local_files(folder, src):
    files = [f for f in (Path(folder) / src.controls).glob("*.json") if f.is_file()]
    names = {record_id(f.name): f for f in files}
    if len(names) != len(files):
        raise ValueError("Duplicate record identifier")
    return names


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


def implicit_fill(metadata, listing, key):
    """Require positive evidence that a chunk is absent from a sparse Zarr array."""
    if not re.fullmatch(r"z[0-9]+_[0-9]+_[0-9]+", key):
        raise ValueError("Bad tile key")
    z, y, x = map(int, key[1:].split("_"))
    if any(i * SIDE >= n for i, n in zip((z, y, x), SOURCE.shape)):
        raise ValueError("Tile outside scan")
    prefix = SOURCE.volume + f"{z}/{y}/"
    doc = ET.fromstring(listing)
    array = json.loads(metadata)
    if (
        array.get("zarr_format") != 2
        or array.get("fill_value") != 0
        or array.get("dtype") != "|u1"
        or array.get("chunks") != [SIDE] * 3
        or tuple(array.get("shape", ())) != SOURCE.shape
        or array.get("dimension_separator") != "/"
        or array.get("compressor") is not None
        or doc.findtext("{*}Prefix") != prefix
        or doc.findtext("{*}IsTruncated") != "false"
    ):
        raise ValueError("Unexpected PHerc0332 volume or incomplete listing")
    keys = {entry.text for entry in doc.iterfind(".//{*}Key")}
    if len(keys) != int(doc.findtext("{*}KeyCount")) or prefix + str(x) in keys:
        raise ValueError("Chunk exists or the listing is incomplete")
    return bytes(SIDE**3)


def sparse_chunk(key):
    tile_path(Path("."), SOURCE, key)
    z, y, _ = map(int, key[1:].split("_"))
    query = urlencode({"list-type": "2", "prefix": SOURCE.volume + f"{z}/{y}/", "max-keys": 60})
    return implicit_fill(
        retrieve(BUCKET + SOURCE.volume + ".zarray", 65536),
        retrieve(BUCKET + "?" + query, 262144),
        key,
    )


def manifest():
    cohort = json.loads((ROOT / "study" / "cohort.json").read_bytes())
    info = json.loads(INDEX.read_bytes())
    if info["lock"] != sha((ROOT / "study" / "lock.json").read_bytes()):
        raise ValueError("Tile manifest is for another benchmark lock")
    return {"records": cohort, "tiles": info["tiles"], "implicit": info.get("implicit", [])}


def cache_file(path, url, limit, digest, *, implicit=False):
    if path.exists():
        if path.stat().st_size > limit:
            raise ValueError("Unexpected local file size")
        check_digest(path.read_bytes(), digest)
        return
    data = sparse_chunk(implicit) if implicit else retrieve(url, limit)
    check_digest(data, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


SOURCE = SOURCES["0332"]


def choose(doc):
    """One untagged triple closest to the desired two spacings, in file order."""
    from ctfiber.frames import binding

    uuid, scale = binding(doc)
    if uuid not in (SOURCE.uuid, None) or scale not in (1, None):
        raise ValueError("Unexpected scale or volume ID")
    if doc["version"] != 4 or doc["type"] != "vc3d_fiber":
        raise ValueError("Expected VC3D fiber version 4")
    controls = doc["control_points"]
    if len(controls) < 3:
        return None
    pos = np.array([c["position"] for c in controls], float)[:, ::-1] / 4.0
    if pos.shape != (len(controls), 3) or not np.isfinite(pos).all():
        raise ValueError("Unexpected controls")
    candidates = []
    for i in range(1, len(controls) - 1):
        seq = controls[i - 1 : i + 2]
        if any(c.get("tags") for c in seq) or any(
            (c.get("segment_to_next") or {}).get("tags") for c in seq[:2]
        ):
            continue
        trio = pos[i - 1 : i + 2]
        if np.any((trio < 0) | (trio > np.array(SOURCE.shape) - 1)):
            continue
        a, b = np.linalg.norm(np.diff(trio, axis=0), axis=1)
        if 12 <= a <= 64 and 16 <= b <= 64:
            candidates.append((abs(a - 24) + abs(b - 40), i))
    if not candidates:
        return None
    i = min(candidates)[1]
    return i, pos[i - 1 : i + 2]


def records(folder):
    plan = manifest()
    files = local_files(folder, SOURCE)
    out = []
    for key, row in plan["records"].items():
        if key not in files:
            raise ValueError(f"Missing {key}. Fetch the pinned external records first")
        data = files[key].read_bytes()
        check_digest(data, row["sha256"])
        candidate = choose(json.loads(data))
        if (candidate is not None) != row["used"]:
            raise ValueError("Inconsistent source selection")
        if candidate is not None:
            i, xyz = candidate
            out.append((key, i, xyz))
    if len(plan["records"]) != SOURCE.count:
        raise ValueError("Incomplete external collection")
    return LocalTiles(folder, SOURCE, plan["tiles"]), out


def download(folder):
    index = manifest()
    folder = Path(folder)
    names = local_files(folder, SOURCE)
    if not set(index["records"]).issubset(names):
        remote = directory_names(retrieve(DOWNLOAD + SOURCE.directory, 2 * 1024**2))
        names.update({k: folder / SOURCE.controls / v for k, v in remote.items() if k not in names})
    for key, row in index["records"].items():
        if key not in names:
            raise ValueError("A source record is no longer listed")
        path = names[key]
        cache_file(path, DOWNLOAD + SOURCE.directory + path.name, 8_000_000, row["sha256"])
    for j, (tile, digest) in enumerate(index["tiles"].items(), 1):
        path = tile_path(folder, SOURCE, tile)
        url = BUCKET + SOURCE.volume + tile[1:].replace("_", "/")
        cache_file(
            path, url, SIDE**3, digest, implicit=(tile if tile in index["implicit"] else None)
        )
        if j % 25 == 0 or j == len(index["tiles"]):
            print(j, len(index["tiles"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print("Check the source terms at https://dl.ash2txt.org/LICENSE.txt before downloading.")
    download(args.folder)
