"""Small read-only CT views for named example surfaces. No listing, login or upload."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import struct
import threading
import time
import numpy as np

S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
DL = "https://dl.ash2txt.org/full-scrolls/"
LOCAL = threading.local()


@dataclass(frozen=True)
class Scan:
    alias: str
    stamp: str
    pitch: float
    shape: tuple
    url: str
    dtype: str = "|u1"
    blosc: bool = False


PAPYRUS = Scan(
    "PHerc0814",
    "20250804134230",
    9.362,
    (19390, 5784, 5784),
    S3 + "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0/",
)
FIVE = Scan(
    "PHerc0172",
    "20241024131839",
    7.91,
    (20820, 6700, 9100),
    S3 + "PHerc0172/volumes/20241024131839-7.910um-53keV-masked.zarr/0/",
)
PARIS = Scan(
    "PHercParis4",
    "20230205180739",
    7.91,
    (14376, 7888, 8096),
    DL + "Scroll1/PHercParis4.volpkg/volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr/0/",
    "|u1",
    True,
)
FOUR = Scan(
    "PHerc1667",
    "20231117161658",
    7.91,
    (11174, 3340, 3440),
    DL + "Scroll4/PHerc1667.volpkg/volumes_zarr/20231117161658.zarr/0/",
    "<u2",
)

SCANS = {"bridge": PAPYRUS, "cost": PAPYRUS, "five": FIVE, "paris": PARIS, "four": FOUR}


def download(url, cap):
    import requests

    if not hasattr(LOCAL, "session"):
        client = LOCAL.session = requests.Session()
        client.headers["User-Agent"] = "CT Fiber Trace local comparison / Vesuvius Challenge"
    for i in range(4):
        try:
            with LOCAL.session.get(url, stream=True, timeout=(15, 45), allow_redirects=False) as r:
                if r.status_code != 200:
                    raise OSError(f"HTTP {r.status_code} for registered scan tile")
                blob = r.raw.read(cap + 1)
                if not 0 < len(blob) <= cap:
                    raise OSError("Unexpected object size")
                return blob
        except (OSError, requests.RequestException):
            if i == 3:
                raise
            time.sleep(1.5**i)


def validate(scan, meta):
    codec = (
        {"blocksize": 0, "clevel": 3, "cname": "zstd", "id": "blosc", "shuffle": 0}
        if scan.blosc
        else None
    )
    want = dict(
        shape=list(scan.shape),
        chunks=[128] * 3,
        compressor=codec,
        dimension_separator="/",
        dtype=scan.dtype,
        filters=None,
        order="C",
        fill_value=0,
        zarr_format=2,
    )
    if meta != want:
        raise ValueError("Unrecognized Zarr level. No CT read.")


def check_tile(scan, raw):
    dtype = np.dtype(scan.dtype)
    n = 128**3 * dtype.itemsize
    if scan.blosc:
        if (
            len(raw) < 16
            or struct.unpack_from("<I", raw, 4)[0] != n
            or struct.unpack_from("<I", raw, 12)[0] != len(raw)
        ):
            raise ValueError("Wrong compressed chunk shape")
        import imagecodecs

        raw = imagecodecs.blosc_decode(raw, out=n)
    if len(raw) != n:
        raise ValueError("Unexpected CT bytes")
    return np.frombuffer(raw, dtype=dtype).reshape(128, 128, 128)


class Tiles:
    def __init__(self, scan, root, fetch=False):
        if scan not in SCANS.values():
            raise ValueError("Only predefined data sources are available")
        self.scan = scan
        self.root = Path(root) / scan.stamp
        self.fetch = fetch
        self.sizes = {}
        self.digests = {}
        self.pages = {}
        if fetch:
            self.root.mkdir(parents=True, exist_ok=True)
        p = self.root / "level.json"
        if fetch and not p.exists():
            blob = download(scan.url + ".zarray", 16384)
            validate(scan, json.loads(blob))
            with p.open("xb") as f:
                f.write(blob)
        validate(scan, json.loads(p.read_bytes()))
        self.index_shape = tuple((int(k) + 127) // 128 for k in scan.shape)

    def _page(self, key):
        if any(i < 0 or i >= n for i, n in zip(key, self.index_shape)):
            raise IndexError("No CT at that location")
        tag = "-".join(map(str, key))
        path = self.root / (tag + ".bin")
        new = self.fetch and not path.exists()
        blob = (
            download(self.scan.url + "/".join(map(str, key)), 128**3 * 2 + 16384)
            if new
            else path.read_bytes()
        )
        page = check_tile(self.scan, blob)
        if new:
            with path.open("xb") as f:
                f.write(blob)
        return key, page, hashlib.sha256(blob).hexdigest(), len(blob)

    def locate(self, points):
        points = np.asarray(points)[:, ::-1]
        return (
            np.isfinite(points).all(1)
            & (points >= 0).all(1)
            & (points < np.array(self.scan.shape) - 1).all(1)
        )

    def groups(self, points):
        t = np.floor(points[:, ::-1]).astype(np.int64)
        bins = set()
        for d in np.ndindex(2, 2, 2):
            idx = np.ravel_multi_index(((t + d) // 128).T, self.index_shape)
            bins.update(map(int, np.unique(idx)))
        return {tuple(map(int, np.unravel_index(x, self.index_shape))) for x in bins}

    def preload(self, pages, cap=280):
        keys = set()
        for pts in pages:
            keys.update(self.groups(pts[self.locate(pts)]))
        keys = sorted(keys.difference(self.pages))
        if len(keys) > cap:
            raise ValueError("Review window exceeds the stated tile budget")
        print(f"Checking {len(keys)} CT chunks on {self.scan.alias}", flush=True)
        with ThreadPoolExecutor(4) as pool:
            for k, arr, h, n in pool.map(self._page, keys):
                self.pages[k] = arr
                tag = "/".join(map(str, k))
                self.digests[tag] = h
                self.sizes[tag] = n

    def sample(self, pts):
        good = self.locate(pts)
        x = np.asarray(pts[good, ::-1], np.float64)
        origin = np.floor(x).astype(np.int64)
        frac = x - origin
        out = np.zeros(len(x), np.float64)
        for direction in np.ndindex(2, 2, 2):
            p = origin + direction
            flat = np.ravel_multi_index((p // 128).T, self.index_shape)
            order = np.argsort(flat, kind="stable")
            ids, starts = np.unique(flat[order], return_index=True)
            w = np.prod(np.where(np.array(direction), frac, 1 - frac), axis=1)
            for i, a, b in zip(ids, starts, np.r_[starts[1:], len(x)]):
                key = tuple(map(int, np.unravel_index(i, self.index_shape)))
                which = order[a:b]
                out[which] += w[which] * self.pages[key][tuple((p[which] % 128).T)]
        result = np.full(len(pts), np.nan)
        result[good] = out
        return result
