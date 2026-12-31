"""Fetch fixed public examples by explicit request. No tokens, uploads or overwrites."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import hashlib
import json
import re
import tarfile
import time

from grid import folder_check

BENCHMARK = "windcheck-v0.3.2-topology-benchmark"
ARCHIVE = (
    "https://github.com/joe-carr-data/windcheck/releases/download/v0.3.2/" + BENCHMARK + ".tar.gz"
)
ARCHIVE_SHA = "83919df3cc67d095d3d8dce7b21dbaa6cf5d967d0010edcdc7fea530eedede6b"
BUCKET = "vesuvius-challenge-open-data"
ROOT = "https://" + BUCKET + ".s3.amazonaws.com/"
EXAMPLES = {
    "bridge": (
        "20250926051122-auto_grown_20250926051122829",
        "2a19f8988837fba2a9a4898208600d49bafbe011fafb0f7a203ab8776be788bf",
    ),
    "five": (
        "20251115002744-auto_grown_20251115002740308_4_flatboi",
        "ed4a0949d6ab477449a438e65b705825c8f4f9e9fc949c7fce0212ec2561fb94",
    ),
    "cost": (
        "20250925212701-auto_grown_20250925212701145",
        "ad5b2c1782a0b8c26a799858fee574f5aafe4cdf6308cda5e5cb56f7adfec25b",
    ),
    "four": (
        "20260612121456-w011_20260108140509268_merged_v4_flatboi_straightened_v4",
        "0823af109335cce098c9381654a31eaae05737568bccfc330e66e71171ac6f59",
    ),
    "paris": (
        "20260623171929-w128-129",
        "1346a7d35a33932cc46dc5c1e7f0d1ef9919aa39c3920b8a86b98b18218cc8f0",
    ),
    "limit": (
        "20251001060526-auto_grown_20251001060526760",
        "e818c3961e1cc783dcf21f981512e1137ca96f81487b5712ada9e02e8c12ddbc",
    ),
    "dense": (
        "20251217234605-w2_20251217234605189",
        "e0e19091a307b0b0c62f8ae1b80a3bb3502ce5129ec0caa6500cd19be3974b6e",
    ),
}
BOUNDS = {"limit": 2, "dense": 1}


def verified(url, digest, cap):
    """Read a bounded object and validate before creating a file."""
    import requests

    for i in range(4):
        try:
            with requests.get(
                url,
                timeout=(12, 90),
                stream=True,
                allow_redirects=True,
                headers={"User-Agent": "CT Fiber Trace / Vesuvius Challenge local example"},
            ) as r:
                if r.status_code != 200 or not r.url.startswith("https://"):
                    raise OSError(f"Could not read the published object. HTTP {r.status_code}")
                chunks = []
                count = 0
                for data in r.iter_content(1024 * 256):
                    count += len(data)
                    if count > cap:
                        raise ValueError("Download exceeds declared limit")
                    chunks.append(data)
                blob = b"".join(chunks)
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError("The published object no longer has the expected digest")
            return blob
        except (OSError, requests.RequestException):
            if i == 3:
                raise
            time.sleep(2.0**i)


def install(path, body):
    path = Path(path)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != body:
            raise ValueError(f"Conflicting file at {path}. Use a new empty cache.")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(body)


def fetch_to(path, url, digest, cap, fetch):
    if path.exists():
        if path.is_symlink() or path.stat().st_size > cap:
            raise ValueError("Untrusted cached file")
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != digest:
            raise ValueError("Cache content changed. Use a fresh cache.")
        return path
    if not fetch:
        raise FileNotFoundError(f"Missing {path.name}. Pass --fetch only if authorized.")
    install(path, verified(url, digest, cap))
    return path


def benchmark(root, fetch=False):
    return fetch_to(Path(root) / (BENCHMARK + ".tar.gz"), ARCHIVE, ARCHIVE_SHA, 14000000, fetch)


def records(archive, names):
    """Read only registered data members. Do not extract archive paths or run scripts."""
    wanted = {BENCHMARK + "/" + x: x for x in names}
    found = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            short = wanted[member.name]
            if short in found or not member.isfile() or not 0 < member.size <= 48 * 2**20:
                raise ValueError("Unexpected archive member")
            with tar.extractfile(member) as f:
                found[short] = f.read()
    if set(found) != set(names):
        raise ValueError("Missing benchmark data")
    return found


def get_case(cache, case, fetch=False):
    cache = Path(cache)
    sid, meta_hash = EXAMPLES[case]
    archive = benchmark(cache, fetch)
    prefix = "traces/" + sid + "/"
    first = ["provenance.json", "witness.json", "witness.npz", "fields.json", "masks.npz"]
    files = records(archive, ["locators.json", "index.json"] + [prefix + k for k in first])
    index = json.loads(files["index.json"])
    item = next(t for t in index["traces"] if t["segment"] == sid)
    if not item["scored"] or item["n_contacts"] <= 0:
        raise ValueError("Unexpected benchmark item")
    config = json.loads(files["locators.json"])["traces"][sid]["input"]
    up = config["upstream"]
    if up["bucket"] != BUCKET:
        raise ValueError("Unexpected bucket")
    rel = up["s3_prefix"]
    if (
        not re.fullmatch(
            r"PHerc[0-9a-zA-Z]+/segments/" + re.escape(sid) + r"/mesh/[a-zA-Z0-9._/-]+", rel
        )
        or ".." in rel
    ):
        raise ValueError("Unexpected archive path")
    entry = cache / "cases" / case
    trace = entry / "benchmark" / sid
    for k in first:
        data = files[prefix + k]
        if hashlib.sha256(data).hexdigest() != item["files"][k]["sha256"]:
            raise ValueError("Unexpected witness file")
        install(trace / k, data)
    src = entry / "surfaces" / sid
    requests = [(k + ".tif", config["hashes"][k]) for k in "xyz"] + [("meta.json", meta_hash)]

    def get(x):
        name, digest = x
        return fetch_to(src / name, ROOT + quote(rel) + "/" + name, digest, 20000000, fetch)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, requests))
    folder_check(src, trace / "provenance.json")
    return src, trace
