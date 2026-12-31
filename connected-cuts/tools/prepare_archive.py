"""Prepare local copies of licensed benchmark operands and log all omissions."""

from __future__ import annotations
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import re
import tarfile
import tempfile
from urllib.parse import quote

import numpy as np
import tifffile

from acquire import ROOT, BUCKET, BENCHMARK, benchmark, records, verified, install
from grid import folder_check

ORIGIN = "https://github.com/joe-carr-data/windcheck/releases/download/v0.1.0-beta/"
DIRECT = "windcheck-v0.1.0-beta-repaired-bases.tar.gz"
DIRECT_SHA = "416483d8461b6d8068d0199afe2de7f0484fcde5aa13cd28b2ee2be6bc33104c"


def get(p):
    return json.loads(p.read_bytes())


def asset(root, name, digest, fetch):
    if not re.fullmatch(r"windcheck-v0\.1\.0-beta-[a-z0-9-]+\.tar\.gz", name):
        raise ValueError("Unexpected source archive")
    f = root / name
    if not f.exists() and fetch:
        import requests, shutil

        with tempfile.TemporaryFile(dir=root) as body:
            with requests.get(ORIGIN + name, stream=True, timeout=(20, 150)) as r:
                if r.status_code != 200:
                    raise OSError(f"Download failed for {name}")
                for data in r.iter_content(512 * 1024):
                    body.write(data)
                    if body.tell() > 710000000:
                        raise ValueError("Unexpected archive size")
            body.seek(0)
            if hashlib.file_digest(body, "sha256").hexdigest() != digest:
                raise ValueError("Archive mismatch")
            body.seek(0)
            with f.open("xb") as target:
                shutil.copyfileobj(body, target)
    with f.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError("Wrong bytes for " + name)
    return f


def index(cache, source, fetch):
    packet = benchmark(source, fetch)
    info = records(packet, ["locators.json", "index.json"])
    loc = json.loads(info["locators.json"])["traces"]
    menu = json.loads(info["index.json"])
    if len(loc) != 274 or len(menu["traces"]) != 284:
        raise ValueError("Unexpected release")
    root = cache / BENCHMARK
    for key, body in info.items():
        install(root / key, body)
    by_id = {r["segment"]: r for r in menu["traces"] if r["scored"]}
    expected = {}
    for sid, k in by_id.items():
        if not re.fullmatch("[a-zA-Z0-9_-]+", sid):
            raise ValueError("Unexpected identifier")
        for name, ref in k["files"].items():
            if name not in (
                "witness.json",
                "witness.npz",
                "masks.npz",
                "provenance.json",
                "fields.json",
            ):
                raise ValueError("Unexpected trace field")
            expected["traces/" + sid + "/" + name] = ref
    for name, body in records(packet, list(expected)).items():
        if hashlib.sha256(body).hexdigest() != expected[name]["sha256"]:
            raise ValueError("Trace member mismatch")
        install(root / name, body)
    return loc


def meta(blob):
    obj = json.loads(blob)
    if not isinstance(obj, dict) or "scale" not in obj:
        raise ValueError("Missing source metadata")
    if len(obj["scale"]) != 2 or not np.isfinite(obj["scale"]).all() or min(obj["scale"]) <= 0:
        raise ValueError("Unexpected source scale")
    return blob


def get_original(cache, sid, entry, local, fetch):
    previous = "original_upstream" in entry["input"]
    sub = "pre-repair" if previous else "bench-inputs"
    target = cache / sub / sid
    up = entry["input"]["original_upstream" if previous else "upstream"]
    prefix = up["s3_prefix"]
    if (
        up["bucket"] != BUCKET
        or not re.fullmatch(r"PHerc[a-zA-Z0-9]+/segments/[-.a-zA-Z0-9_/]+", prefix)
        or ".." in prefix
    ):
        raise ValueError("Unexpected locator")
    pr = get(cache / BENCHMARK / "traces" / sid / "provenance.json")
    dig = pr["original"]["hashes"]

    def retrieve(name):
        import requests

        candidate = target / name
        if not candidate.exists() and local is not None:
            candidate = local / sub / sid / name
        if candidate.is_file():
            if candidate.stat().st_size > 65000000:
                raise ValueError("Unexpected plane size")
            blob = candidate.read_bytes()
        elif fetch:
            url = ROOT + quote(prefix) + "/" + name
            if name != "meta.json":
                blob = verified(url, dig[name[0]], 65000000)
            else:
                with requests.get(url, timeout=(15, 60), stream=True, allow_redirects=False) as r:
                    if r.status_code != 200:
                        raise OSError(f"HTTP {r.status_code} retrieving metadata")
                    blob = r.raw.read(1048577)
                    if len(blob) > 1048576:
                        raise ValueError("Oversized metadata")
        else:
            raise FileNotFoundError("Missing local surface")
        if name == "meta.json":
            return meta(blob)
        if hashlib.sha256(blob).hexdigest() != dig[name[0]]:
            raise ValueError("Changed upstream plane " + name)
        return blob

    names = ["x.tif", "y.tif", "z.tif", "meta.json"]
    material = [retrieve(k) for k in names]
    for k, b in zip(names, material):
        install(target / k, b)


def packed(cache, archive, ids, loc):
    expected = {}
    for sid in ids:
        source = loc[sid]["input"]["original_upstream"]["s3_prefix"].split("/")[0]
        scan = {"PHercParis4": "Scroll1", "PHerc0172": "Scroll5"}.get(source, source)
        for file in ("x.tif", "y.tif", "z.tif", "meta.json"):
            key = f"windcheck-v0.1.0-beta-repaired-bases/{scan}/{sid}/{sid}.tifxyz/{file}"
            expected[key] = (sid, file)
    with tarfile.open(archive, "r|gz") as pack:
        for t in pack:
            if t.name not in expected:
                continue
            if not t.isfile() or t.size > 65000000:
                raise ValueError("Bad repaired base")
            sid, file = expected.pop(t.name)
            with pack.extractfile(t) as f:
                body = f.read()
            if file == "meta.json":
                meta(body)
            elif hashlib.sha256(body).hexdigest() != loc[sid]["input"]["hashes"][file[0]]:
                raise ValueError("Repaired plane identity failed")
            install(cache / "bench-inputs" / sid / file, body)
    if expected:
        raise ValueError("Missing packaged surfaces")


def journals(cache, archive, ids, loc):
    """Load hash-bound, published operands for reconstruction only."""
    root = cache / "recovery"
    expected = {}
    for sid in ids:
        for k in "xyz":
            expected[loc[sid]["reference"]["member"] + "/" + k + ".tif"] = (sid, k)
    with tarfile.open(archive, "r|gz") as pack:
        for t in pack:
            if not t.isfile():
                continue
            cert = Path(t.name).name.removesuffix("_multi_certificate.json")
            if t.name in expected:
                sid, k = expected.pop(t.name)
                if t.size > 65000000:
                    raise ValueError("Unexpected reference size")
                with pack.extractfile(t) as f:
                    body = f.read()
                if hashlib.sha256(body).hexdigest() != loc[sid]["reference"]["hashes"][k]:
                    raise ValueError("Reference mismatch")
                install(root / sid / (k + ".tif"), body)
            elif t.name.endswith("_multi_certificate.json") and cert in ids:
                if t.size > 200000000:
                    raise ValueError("Oversized journal")
                with pack.extractfile(t) as f:
                    install(root / cert / "journal.json", f.read())
    if expected:
        raise ValueError("Reference bytes unavailable")


def verify(cache, sid):
    surface = cache / "bench-inputs" / sid
    if not surface.exists():
        raise FileNotFoundError(surface)
    folder_check(surface, cache / BENCHMARK / "traces" / sid / "provenance.json")
    meta((surface / "meta.json").read_bytes())


def run(
    cache,
    archives=None,
    source=None,
    engine=None,
    fetch=False,
    case=None,
    report="reconstruction.json",
):
    """Scored originals need no external code. Provide the pinned engine for replay."""
    cache = Path(cache)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+\.json", report):
        raise ValueError("Use a new report basename")
    log = cache / report
    if log.exists():
        raise FileExistsError("Choose an unused report filename")
    cache.mkdir(exist_ok=True, parents=True)
    source = Path(source) if source is not None else None
    archives = Path(archives) if archives is not None else cache / "archives"
    if fetch:
        archives.mkdir(exist_ok=True, parents=True)
    loc = index(cache, archives, fetch)
    if case is not None:
        if not case or not set(case) <= set(loc):
            raise ValueError("Unknown segment")
        keys = sorted(set(case))
    else:
        keys = sorted(loc)
    if engine is not None:
        from replay_bases import bind_engine, replay

        bind_engine(engine)
    tasks = []
    groups = defaultdict(list)
    result = {}
    for sid in keys:
        data = loc[sid]
        try:
            verify(cache, sid)
        except FileNotFoundError:
            pass
        else:
            result[sid] = "matched cache"
            continue
        if "upstream" in data["input"]:
            tasks.append(sid)
        elif data["reference"].get("identical_to_input"):
            groups[DIRECT].append(sid)
        elif engine is None:
            result[sid] = "requires replay engine"
        else:
            tasks.append(sid)
            groups[data["reference"]["asset"]].append(sid)

    def recover(sid):
        try:
            get_original(cache, sid, loc[sid], source, fetch)
            if "upstream" in loc[sid]["input"]:
                verify(cache, sid)
                return sid, "matched original"
            return sid, "ready"
        except Exception as e:
            return sid, "unavailable " + type(e).__name__ + " " + str(e)[:90]

    with ThreadPoolExecutor(3) as pool:
        for i, (sid, status) in enumerate(pool.map(recover, tasks)):
            result[sid] = status
            if (i + 1) % 20 == 0:
                print(i + 1, "original grids checked", flush=True)
    for pack, ids in groups.items():
        if pack == DIRECT:
            f = asset(archives, DIRECT, DIRECT_SHA, fetch)
            packed(cache, f, ids, loc)
            for sid in ids:
                verify(cache, sid)
                result[sid] = "matched packaged"
            continue
        ids = [sid for sid in ids if result[sid] == "ready"]
        if not ids:
            continue
        f = asset(archives, pack, loc[ids[0]]["reference"]["archive_sha256"], fetch)
        journals(cache, f, ids, loc)
        for sid in ids:
            try:
                body = cache / "recovery" / sid
                cert = get(body / "journal.json")
                if cert["segment"] != sid:
                    raise ValueError("Wrong journal")
                ref = np.stack([tifffile.imread(body / (k + ".tif")) for k in "xyz"], axis=2)
                replay(cache, cert, loc[sid], ref)
                verify(cache, sid)
                result[sid] = "matched replay"
            except Exception as e:
                result[sid] = "unavailable " + type(e).__name__ + " " + str(e)[:90]
        print(pack, dict(Counter(result[x] for x in ids)), flush=True)
    success = [k for k, v in result.items() if v.startswith("matched ")]
    for k in success:
        verify(cache, k)
    with log.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False, sort_keys=True)
    print(len(success), "verified inputs out of", len(keys))
    if len(success) != len(keys):
        print("Review missing cases in", log)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--archives", type=Path, help="Local directory of upstream release assets")
    parser.add_argument("--source", type=Path, help="Optional existing verified benchmark mirrors")
    parser.add_argument(
        "--engine",
        type=Path,
        help="Windcheck v0.3.2 src/windcheck. Imports the verified engine for reconstruction only.",
    )
    parser.add_argument(
        "--case", action="append", help="Optional exact segment ID. Repeat for a short replay."
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Allow authorized upstream downloads. Several GB."
    )
    parser.add_argument("--report", default="reconstruction.json")
    run(**vars(parser.parse_args()))
