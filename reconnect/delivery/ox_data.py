"""Acquire the reference fit frame, scoring inputs and source for PHerc0332.

Local/private use. The caller chooses whether to fetch third-party data.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time
from urllib.request import Request,urlopen

from .ox_checkpoint import ROOT,AUTHOR

PIN = {
    "anchors/anchors_held_records.json": (746746,
        "b57ca4a8a623c8a069c4a9ef77371ba1ba922cbab8245ff0f19c652d59634915"),
    "anchors/anchors_train_records.json": (4446932,
        "626893fe1cf4833b4decdaa4cd7b46e0d9439450f8f40a93a7c26f95832337f7"),
    "fr20/results/s1/satisfied_fitted.json": (47414382,
        "a9b3766b52d979146aea5760118d02f13704c5e0a54a053c019ff6b748d04c6f"),
    "fr20/results/s1/scores_trim.json": (141321,
        "ac1cca4d13ea1d7256c01e508ec7fd8fe62c54fc94d9d5ed0414452404973a80"),
    "fr20/results/s2/satisfied_fitted.json": (47414910,
        "38b2985431471ce034722e10443deeaecedb9c446a4a15e59716a4f345b3201f"),
    "fr20/results/s2/scores_trim.json": (141309,
        "caef09b0e4117bd16cc5589c284947a27b08aa6fd68209394abd42a641758847"),
    "eval/frozen_source_bundle.sha256": (25022,
        "618721ec05d7a551e8081f8aa46a222cb0e974d8b94042dc001f476b1980e947"),
    "eval/frozen_source_s1_f327248db2c1f694.tar.zst": (51518797,
        "976cb09f828bdcd7baae3cfd5bea10118fe7de76674ce3d2c6e83e8a1398e527"),
    "umbilicus/umbilicus.json": (13143,
        "c00ac929eb4760834412b76e41b121fcc58e509953aa17eb2acb0be3104f8978"),
}

BUNDLE = "eval/frozen_source_s1_f327248db2c1f694.tar.zst"
INDEX = "eval/frozen_source_bundle.sha256"
LINES = "slice_lines/PHerc0332_vcslices.volpkg.json/"
LINE_DIGEST = "f224c36c6d918530fc7a68de07ea5a511a7ed2e22a53a55c9d90a631ee11b079"
TABLE = "work/s1/holdout_eval_set.json"
TABLE_SHA = "dc5f4125fbffd89854ccc5126f3fc4185a6b77f07bed71d5605f347964d1535c"


def request(key,limit):
    for trial in range(5):
        try:
            req = Request(ROOT+key,headers={"User-Agent":AUTHOR,"Accept-Encoding":"identity"})
            with urlopen(req,timeout=80) as f:
                data = f.read(limit+1)
                if f.status!=200 or not data or len(data)>limit:
                    raise OSError("Unexpected HTTP response for "+key)
                return data
        except OSError:
            if trial==4:
                raise
            time.sleep(2**trial)


def location(folder,key):
    folder = Path(folder)
    p = folder/key
    if not p.resolve().is_relative_to(folder.resolve()) or p.is_symlink():
        raise ValueError("Unsafe cache path")
    return p


def store(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("xb") as f:
        f.write(data)


def read(folder,key,fetch=False):
    n,h = PIN[key]
    path = location(folder,key)
    new = fetch and not path.exists()
    data = request(key,n) if new else path.read_bytes()
    if len(data)!=n or sha256(data).hexdigest()!=h:
        raise ValueError("Unexpected file "+key)
    if new:
        store(path,data)
    return data


def table(folder):
    raw = read(folder,INDEX).decode("ascii")
    return {row.split()[1].removeprefix("./"):row.split()[0] for row in raw.splitlines()}


def selected(key):
    return key in (TABLE,"vesuvius/src/vc3d_fiber_format/__init__.py") or bool(re.fullmatch(r"(spiral-fitting|work|work/s1)/[A-Za-z0-9_]+[.]py",key))


def unpack(folder):
    import zstandard
    expected = table(folder)
    archive = io.BytesIO(read(folder,BUNDLE))
    seen = set()
    with zstandard.ZstdDecompressor().stream_reader(archive) as f,tarfile.open(fileobj=f,mode="r|") as src:
        for item in src:
            if item.isdir():
                continue
            key = item.name.removeprefix("./")
            if key in seen or key not in expected or not item.isfile() or not 0<=item.size<256*2**20:
                raise ValueError("Unexpected record in reference bundle")
            seen.add(key)
            h = sha256()
            with src.extractfile(item) as r:
                if selected(key):
                    data = r.read()
                    h.update(data)
                else:
                    while chunk:=r.read(2**20):
                        h.update(chunk)
            if h.hexdigest()!=expected[key]:
                raise ValueError("Unexpected member digest")
            if selected(key):
                path = location(folder,"frozen/"+key)
                if path.exists():
                    if path.read_bytes()!=data:
                        raise ValueError("Source conflict")
                else:
                    store(path,data)
    if seen!=set(expected):
        raise ValueError("Incomplete reference bundle")


def setup(folder):
    """Check installed Python files before exposing the isolated reference tree."""
    expected = table(folder)
    if expected.get(TABLE)!=TABLE_SHA:
        raise ValueError("Different patch catalog")
    for key,h in expected.items():
        if selected(key):
            path = location(folder,"frozen/"+key)
            if sha256(path.read_bytes()).hexdigest()!=h:
                raise ValueError("Unexpected reference source")
    base = Path(folder).resolve()/"frozen"
    roots = [base/name for name in ("spiral-fitting","work","work/s1")]
    for path in roots:
        for file in path.glob("*.py"):
            if not selected(file.relative_to(base).as_posix()) or file.relative_to(base).as_posix() not in expected:
                raise ValueError("Untracked reference module")
    os.environ["SPIRAL_ROOT"] = str(roots[0])
    os.environ["WORK_ROOT"] = str(roots[1])
    sys.path[:0] = list(map(str,roots))
    return roots


class Names(HTMLParser):
    def __init__(self):
        super().__init__()
        self.keys = set()

    def handle_starttag(self,tag,attrs):
        key = dict(attrs).get("href")
        if tag=="a" and key and re.fullmatch(r"[A-Za-z0-9_]+[.]json",key):
            self.keys.add(LINES+key)


def lines(folder,fetch=False):
    base = location(folder,LINES)
    if fetch:
        index = Names()
        index.feed(request(LINES,1024**2).decode("utf8"))
        keys = index.keys
    else:
        keys = {LINES+item.name for item in base.glob("*.json")}
    if len(keys)!=51:
        raise ValueError("Expected 51 reference lines")

    def one(key):
        path = location(folder,key)
        if not path.exists() and fetch:
            data = request(key,40*2**20)
            json.loads(data)
            store(path,data)
        return sha256(path.read_bytes()).hexdigest()

    with ThreadPoolExecutor(3) as pool:
        listing = dict(zip(sorted(keys),pool.map(one,sorted(keys)),strict=True))
    digest = sha256(json.dumps(listing,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()
    if digest!=LINE_DIGEST or len(list(base.glob("*.json")))!=51:
        raise ValueError("Different slice-line collection")
    return base


def prepare(folder,fetch=False,score=False):
    for key in sorted(PIN):
        if key.startswith(("umbilicus/","eval/")) or score:
            read(folder,key,fetch)
    if fetch:
        unpack(folder)
    setup(folder)
    if score:
        lines(folder,fetch)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache",type=Path)
    ap.add_argument("--fetch",action="store_true")
    ap.add_argument("--score",action="store_true")
    args = ap.parse_args()
    prepare(args.cache,args.fetch,args.score)
    print("Verified", "frame, source and scoring inputs" if args.score else "frame and source")
