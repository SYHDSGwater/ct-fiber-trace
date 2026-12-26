"""Obtain the pinned upstream follower and verify every imported source file.

Private installation only. Nothing here mirrors CT or third-party weights.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen,Request

PIN="728f25be9a086c530cfaed82836b3da0036dc1db"
HF="451182558cb3270cfc2ddf967acbd4f36b9b816b"
PREFIX="vesuvius/src/vesuvius/neural_tracing/tracers/"
MODELS={"last.pt":(36031803,"3268a0ac1807debdeaded05fa7bc90b82d3ca8102125247e5cba688a10a4811f"),
        "heading_model.pt":(2050702,"c10e21e62d05228bdadeda65334d5c9eede91d942b80ca9d318616eda7cbf35f")}
INSTALL=Path("current")
CODE=INSTALL/"src"
# Exclude unrelated trainers, scripts and tests. No setup code is executed.
SKIP=("/sheets/","/scripts/","/evaluation/","/legacy/","/tests/","/training/")


def fetch(url,maximum):
    for i in range(4):
        try:
            req=Request(url,headers={"User-Agent":"CTFiberTrace-Study/0.1"})
            with urlopen(req,timeout=50) as r:
                raw=r.read(maximum+1)
                if len(raw)>maximum:
                    raise ValueError("Excess response")
                return raw
        except Exception:
            if i==3:
                raise
            time.sleep(2**i)


def verify_model(name,download=False):
    size,digest=MODELS[name]
    path=INSTALL/name
    data=(path.read_bytes() if path.exists() else
          fetch(f"https://huggingface.co/scrollprize/fiber_single_small/resolve/{HF}/{name}",size)
          if download else None)
    if data is None or len(data)!=size or hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError(f"Check model {name}")
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    return path.resolve()


def source(entry,download=False):
    name,digest=entry
    if not name.startswith((PREFIX,"vesuvius/src/vesuvius/models/","vesuvius/src/vc3d_fiber_format/")) or not name.endswith(".py") or ".." in name or "\\" in name:
        raise ValueError(name)
    path=CODE/name.removeprefix("vesuvius/src/")
    if path.exists():
        data=path.read_bytes()
    elif download:
        data=fetch(f"https://raw.githubusercontent.com/ScrollPrize/villa/{PIN}/{name}",2**20)
    else:
        raise FileNotFoundError(path)
    # Git blob identity at the fixed upstream commit.
    if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=digest:
        raise ValueError(f"Upstream version mismatch for {name}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as out:
            out.write(data)
    return path


def prepare(manifest,download=False):
    index=json.loads(Path(manifest).read_text())
    if index["sha"]!=PIN:
        raise ValueError("Pinned commit expected")
    entries=[(key,digest) for key,digest in index["source"].items() if not any(
        x in key for x in SKIP)]
    if download:
        INSTALL.mkdir(exist_ok=True)
    for name in MODELS:
        verify_model(name,download)
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths=list(pool.map(lambda e:source(e,download),entries))
    if {p.resolve() for p in paths}!={p.resolve() for p in CODE.rglob("*.py")}:
        raise ValueError("Unexpected source file")
    sys.path.insert(0,str(CODE.resolve()))
    print("Villa",PIN,len(entries),"files and two checkpoints verified",flush=True)


if __name__=="__main__":
    prepare(sys.argv[1],True)
    print("Ready to run delivery.current probe",flush=True)
