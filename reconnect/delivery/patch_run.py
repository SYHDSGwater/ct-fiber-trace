"""Decode private surface observations. No reference meshes or labels required."""
from __future__ import annotations
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from gaps.patch_grid import Tile,SIDE,CHANNELS,origin_of,query
from . import winding_source,surface_source
from .guarded_ct import refill
from .mesh_split import tiles as allowed
from .p4measure import save
from .restart_predict import tag
from .restart_store import Archive,parse_inputs,blocks,SITES


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def configuration(queries,site="paris",backend="cuda"):
    return dict(version=1,queries=digest(queries),site=site,backend=backend,
                surface=surface_source.SOURCES,model=winding_source.SHA,
                reference=winding_source.HASH,channels=list(CHANNELS))


def write(path,tile,meta):
    blob = json.dumps(meta,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf8")
    with path.open("xb") as f:
        np.savez_compressed(f,meta=np.frombuffer(blob,np.uint8),**tile.arrays())


def read(path,run,q):
    with np.load(path,allow_pickle=False) as v:
        meta = json.loads(v["meta"].tobytes())
        if meta["run"]!=run or meta["key"]!=tag(q):
            raise ValueError("Unbound decoder run")
        tile = Tile.from_arrays(v)
    site = run["site"]
    shape = SITES[site][0]
    origin = origin_of(q["arm"],shape)
    expect = {"-".join(map(str,k)) for k in blocks(origin,origin+SIDE-1,128,shape)}
    if set(meta["tiles"])!=expect or not np.array_equal(meta["origin"],origin):
        raise ValueError("Incorrect CT footprint")
    if site=="paris" and not expect<={"-".join(map(str,k)) for k in allowed(q)}:
        raise ValueError("Crossed the spatial reservation")
    if np.linalg.norm(tile.seed+origin-q["arm"][-1])>1.e-6:
        raise ValueError("Misplaced prediction")
    return tile,meta


def ingest(ledger,doc):
    for key,sig in doc["tiles"].items():
        if ledger.setdefault(key,sig)!=sig:
            raise ValueError("Incompatible CT releases")


def run(a):
    source = Archive(a.cache,a.site,"ct",a.fetch)
    qs = parse_inputs(a.queries,source.shape)
    if a.through is not None and not 0<a.through<len(qs):
        raise ValueError("Invalid partial run")
    settings = configuration(a.queries,a.site,a.backend)
    a.output.mkdir(parents=True,exist_ok=True)
    model = surface_source.load(a.install,a.backend)
    start = time.monotonic()
    ledger,entries = {},{}
    points = 0
    for i,q in enumerate(qs[:a.through]):
        target = a.output/f"{i:04d}.npz"
        if not target.is_file():
            source.hashes.clear()
            source.cached.cache_clear()
            origin = origin_of(q["arm"],source.shape)
            image = refill(source,origin,origin+SIDE-1)
            tile = query(model,image,np.asarray(q["arm"])-origin,a.backend)
            del image
            meta = dict(run=settings,key=tag(q),origin=origin.tolist(),tiles=dict(source.hashes))
            write(target,tile,meta)
        tile,meta = read(target,settings,q)
        ingest(ledger,meta)
        entries[target.name] = digest(target)
        points += int(tile.common.sum())
        if i<4 or (i+1)%20==0 or i+1==len(qs):
            print("Grid",i+1,len(qs),points,len(ledger),round(time.monotonic()-start,2),flush=True)
    if a.through is not None:
        print("Partial",len(entries),flush=True)
        return
    ready = a.output/"complete.json"
    doc = dict(settings=settings,tiles=ledger,outputs=entries,vertices=points)
    if ready.exists():
        if json.loads(ready.read_bytes())!=doc:
            raise ValueError("Unexpected grid ledger")
    else:
        save(ready,doc)
    print("Complete",len(entries),points,digest(ready),flush=True)


def bank(root,count=None):
    """Verify image ledgers against those of the independent continuation study."""
    home = root/"grids"
    path = root/"queries.json"
    qs = parse_inputs(path,SITES["paris"][0])
    settings = configuration(path)
    if count is not None and (root.name!="dev" or not 0<count<=len(qs)):
        raise ValueError("Partial inspection only in development")
    outputs,ledger = {},{}
    if count is None:
        doc = json.loads((home/"complete.json").read_bytes())
        if len(doc["outputs"])!=len(qs) or doc["settings"]!=settings:
            raise ValueError("Incorrect decoder population")
    else:
        doc = None
    data = []
    points = 0
    for i,q in enumerate(qs[:count]):
        f = home/f"{i:04d}.npz"
        sig = digest(f)
        if doc is not None and doc["outputs"].get(f.name)!=sig:
            raise ValueError("Changed measurement")
        tile,info = read(f,settings,q)
        ingest(ledger,info)
        outputs[f.name] = sig
        data.append((q,tile,np.asarray(info["origin"])))
        points += int(tile.common.sum())
    if doc is not None:
        if (ledger!=doc["tiles"] or outputs!=doc["outputs"] or points!=doc["vertices"]
                or set(outputs)!={f.name for f in home.glob("*.npz")}):
            raise ValueError("Inconsistent grid inventory")
        for name in ("probes","joint"):
            proof = json.loads((root/name/"complete.json").read_bytes())
            if proof["queries"]!=settings["queries"] or proof["site"]!=settings["site"]:
                raise ValueError("Different study")
            if any(proof["tiles"].get(k,v)!=v for k,v in ledger.items()):
                raise ValueError("Changed overlapping CT chunk")
    return data


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("site",choices=("paris","ox"))
    for arg in ("queries","cache","output"):
        p.add_argument(arg,type=Path)
    p.add_argument("--install",type=Path,default=winding_source.VOLUME)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--backend",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--through",type=int)
    run(p.parse_args())
