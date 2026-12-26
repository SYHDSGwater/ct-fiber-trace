"""Keep the CT comparators away from crop borders during a restart.

The pilot exposed a confound in small tangent boxes. If any comparator gets
near a crop face, enlarge the input on that face and rerun **all** predictors.
Only observed geometry and predictions control the enlarged extent.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import time
import numpy as np
from gaps.directed import checked_loading,MANIFEST
from .p4follower import prepare
from .p4measure import save
from .restart_ct import endpoint_hash,predict
from .restart_store import Archive,blocks,parse_inputs

MARGIN = 84
METHODS = ("ct","directed","ungated")


def limits(result, point, shape):
    """Expand affected faces by at least 128 voxels, cap each axis at 633."""
    start = np.asarray(result["origin"])
    last = start+result["shape"]-1
    paths = np.concatenate([np.asarray(result[k]["path"]) for k in METHODS],0)
    low = np.maximum(0,np.floor(point).astype(int)-316)
    high = np.minimum(np.asarray(shape)-1,np.floor(point).astype(int)+316)
    near_low = (paths.min(0)-start<MARGIN)&(start>0)
    near_high = (last-paths.max(0)<MARGIN)&(last<np.asarray(shape)-1)
    if not (near_low.any() or near_high.any()):
        return
    lo = np.maximum(start-128*near_low,low)
    hi = np.minimum(last+128*near_high,high)
    if (hi<lo).any() or (hi-lo+1>640).any() or (np.array_equal(lo,start) and np.array_equal(hi,last)):
        raise ValueError("Cannot maintain CT margin")
    return lo,hi


def refill(cache, lo, hi):
    ids = list(blocks(lo,hi,128,cache.shape))
    def acquire(k):
        key = "-".join(map(str,k))
        if not (cache.folder/(key+".bin")).is_file():
            cache.read(k)
    if cache.fetch:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(acquire,ids))
    x = np.empty(tuple(hi-lo+1),np.uint8)
    for k in ids:
        start = np.asarray(k)*128
        a,b = np.maximum(start,lo),np.minimum(start+128,hi+1)
        def region(origin):
            return tuple(slice(i,j) for i,j in zip(a-origin,b-origin,strict=True))
        x[region(lo)] = cache.cached(k)[region(start)]
    return x


def case(src,row,network,device,first=None):
    if first is None:
        image,origin = src.image(row)
        first = predict(image,origin,row,network,device)
        del image
    if first["key"]!=endpoint_hash(row):
        raise ValueError("Mismatched pilot")
    ans = first
    for count in range(9):
        new = limits(ans,np.array(row["arm"][-1]),src.shape)
        if new is None:
            ans["expansions"] = count
            return ans
        image = refill(src,*new)
        ans = predict(image,new[0],row,network,device)
        del image
    raise ArithmeticError("Too many expansions")


def run(a):
    now = time.monotonic()
    with checked_loading(a.manifest):
        network = prepare(a.install,a.manifest,a.backend,1)
    if network[-1].confidence!=.7:
        raise ValueError("Unexpected operating point")
    src = Archive(a.cache,a.site,"ct",a.fetch)
    rows = parse_inputs(a.queries,src.shape)
    target = a.output
    target.mkdir(parents=True,exist_ok=True)
    tiles = {}
    if a.first:
        doc = json.loads((a.first/"complete.json").read_bytes())
        if (doc["queries"]!=sha256(a.queries.read_bytes()).hexdigest() or
                doc["backend"]!=a.backend or len(doc["outputs"])!=len(rows)):
            raise ValueError("Wrong previous run")
        tiles.update(doc["tiles"])
    for n,row in enumerate(rows):
        f = target/f"{n:04d}.json"
        if f.is_file():
            val = json.loads(f.read_bytes())
            if val["key"]!=endpoint_hash(row) or "expansions" not in val:
                raise RuntimeError("Stale file")
            tiles.update(val["tiles"])
            continue
        src.hashes.clear()
        src.cached.cache_clear()
        initial = None
        if a.first:
            raw = (a.first/f.name).read_bytes()
            if sha256(raw).hexdigest()!=doc["outputs"][f.name]:
                raise ValueError("Changed input")
            initial = json.loads(raw)
        val = case(src,row,network,a.backend,initial)
        if any(tiles.setdefault(k,v)!=v for k,v in src.hashes.items()):
            raise IOError("CT chunk changed between cases")
        val["tiles"] = src.hashes
        save(f,val)
        if n%10==0 or n+1==len(rows) or val["expansions"]:
            print("Case",n+1,len(rows),"expansions",val["expansions"],round(time.monotonic()-now,2),flush=True)
    outputs = {f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(target.glob("[0-9]*.json"))}
    if len(outputs)!=len(rows):
        raise ValueError("Bad result count")
    manifest = dict(queries=sha256(a.queries.read_bytes()).hexdigest(),
                    tiles=tiles,backend=a.backend,outputs=outputs)
    file = target/"complete.json"
    if not file.exists():
        save(file,manifest)
    if manifest!=json.loads(file.read_bytes()):
        raise ValueError("Changed outputs")
    print("Complete",len(rows),sha256(file.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site",choices=["paris","ox"])
    p.add_argument("queries",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--manifest",type=Path,default=MANIFEST)
    p.add_argument("--install",type=Path,default=Path("current"))
    p.add_argument("--backend",choices=["cuda","cpu"],default="cpu")
    p.add_argument("--first",type=Path,help="Optional initial restart_ct predictions")
    p.add_argument("--fetch",action="store_true")
    run(p.parse_args())
