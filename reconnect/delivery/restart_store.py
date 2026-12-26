"""Read the two named L2 scans and the published compact Lasagna predictions.

Private evaluation utility. Use an empty local cache on the first run.
No request is made for a missing file unless --fetch has been requested.
Coordinates consumed below are L2 voxels in ZYX order.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlencode
from xml.etree import ElementTree

import numpy as np
from bench.controls import BUCKET,SOURCE
from ctfiber.geometry import unit
from .p4window import SHAPE,VOLUME

SITES = dict(
    paris=(SHAPE,VOLUME,
        "PHercParis4/representations/predictions/fibers/20260411134726-fibers-20261018133330-L1/"
        "PHercParis4-20260411134726-las-sd1-6e637e83.zarr/"),
    ox=(SOURCE.shape,SOURCE.volume,
        "PHerc0332/representations/predictions/fibers/20251211183505-fibers-20261018133330-L1/"
        "PHerc0332-20251211183505-las-sd1-69306a46.zarr/"))
CHANNELS = ["presence","nx","ny","width","sheet_nx","sheet_ny"]
LOCAL = threading.local()


def get(key, max_size):
    import requests
    if not hasattr(LOCAL,"http"):
        LOCAL.http = requests.Session()
        LOCAL.http.headers["User-Agent"] = "CTFiberTrace-Study/0.1 (public data)"
    for attempt in range(5):
        try:
            with LOCAL.http.get(BUCKET+key,allow_redirects=False,stream=True,timeout=(12,50)) as r:
                if r.status_code==404:
                    return
                if r.status_code!=200:
                    raise IOError(f"Unexpected HTTP status {r.status_code}")
                data = r.raw.read(max_size+1)
                if len(data)>max_size or not data or int(r.headers.get("Content-Length",len(data)))!=len(data):
                    raise IOError("Invalid response size")
                return data
        except (requests.RequestException,OSError) as failure:
            if attempt==4:
                raise IOError("Failed to read public data") from failure
            time.sleep(1.6**attempt)


def missing(key):
    """Require a complete, consistent listing before assigning an absent chunk."""
    prefix = key.rsplit("/",1)[0]+"/"
    query = urlencode({"list-type":"2","prefix":prefix,"max-keys":512})
    data = get("?"+query,2**20)
    if not data:
        raise IOError("Missing listing")
    r = ElementTree.fromstring(data)
    keys = {k.text for k in r.iterfind(".//{*}Key")}
    if (r.findtext("{*}Prefix")!=prefix or r.findtext("{*}IsTruncated")!="false"
            or int(r.findtext("{*}KeyCount"))!=len(keys) or key in keys):
        raise IOError("Missing published chunk or incomplete listing")


def parse_inputs(file, shape):
    docs = json.loads(Path(file).read_bytes())
    if not isinstance(docs,list) or not docs:
        raise ValueError("Expected nonempty list of cases")
    for row in docs:
        if set(row)!={"family","arm"} or row["family"] not in ("H","V"):
            raise ValueError("Supply only history and family")
        arm = np.array(row["arm"],float)
        if (arm.shape!=(9,3) or not np.isfinite(arm).all()
                or (arm<0.).any() or (arm>np.asarray(shape)-1).any()
                or not 1. <= np.linalg.norm(arm[3]-arm[-1]) <= 24.01):
            raise ValueError("Invalid history")
    return docs


def blocks(lo, hi, size, shape):
    lo = np.maximum(np.floor(lo).astype(int),0)
    hi = np.minimum(np.ceil(hi).astype(int),np.asarray(shape)-1)
    return product(*(range(a//size,b//size+1) for a,b in zip(lo,hi,strict=True)))


def box(row):
    """A fixed budget based only on the terminal and the observed secant."""
    arm = np.array(row["arm"])
    p = arm[-1]
    aim = p+224.*unit(p-arm[3])
    return np.minimum(p,aim)-92.,np.maximum(p,aim)+92.


def corridor(row, radius):
    p = np.asarray(row["arm"])[-1]
    h = unit(p-row["arm"][3])
    for s in np.arange(-32,232,16):
        a,b = p+h*s,p+h*(s+16.)
        yield np.minimum(a,b)-radius,np.maximum(a,b)+radius


class Archive:
    def __init__(self,folder,site,kind,fetch=False):
        if site not in SITES or kind not in ("ct","field"):
            raise ValueError("Unknown compact volume")
        self.folder = Path(folder)/site/kind
        self.fetch = fetch
        if fetch:
            self.folder.mkdir(exist_ok=True,parents=True)
        self.site = site
        self.kind = kind
        self.shape,ct,field = SITES[site]
        self.size = size = 128 if kind=="ct" else 64
        self.prefix = ct if kind=="ct" else field+"sd2/2/"
        self.key = self.prefix if kind=="ct" else self.prefix+"0/"
        self.hashes = {}
        self.codec = None
        self.lock = threading.Lock()
        self.locks = [threading.Lock() for _ in range(97)]
        if kind=="field":
            from vc_delta3d import Delta3D
            self.codec = Delta3D(channel_axis="first",quant=1)
            meta = self.header(field+".zattrs","field.json")["lasagna"]
            sd = meta["groups"]["sd2"]
            if (meta["version"]!=3 or meta["validity_channel"]!="chunks" or
                    meta["source_to_base"]!=1 or sd["scaledown"]!=2 or sd["channels"]!=CHANNELS or
                    sd["zarr"]!="sd2/2" or meta["width_encoding"]!="uint8-base-voxels" or
                    tuple((n+3)//4 for n in meta["base_shape_zyx"])!=tuple(self.shape)):
                raise ValueError("Unexpected Lasagna coordinate system")
        head = self.header(self.prefix+".zarray","array.json")
        dims = [] if kind=="ct" else [6]
        compression = None if kind=="ct" else dict(id="vc-delta3d",channel_axis="first",quant=1)
        if head!=dict(shape=dims+list(self.shape),chunks=dims+[size]*3,dtype="|u1",
                       fill_value=0,filters=None,order="C",dimension_separator="/",
                       compressor=compression,zarr_format=2):
            raise ValueError("Unexpected chunk metadata")
        self.cached = lru_cache(20 if kind=="field" else 10)(self._array)

    def header(self,key,name):
        path = self.folder/name
        if self.fetch and not path.exists():
            raw = get(key,65536)
            if not raw:
                raise IOError("Missing metadata")
            with path.open("xb") as f:
                f.write(raw)
        return json.loads(path.read_bytes())

    def read(self,index):
        if any(i<0 or i*self.size>=s for i,s in zip(index,self.shape,strict=True)):
            raise ValueError("Outside array extent")
        index = tuple(map(int,index))
        name = "-".join(map(str,index))
        file = self.folder/(name+".bin")
        with self.locks[hash(index)%len(self.locks)]:
            if self.fetch and not file.exists():
                key = self.key+"/".join(map(str,index))
                data = get(key,4*2**20)
                if data is None:
                    missing(key)
                    data = b""
                if self.kind=="ct" and data and len(data)!=128**3:
                    raise IOError("Invalid CT chunk")
                with file.open("xb") as f:
                    f.write(data)
            data = file.read_bytes()
        sig = sha256(data).hexdigest()
        with self.lock:
            if self.hashes.setdefault(name,sig)!=sig:
                raise IOError("Chunk changed during use")
        return data

    def _array(self,index):
        data = self.read(index)
        if self.kind=="ct":
            return np.frombuffer(data or bytes(128**3),np.uint8).reshape((128,)*3)
        if not data:
            return None
        return np.frombuffer(self.codec.decode(data),np.uint8).reshape((6,64,64,64))

    def image(self,row):
        if self.kind!="ct":
            raise ValueError("Expected CT")
        lo,hi = box(row)
        ids = list(blocks(lo,hi,128,self.shape))
        origin = np.min(ids,axis=0)*128
        end = np.minimum((np.max(ids,axis=0)+1)*128,self.shape)
        out = np.empty(tuple(end-origin),np.uint8)
        for t in ids:
            start = np.array(t)*128
            size = np.minimum(end-start,128)
            sl = tuple(slice(k,k+n) for k,n in zip(start-origin,size,strict=True))
            out[sl] = self.cached(t)[tuple(slice(0,n) for n in size)]
        return out,origin


def prefetch(cache,rows,workers,width=28.):
    if not 1<=workers<=8:
        raise ValueError("Use 1-8 download workers")
    if cache.kind=="ct":
        regions = (box(q) for q in rows)
    else:
        regions = (r for q in rows for r in corridor(q,width))
    tasks = sorted({k for lo,hi in regions for k in blocks(lo,hi,cache.size,cache.shape)})
    print(cache.kind,len(tasks),"tiles",len(rows),"arms",flush=True)
    t = time.monotonic()
    def one(idx):
        return len(cache.read(idx))
    total = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n,size in enumerate(pool.map(one,tasks),1):
            total += size
            if n%100==0 or n in (1,len(tasks)):
                print(n,len(tasks),total//2**20,"MiB",round(time.monotonic()-t,2),"s",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("site",choices=SITES)
    ap.add_argument("kind",choices=["ct","field"])
    ap.add_argument("queries",type=Path)
    ap.add_argument("cache",type=Path)
    ap.add_argument("--fetch",action="store_true")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--width",type=float,default=28.)
    a = ap.parse_args()
    cache = Archive(a.cache,a.site,a.kind,a.fetch)
    prefetch(cache,parse_inputs(a.queries,cache.shape),a.workers,a.width)
