"""Verified native chunks for the Paris study. A 404 alone is never taken as air."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from urllib.parse import urlencode
from xml.etree import ElementTree
import time
import numpy as np

from .p4window import VOLUME,SHAPE
from .paris import OUT,AGENT
from bench.controls import BUCKET,tile_key

TILES=OUT/"tiles"
SPEC=dict(shape=list(SHAPE),chunks=[128]*3,dtype="|u1",fill_value=0,order="C",
          filters=None,dimension_separator="/",compressor=None,zarr_format=2)


def get(url,n):
    with urlopen(Request(url,headers={"User-Agent":AGENT}),timeout=60) as r:
        if not r.geturl().startswith(BUCKET) or r.status!=200:
            raise IOError("Bad response")
        data=r.read(n+1)
        if len(data)>n:
            raise IOError("Unexpected response size")
        return data


def implicit(idx):
    z,y,x=idx
    prefix=VOLUME+f"{z}/{y}/"
    query=urlencode({"list-type":"2","prefix":prefix,"max-keys":128})
    doc=ElementTree.fromstring(get(BUCKET+"?"+query,262144))
    keys={v.text for v in doc.iterfind(".//{*}Key")}
    if (doc.findtext("{*}Prefix")!=prefix or doc.findtext("{*}IsTruncated")!="false" or
        len(keys)!=int(doc.findtext("{*}KeyCount")) or prefix+str(x) in keys):
        raise IOError("Incomplete listing or missing published chunk")
    return bytes(128**3)


def download(idx):
    key=tile_key(idx)
    file=TILES/key
    if file.is_file():
        raw=file.read_bytes()
    else:
        url=BUCKET+VOLUME+"/".join(map(str,idx))
        for attempt in range(6):
            try:
                try:
                    raw=get(url,128**3)
                except HTTPError as exc:
                    if exc.code!=404:
                        raise
                    raw=implicit(idx)
                if len(raw)!=128**3:
                    raise IOError("Incomplete chunk")
                break
            except (OSError,ValueError) as exc:
                if attempt>=5:
                    raise
                time.sleep(2**attempt)
        with file.open("xb") as f:
            f.write(raw)
    if len(raw)!=128**3:
        raise IOError("Incomplete cache for "+key)
    return key,sha256(raw).hexdigest()


def indices(row):
    lo,hi=row["start"],row["stop"]
    if not all(0<=a<b<=(c+127)//128 and b-a<=5 for a,b,c in zip(lo,hi,SHAPE,strict=True)):
        raise ValueError("Use a small box inside the level-2 scan")
    return product(*(range(i,j) for i,j in zip(lo,hi)))


def download_plan(plan,workers=4):
    start=time.monotonic()
    rows=json.loads(plan.read_bytes())
    dest=plan.with_suffix(".sha256.json")
    TILES.mkdir(exist_ok=True,parents=True)
    ids=sorted({k for r in rows for k in indices(r)})
    size=sum(not (TILES/tile_key(idx)).is_file() for idx in ids)*128**3
    import shutil
    print(plan,"tiles",len(ids),"new MiB",size//2**20,flush=True)
    if shutil.disk_usage(TILES).free<size+8*2**30:
        raise RuntimeError("Insufficient disk space")
    if json.loads(get(BUCKET+VOLUME+".zarray",65536))!=SPEC:
        raise ValueError("Unexpected Zarr metadata")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        hashes={}
        for i,(name,sig) in enumerate(pool.map(download,ids),1):
            hashes[name]=sig
            if i%100==0 or i==len(ids) or i==1:
                print(i,len(ids),round(time.monotonic()-start,2),flush=True)
    if not dest.exists():
        with dest.open("x") as f:
            json.dump(hashes,f,separators=(",",":"),sort_keys=True)
    if json.loads(dest.read_bytes())!=hashes:
        raise RuntimeError("Image cache content changed")
    print("digests",sha256(dest.read_bytes()).hexdigest(),flush=True)


def read(row,hashes):
    origin=np.asarray(row["start"])*128
    shape=(np.asarray(row["stop"])-row["start"])*128
    img=np.empty(tuple(shape),dtype=np.uint8)
    for idx in indices(row):
        key=tile_key(idx)
        raw=(TILES/key).read_bytes()
        if sha256(raw).hexdigest()!=hashes[key]:
            raise ValueError("Checksum mismatch "+key)
        offset=np.asarray(idx)*128-origin
        slices=tuple(slice(i,i+128) for i in offset)
        img[slices]=np.frombuffer(raw,dtype=np.uint8).reshape(128,128,128)
    return img[tuple(slice(0,j-i) for i,j in zip(origin,SHAPE))],origin


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("plan",type=Path)
    p.add_argument("--workers",type=int,choices=range(1,7),default=4)
    a=p.parse_args()
    download_plan(a.plan,a.workers)
