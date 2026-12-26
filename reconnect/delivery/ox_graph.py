"""Gather only the 597 frozen Oxford reference patches, keeping them private."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from threading import local
import time

from . import ox_data

PREFIX = "graph_patches/v1/band_graph_4000/"
COMPONENTS = ("meta.json","x.tif","y.tif","z.tif")
POOL = local()


def catalog(folder):
    raw = (Path(folder)/"frozen"/ox_data.TABLE).read_bytes()
    if sha256(raw).hexdigest()!=ox_data.TABLE_SHA:
        raise ValueError("Unexpected held-out catalog")
    areas = json.loads(raw)["patches"]
    if len(areas)!=597 or not all(re.fullmatch(r"band-seed[0-9-]+[.]tifxyz",k) and v>0 for k,v in areas.items()):
        raise ValueError("Unexpected held patches")
    return areas


def download(key):
    import requests
    if not hasattr(POOL,"session"):
        POOL.session = requests.Session()
        POOL.session.headers.update({"User-Agent":ox_data.AUTHOR,"Accept-Encoding":"identity"})
    for trial in range(5):
        try:
            with POOL.session.get(ox_data.ROOT+key,allow_redirects=False,timeout=(15,50),stream=True) as r:
                data = r.raw.read(4*2**20+1)
                if (r.status_code!=200 or not data or len(data)>4*2**20
                        or int(r.headers.get("Content-Length",len(data)))!=len(data)):
                    raise OSError("Incomplete reference coordinate resource")
                return data
        except (OSError,requests.RequestException):
            if trial==4:
                raise
            time.sleep(2**trial)


def get(folder,case,fetch=False):
    from PIL import Image
    shape = None
    info = {}
    for k in COMPONENTS:
        key = PREFIX+case+"/"+k
        path = ox_data.location(folder,key)
        new = fetch and not path.exists()
        data = download(key) if new else path.read_bytes()
        if k=="meta.json":
            if len(json.loads(data)["scale"])!=2:
                raise ValueError("Missing resolution")
        else:
            with Image.open(io.BytesIO(data)) as f:
                if (f.format!="TIFF" or f.mode!="F" or min(f.size)<2 or max(f.size)>8192
                        or (shape is not None and f.size!=shape)):
                    raise ValueError("Unexpected coordinate plane")
                shape = f.size
                f.load()
        if new:
            ox_data.store(path,data)
        info[key] = sha256(data).hexdigest()
    return info


def check(folder,fetch=False,workers=4,limit=None):
    start = time.monotonic()
    keys = sorted(catalog(folder))
    if limit is not None:
        keys = keys[:limit]
    digests = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,values in enumerate(pool.map(lambda k:get(folder,k,fetch),keys)):
            digests.update(values)
            if (i+1)%50==0:
                print("Patches",i+1,len(keys),round(time.monotonic()-start,2),flush=True)
    h = sha256(json.dumps(digests,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()
    return len(keys),h


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--workers",type=int,choices=range(1,7),default=4)
    a = p.parse_args()
    print("Coordinate set",*check(**vars(a)))
