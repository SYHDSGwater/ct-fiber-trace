"""Measure dense CT phase inside the frozen cylinder, without reading task labels."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import numpy as np

from gaps.cell_model import Field,SIDE,PITCH,LIMIT,measure
from . import ox_plan,phasor_source,winding_source
from .cell_run import write
from .guarded_ct import refill
from .p4measure import save
from .patch_run import digest,ingest
from .restart_store import Archive,blocks


def settings(plan,model,device):
    source = {"v2":phasor_source,"v4":winding_source}[model]
    return dict(plan=plan,model=model,weights=source.SHA,site="ox",side=SIDE,pitch=PITCH,
                limit=LIMIT,backend=device,view=0,source=source.OID if model=="v2" else source.HASH)


def footprint(origin):
    return blocks(origin,origin+SIDE-1,128,ox_plan.SHAPE)


def read(path,origin,config):
    with np.load(path,allow_pickle=False) as f:
        meta = json.loads(f["meta"].tobytes())
        box = Field(f["phase"],f["band"],f["ct"]).check()
    expected = {"-".join(map(str,key)) for key in footprint(origin)}
    if (meta.get("origin")!=origin.tolist() or set(meta["tiles"])!=expected
            or meta.get("run")!=config):
        raise ValueError("Different parameter, origin or source settings")
    return box,meta


def prefetch(cache,points,workers):
    by_id = {}
    for origin in points:
        for k in footprint(origin):
            by_id[k] = None
    start = time.monotonic()
    print("Required",len(by_id),"CT chunks",flush=True)
    def ensure(k):
        cache.read(k)
        return 1
    with ThreadPoolExecutor(workers) as pool:
        for n,_ in enumerate(pool.map(ensure,by_id),1):
            if n%250==0 or n==len(by_id):
                print("Cached",n,len(by_id),round(time.monotonic()-start,1),flush=True)


def name(i):
    return f"{i:05d}.npz"


def bank(plan,folder,model="v2",device="cuda"):
    grid,points,sig = ox_plan.read(plan)
    config = settings(sig,model,device)
    files,ledger = {},{}
    for i,origin in enumerate(points):
        path = folder/name(i)
        obs,meta = read(path,origin,config)
        ingest(ledger,meta)
        files[path.name] = digest(path)
        yield origin,obs
    if ({p.name for p in folder.glob("*.npz")}!=set(files)
            or json.loads((folder/"complete.json").read_bytes())!=dict(run=config,outputs=files,tiles=ledger)):
        raise ValueError("Measurement ledger mismatch")


def run(a):
    import torch
    _,points,sig = ox_plan.read(a.plan)
    if not 0<a.workers<=8 or a.through is not None and not 0<a.through<=len(points):
        raise ValueError("Invalid pilot size or worker count")
    source = Archive(a.cache,"ox","ct",a.fetch)
    if tuple(source.shape)!=ox_plan.SHAPE:
        raise ValueError("Different CT frame")
    if a.warm:
        prefetch(source,points[:a.through],a.workers)
        return
    if a.model=="v2":
        net = phasor_source.load(a.atlas,a.install,a.device)
    else:
        net = winding_source.load(a.install,a.device)
    config = settings(sig,a.model,a.device)
    files,ledger = {},{}
    start = time.monotonic()
    a.dest.mkdir(parents=True,exist_ok=True)
    for i,origin in enumerate(points[:a.through]):
        f = a.dest/name(i)
        if not f.exists():
            source.cached.cache_clear()
            source.hashes.clear()
            image = refill(source,origin,origin+SIDE-1)
            signals = measure(net,a.model,image,a.device)
            doc = dict(tiles=dict(source.hashes),run=config,origin=origin.tolist())
            write(f,signals,doc)
            del image,signals
        _,doc = read(f,origin,config)
        ingest(ledger,doc)
        files[f.name] = digest(f)
        if i<3 or (i+1)%25==0 or i+1==len(points):
            mb = torch.cuda.max_memory_allocated()//2**20 if a.device=="cuda" else 0
            print("Boxes",i+1,len(points),len(ledger),mb,round(time.monotonic()-start,2),flush=True)
    if len(files)!=len(points):
        return
    final = a.dest/"complete.json"
    book = dict(run=config,tiles=ledger,outputs=files)
    if final.exists():
        if book!=json.loads(final.read_bytes()):
            raise ValueError("Unexpected CT release or output change")
    else:
        save(final,book)
    print("Complete",len(files),len(ledger),digest(final),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--model",choices=["v2","v4"],default="v2")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--atlas",type=Path,default=phasor_source.BASE)
    p.add_argument("--install",type=Path,default=winding_source.VOLUME)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--warm",action="store_true")
    p.add_argument("--through",type=int)
    p.add_argument("--workers",type=int,default=5)
    run(p.parse_args())
