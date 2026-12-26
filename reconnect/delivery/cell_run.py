"""Read fixed CT cubes using only the low corner of each cube."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import time
import numpy as np

from gaps.cell_model import Field,measure,SIDE,PITCH,LIMIT
from .turn_cases import SHAPE
from .cell_cases import queries,box
from . import winding_source,phasor_source
from .restart_store import Archive,blocks
from .guarded_ct import refill
from .patch_run import digest,ingest
from .p4measure import save


def config(path,model,device="cuda"):
    m = winding_source if model=="v4" else phasor_source
    return dict(queries=digest(path),model=model,weights=m.SHA,source=(m.HASH if model=="v4" else m.OID),
                backend=device,site="paris",side=SIDE,pitch=PITCH,limit=LIMIT,view=0)


def read(path,q,run):
    with np.load(path,allow_pickle=False) as f:
        meta = json.loads(f["meta"].tobytes())
        obs = Field(f["phase"],f["band"],f["ct"]).check()
    o = box(q)
    expected = {"-".join(map(str,k)) for k in blocks(o,o+SIDE-1,128,SHAPE)}
    if (set(meta["tiles"])!=expected or meta.get("run")!=run or
            meta["origin"]!=o.tolist()):
        raise ValueError("Different lattice, CT support or network")
    return obs,meta


def write(path,obs,doc):
    meta = json.dumps(doc,allow_nan=False,sort_keys=True).encode("utf8")
    with path.open("xb") as f:
        np.savez_compressed(f,phase=obs.phase,band=obs.band,ct=obs.ct,meta=np.frombuffer(meta,np.uint8))


def run(a):
    import torch
    source = Archive(a.cache,"paris","ct",a.fetch)
    qs = queries(a.queries)
    if a.through is not None and not 0<a.through<len(qs):
        raise ValueError("Bad pilot extent")
    if a.model=="v4":
        net = winding_source.load(a.install,a.backend)
    else:
        net = phasor_source.load(a.atlas,a.install,a.backend)
    start = time.monotonic()
    settings = config(a.queries,a.model,a.backend)
    a.dest.mkdir(parents=True,exist_ok=True)
    files,ledger = {},{}
    for i,q in enumerate(qs[:a.through]):
        target = a.dest/f"{i:04d}.npz"
        if not target.exists():
            o = box(q)
            source.cached.cache_clear()
            source.hashes.clear()
            image = refill(source,o,o+SIDE-1)
            obs = measure(net,a.model,image,device=a.backend)
            meta = dict(run=settings,origin=o.tolist(),tiles=dict(source.hashes))
            write(target,obs,meta)
            del image,obs
        record,doc = read(target,q,settings)
        ingest(ledger,doc)
        files[target.name] = digest(target)
        if i<3 or (i+1)%10==0 or (i+1)==len(qs):
            peak = torch.cuda.max_memory_allocated()//2**20 if a.backend=="cuda" else 0
            print("Cell",a.model,i+1,len(qs),len(ledger),target.stat().st_size,
                  peak,round(time.monotonic()-start,1),flush=True)
    if a.through:
        print("Pilot",len(files),flush=True)
        return
    book = dict(run=settings,outputs=files,tiles=ledger)
    final = a.dest/"complete.json"
    if final.exists():
        if json.loads(final.read_bytes())!=book:
            raise ValueError("Changed lattice ledger")
    else:
        save(final,book)
    print("Complete",len(files),digest(final),flush=True)


def bank(root,model,count=None):
    path = root/"queries.json"
    qs = queries(path)
    if count is not None and (root.name!="dev" or not 0<count<=len(qs)):
        raise ValueError("Partial reading is only for development")
    settings = config(path,model)
    base = root/model
    files,ledger = {},{}
    for i,q in enumerate(qs[:count]):
        target = base/f"{i:04d}.npz"
        obs,doc = read(target,q,settings)
        files[target.name] = digest(target)
        ingest(ledger,doc)
        yield box(q,root.name),obs,doc
    if count is None:
        data = json.loads((base/"complete.json").read_bytes())
        if (data!=dict(run=settings,outputs=files,tiles=ledger) or
                set(files)!={f.name for f in base.glob("*.npz")}):
            raise ValueError("Wrong files for lattice bank")


if __name__=="__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("model",choices=("v2","v4"))
    for k in ("queries","cache","dest"):
        a.add_argument(k,type=Path)
    a.add_argument("--install",type=Path,default=winding_source.VOLUME)
    a.add_argument("--atlas",type=Path,default=phasor_source.BASE)
    a.add_argument("--backend",choices=("cpu","cuda"),default="cuda")
    a.add_argument("--fetch",action="store_true")
    a.add_argument("--through",type=int)
    run(a.parse_args())
