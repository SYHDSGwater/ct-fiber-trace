"""Assemble CT-only observations for one fixed FR20 coordinate system."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np

from gaps.radial_chart import Cylinder
from gaps.radial_signals import Signal,Support
from . import ox_data,ox_model,ox_plan,ox_positions


def encode(item,out):
    if item is None:
        return None
    if not 0<len(item)<=2**30:
        raise ValueError("Unexpected count")
    for name,dtype in (("index","<i4"),("window","<f4"),("band","<f4"),("gray","<f4"),("error","<f4")):
        out.write(np.asarray(getattr(item,name),dtype=dtype).tobytes())
    return [len(item),item.sign,item.bias,item.coefficient,item.quality]


def decode(row,mem,pos):
    if row is None:
        return None
    n = row[0]
    if not (type(n) is int and 0<n<=2**30 and len(row)==5 and row[1] in (-1,1)
            and np.isfinite(row).all() and 0<=row[3]<=1 and 0<=row[4]<=1):
        raise ValueError("Invalid gauge summary")
    vectors = [np.ndarray((n,),dt,buffer=mem,offset=pos+4*n*j)
               for j,dt in enumerate(("<i4","<f4","<f4","<f4","<f4"))]
    return Signal(*vectors,*row[1:])


def collect(grid,locations,source,dest,header):
    start = time.monotonic()
    index = Support(grid,locations)
    dest.mkdir(parents=True,exist_ok=False)
    output = dest/"aligned.bin"
    stats = []
    with output.open("xb") as f:
        for n,(origin,field) in enumerate(source,1):
            item = index.crop(origin,field)
            stats.append(encode(item,f))
            if n%250==0 or n==1:
                print("Contributions",n,f.tell()//2**20,"MiB",round(time.monotonic()-start,1),flush=True)
    h = ox_positions.hash_file(output)
    rec = dict(chart=asdict(grid),sha256=h,boxes=stats,inputs=header)
    ox_data.store(dest/"aligned.json",json.dumps(rec,allow_nan=False,separators=(",",":")).encode("utf8"))
    return summary(stats)


def summary(stats):
    live = [r for r in stats if r is not None]
    if not live:
        raise ArithmeticError("No phase observations")
    x = np.array(live)
    return dict(boxes=len(stats),measured=len(live),oriented=int((x[:,4]>.5).sum()),
                nodes_with_repeats=int(x[:,0].sum()),negative=int((x[:,1]<0).sum()),
                quality=np.quantile(x[:,4],[.05,.25,.5,.75,.95]).tolist(),
                correlation=np.quantile(x[:,3],[.05,.25,.5,.75,.95]).tolist())


def read(dest):
    meta = json.loads((dest/"aligned.json").read_bytes())
    c = Cylinder(**meta["chart"])
    f = dest/"aligned.bin"
    if ox_positions.hash_file(f)!=meta["sha256"]:
        raise ValueError("Wrong aligned data")
    mem = np.memmap(f,mode="r",dtype=np.uint8)
    observations = []
    pos = 0
    for r in meta["boxes"]:
        item = decode(r,mem,pos)
        if item is not None:
            if (item.index[0]<0 or item.index[-1]>=np.prod(c.shape)
                    or np.any(item.index[1:]<=item.index[:-1])):
                raise ValueError("Bad chart indices")
            pos += 20*len(item)
            observations.append(item)
    if pos!=mem.nbytes:
        raise ValueError("Wrong number of bytes")
    return c,observations,meta["inputs"]


def prefix(plan,bank,model,device,count):
    from . import ox_cells
    from .patch_run import ingest
    _,boxes,sig = ox_plan.read(plan)
    cfg = ox_cells.settings(sig,model,device)
    if not 0<count<len(boxes):
        raise ValueError("Bad pilot size")
    ledger = {}
    for i,origin in enumerate(boxes[:count]):
        field,meta = ox_cells.read(bank/ox_cells.name(i),origin,cfg)
        ingest(ledger,meta)
        yield origin,field


def run(plan,positions,seed,bank,dest,model="v2",device="cuda",pilot=None):
    from . import ox_cells
    grid,origins,sig = ox_plan.read(plan)
    physical = ox_positions.read(positions,grid,seed)
    records = (ox_cells.bank(plan,bank,model,device) if pilot is None
               else prefix(plan,bank,model,device,pilot))
    ledger = ox_positions.hash_file(bank/"complete.json") if pilot is None else None
    header = dict(state=ox_model.STATE[seed],seed=seed,plan=sig,model=model,
                  ledger=ledger,boxes=len(origins),pilot=pilot)
    report = collect(grid,physical,records,dest,header)
    print("Aligned",json.dumps(report,allow_nan=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("positions",type=Path)
    p.add_argument("seed",choices=tuple(ox_model.STATE))
    p.add_argument("bank",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--model",choices=("v2","v4"),default="v2")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--pilot",type=int)
    run(**vars(p.parse_args()))
