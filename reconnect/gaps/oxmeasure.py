"""External check against withheld user clicks. No optimization lines are labels."""
from __future__ import annotations
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import json
import hashlib
import time

import numpy as np
from ctfiber.geometry import distances
from filament.link import bridge as prior_bridge
from .baselines import cubic
from . import engine
from .transfer_scout import cubes,windows


def choose(root):
    by_file={}
    for key,a,b,d,origin,x in windows(root,margin=52,lower=56,upper=112,interior=2):
        priority=(abs(d-88.),a,b)
        if key not in by_file or priority<by_file[key][0]:
            by_file[key]=priority,origin,x
    return by_file


def crop(paths,origin):
    v=np.empty((256,)*3,np.uint8)
    for delta in product(range(2),repeat=3):
        k=tuple(np.asarray(origin)//128+delta)
        raw=paths[k].read_bytes()
        part=np.frombuffer(raw,dtype="u1").reshape((128,)*3)
        v[tuple(slice(128*d,128*d+128) for d in delta)]=part
    return v


def project(controls,line):
    """Distances and arclengths at continuous projections on ordered segments."""
    x=np.asarray(line,float)
    if len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Bad line")
    dif=np.diff(x,axis=0)
    d2=np.einsum("ij,ij->i",dif,dif)
    s=distances(x)
    v=controls[:,None,:]-x[:-1]
    u=np.clip(np.einsum("ijk,jk->ij",v,dif)/np.maximum(d2,1e-20),0.,1.)
    err=np.linalg.norm(v-u[:,:,None]*dif,axis=2)
    j=np.argmin(err,axis=1)
    r=np.arange(len(j))
    return err[r,j],s[j]+u[r,j]*np.sqrt(d2[j])


def quality(controls,line):
    d,s=project(controls,line)
    return dict(mean=float(d.mean()),peak=float(d.max()),ordered=bool(np.all(np.diff(s)>=-1.e-5)),
                errors=d.tolist())


def test(image,x,model):
    p,q=x[1],x[-2]
    a=x[:2]
    b=x[[-1,-2]]
    stubs=np.stack((a,b))
    size=int(2*np.ceil(np.linalg.norm(q-p))+24)
    tracks,_=engine.forecast(image,stubs,size,backend="cpu")
    original=engine.choose(a[None],b[None],tracks,size)
    # Force the known pairing for this diagnostic only, even on abstentions.
    accepted=bool(original.selected[0]==0)
    original.selected[0]=0
    result=next(engine.reconstruct(image,a[None],b[None],tracks,original,model))
    prior=prior_bridge(image,p,q)
    choices=dict(chord=np.stack([p,q]),cubic=cubic(a,b),earlier=prior.points,
                 blend=result.blend,correction=result.correction,field=result.field,line=result.line)
    return dict(accepted=accepted,mass=result.mass,flags=result.flags,earlier_reason=prior.reason,
                scores={k:quality(x[2:-2],q) for k,q in choices.items()},
                predictions={k:v.tolist() for k,v in choices.items()})


def summarize(rows):
    for group,part in [("all",rows),("selected",[r for r in rows if r["accepted"]])]:
        if not part:
            continue
        for k in sorted(part[0]["scores"]):
            stats=[r["scores"][k] for r in part]
            u=np.array([s["mean"] for s in stats])
            peak=np.array([s["peak"] for s in stats])
            dif=np.array([r["scores"]["line"]["mean"] for r in part])-u
            yield dict(group=group,method=k,files=len(part),hidden_controls=sum(r["hidden"] for r in part),
                       mean=float(u.mean()),median=float(np.median(u)),p95_peak=float(np.quantile(peak,.95)),
                       all4=int((peak<=4).sum()),all8=int((peak<=8).sum()),
                       ordered=sum(s["ordered"] for s in stats),line_better=int((dif<-1e-6).sum()),
                       line_worse=int((dif>1e-6).sum()))


def run(root,out):
    import torch
    torch.set_num_threads(1)
    start=time.monotonic()
    out.mkdir(exist_ok=True,parents=True)
    selected=choose(root)
    paths=cubes(root)[1]
    model=engine.correction.load_model(engine.MODEL,"cpu",engine.MODEL_SHA)
    rows=[]
    print("files",len(selected),flush=True)
    for n,(key,((dist,a,b),origin,controls)) in enumerate(sorted(selected.items()),1):
        dest=out/(key+".json")
        if not dest.exists():
            x=controls-origin
            row=test(crop(paths,origin),x,model)
            row.update(id=key,origin=origin.tolist(),indices=[a,b],controls=x.tolist(),hidden=len(x)-4)
            with dest.open("x",encoding="utf8") as f:
                json.dump(row,f,separators=(",",":"),allow_nan=False)
        rows.append(json.loads(dest.read_text()))
        if n%10==0 or n==len(selected):
            print(n,round(time.monotonic()-start,1),flush=True)
    for row in summarize(rows):
        print(row["group"],row["method"],row["files"],row["hidden_controls"],
              round(row["mean"],3),row["all4"],row["all8"],row["ordered"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    run(a.data,a.dest)
