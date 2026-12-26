"""Predict from just four visible controls. Measure hidden controls in a later pass."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from filament.link import bridge as prior_bridge
from gaps import engine
from gaps.baselines import cubic
from gaps.oxmeasure import quality,summarize
from .paris import OUT
from .p4window import parse,cohort,pair
from .p4tiles import read
from .p4afv import opened


def save(path,result):
    with path.open("x",encoding="utf8") as out:
        json.dump(result,out,allow_nan=False,separators=(",",":"))


def run(image,stubs,model,backend):
    a,b=stubs
    p,q=a[1],b[1]
    limit=int(2*np.ceil(np.linalg.norm(q-p))+24)
    # Dense.forecast validates both coordinates against the crop. The old
    # mark enters only as a unit secant. Halve an out-of-crop secant along
    # itself until its origin is inside, preserving the same heading.
    visible=stubs.copy()
    for v in visible:
        for _ in range(4):
            if np.all(v[0]>=0.) and np.all(v[0]<=np.asarray(image.shape)-1):
                break
            v[0]=(v[0]+v[1])*.5
    tracks,_=engine.forecast(image,visible,limit,backend=backend)
    decision=engine.choose(a[None],b[None],tracks,limit)
    accepted=bool(decision.selected[0]==0)
    # Keep the rejection. Compute a path also in that case for a separate diagnostic.
    forced=engine.Decisions(decision.bounds,decision.scores,np.zeros(1,int))
    result=next(engine.reconstruct(image,a[None],b[None],tracks,forced,model))
    prior=prior_bridge(image,p,q)
    paths=dict(chord=np.stack([p,q]),cubic=cubic(a,b),earlier=prior.points,
               blend=result.blend,correction=result.correction,field=result.field,line=result.line)
    return dict(accepted=accepted,mass=result.mass,flags=result.flags,diagnostics=result.diagnostics,
                earlier_reason=prior.reason,predictions={k:v.tolist() for k,v in paths.items()})


def image_predictions(folder,backend):
    if backend=="cpu":
        import torch
        torch.set_num_threads(1)
    model=engine.correction.load_model(engine.MODEL,backend,engine.MODEL_SHA)
    base=folder/"windows.json"
    rows=json.loads(base.read_bytes())
    hashes=json.loads(base.with_suffix(".sha256.json").read_bytes())
    start=time.monotonic()
    dest=folder/"estimates"
    dest.mkdir(exist_ok=True)
    for i,row in enumerate(rows,1):
        path=dest/(row["key"]+".json")
        if not path.exists():
            image,origin=read(row,hashes)
            stubs=np.asarray(row["stubs"]).reshape(2,2,3)-origin
            result=run(image,stubs,model,backend)
            del image
            save(path,dict(**result,window=row,origin=origin.tolist(),backend=backend))
        elif json.loads(path.read_bytes())["window"]!=row:
            raise ValueError("Prediction belongs to a different window")
        if i%10==0 or i==len(rows) or i==1:
            print("predicted",i,len(rows),round(time.monotonic()-start,1),flush=True)


def afv_predictions(folder):
    rows=json.loads((folder/"windows.json").read_bytes())
    dest=folder/"incumbent"
    dest.mkdir(exist_ok=True)
    t=time.monotonic()
    with opened() as db:
        for i,row in enumerate(rows,1):
            path=dest/(row["key"]+".json")
            if not path.exists():
                anchors=np.asarray(row["stubs"])[[1,3]]
                candidate=db.anchor_baseline(anchors,row["vert"])
                save(path,dict(window=row,afv=candidate))
            elif json.loads(path.read_bytes())["window"]!=row:
                raise ValueError("Prediction belongs to a different window")
            if i%25==0 or i==len(rows) or i==1:
                print("queried",i,len(rows),round(time.monotonic()-t,1),flush=True)


def prediction_lock(folder):
    rows=json.loads((folder/"windows.json").read_bytes())
    stages=["estimates","incumbent"]
    digests={stage:[sha256((folder/stage/(r["key"]+".json")).read_bytes()).hexdigest()
                    for r in rows] for stage in stages}
    name=folder/"output-hashes.json"
    if not name.exists():
        save(name,digests)
    if digests!=json.loads(name.read_bytes()):
        raise ValueError("Changed estimate")
    print("prediction digest",sha256(name.read_bytes()).hexdigest(),flush=True)
    return rows


def comparison(records,common=False):
    part=[]
    for old in records:
        if common and "afv" not in old["scores"]:
            continue
        scores={k:v for k,v in old["scores"].items() if k!="afv" or common}
        part.append(dict(old,scores=scores))
    return list(summarize(part))


def coverage(records):
    ledger=[]
    for name,rows in [
        ("all",records),("bound",[r for r in records if r["bound"]]),
        ("legacy",[r for r in records if not r["bound"]]),
        ("manual_single",[r for r in records if r["hidden"]==1]),
        ("manual_multiple",[r for r in records if r["hidden"]>1]),
        ("prior_failure",[r for r in records if r["span_failure"]]),
        ("prior_no_failure",[r for r in records if not r["span_failure"]]),
    ]:
        def well(r):
            s=r["scores"]["line"]
            return r["accepted"] and s["peak"]<=8. and s["ordered"]
        ledger.append(dict(group=name,files=len(rows),hidden=sum(r["hidden"] for r in rows),
            accepted=sum(r["accepted"] for r in rows),flags=sum(r["accepted"] and bool(r["flags"]) for r in rows),
            ordered8=sum(well(r) for r in rows),both_anchors=sum("afv" in r["scores"] for r in rows),
            earlier_full=sum(r["prior"] is not None for r in rows),
            existing_and_accepted8=sum(well(r) and r["prior"] is not None for r in rows),
            added_ordered8=sum(well(r) and r["prior"] is None for r in rows),
            any_hidden_outside=sum(r["outside"] for r in rows)))
    return ledger


def report(split):
    folder=OUT/split
    rows=prediction_lock(folder)
    docs={}
    for p in cohort(split):
        values=parse(p)
        if values is not None:
            docs[values[0]]=values
    target=folder/"measurement"
    target.mkdir(exist_ok=False)
    records=[]
    with opened() as db:
        for row in rows:
            key=row["key"]
            name=key+".json"
            estimate=json.loads((folder/"estimates"/name).read_bytes())
            incumbent=json.loads((folder/"incumbent"/name).read_bytes())
            if not row==pair(docs[key])==estimate["window"]==incumbent["window"]:
                raise ValueError("Mismatched source record")
            i,j=row["i"],row["j"]
            cp=docs[key][1][i:j+1]
            origin=np.asarray(estimate["origin"])
            hidden=cp[1:-1]-origin
            paths=estimate["predictions"]
            if incumbent["afv"] is not None:
                paths["afv"]=(np.asarray(incumbent["afv"]["points"])-origin).tolist()
            scores={k:quality(hidden,v) for k,v in paths.items()}
            prior=db.spans(cp,row["vert"])
            outside=bool(np.any(hidden<0) or np.any(cp[1:-1]>np.asarray(row["stop"])*128-1))
            res={k:row[k] for k in ("key","hidden","bound","span_failure","vert","distance")}
            res.update(accepted=estimate["accepted"],mass=estimate["mass"],flags=estimate["flags"],
                       prior=prior,scores=scores,outside=outside)
            save(target/name,res)
            records.append(res)
    summary={"coverage":coverage(records),"all":comparison(records),"common":comparison(records,True)}
    for name,items in summary.items():
        if not items:
            continue
        with (target/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(items)
        if name=="coverage":
            print(items[0],flush=True)
        else:
            for r in items:
                if r["method"] in ("line","earlier","chord","afv"):
                    print(name,r["group"],r["method"],r["files"],round(r["mean"],3),r["all8"],r["ordered"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["pilot","held"])
    p.add_argument("stage",choices=["estimate","incumbent","measure"])
    p.add_argument("--backend",choices=["cpu","cuda","numpy"],default="cpu")
    a=p.parse_args()
    if a.stage=="estimate":
        image_predictions(OUT/a.split,a.backend)
    if a.stage=="incumbent":
        afv_predictions(OUT/a.split)
    if a.stage=="measure":
        report(a.split)
