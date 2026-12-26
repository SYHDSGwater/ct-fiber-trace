"""Transfer of the pinned directed follower to the Paris 4 control study.

The family is the supplied H/V record label. Candidate generation, stopping,
frames and CT normalization are those of the pinned follower. Blending,
assignment and correction are applied externally, as in our own method.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch

from . import current as ref
from .p4measure import save
from .p4tiles import read
from .paris import OUT
from gaps import engine


def prepare(install,manifest,backend,threads):
    ref.DEVICE=backend
    ref.src.INSTALL=Path(install)
    ref.src.CODE=ref.src.INSTALL/"src"
    torch.set_num_threads(threads)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    ref.src.prepare(manifest)
    ref.import_surface()
    ref.test_affine()
    return ref.verified_load()


def compare(image,stubs,tag,network,corrector):
    tracer=ref.Follower(image,network)
    a,b=stubs[0:1],stubs[1:2]
    limit=int(2*np.ceil(np.linalg.norm(a[0,1]-b[0,1]))+24)
    try:
        raw=tracer.predict(stubs,limit,families=[tag,tag],batch=2)
    finally:
        tracer.close()
    tracks,sizes,reasons=ref.resample(stubs,raw,limit)
    decision=engine.choose(a,b,tracks,limit)
    forced=engine.Decisions(decision.bounds,decision.scores,np.zeros(1,int))
    curve=next(engine.reconstruct(image,a,b,tracks,forced,corrector))
    return dict(mass=curve.mass,accepted=bool(decision.selected[0]==0),flags=curve.flags,
          lengths=sizes.tolist(),reasons=reasons,blend=curve.blend.tolist(),line=curve.line.tolist())


def predict(args):
    net=prepare(args.install,args.manifest,args.backend,args.threads)
    model=engine.correction.load_model(engine.MODEL,args.backend,engine.MODEL_SHA)
    folder=OUT/args.split
    dest=folder/"follower"
    dest.mkdir(exist_ok=True)
    rows=json.loads((folder/"windows.json").read_bytes())
    hashes=json.loads((folder/"windows.sha256.json").read_bytes())
    t=time.monotonic()
    for i,row in enumerate(rows,1):
        name=dest/(row["key"]+".json")
        if not name.exists():
            image,origin=read(row,hashes)
            stubs=np.asarray(row["stubs"]).reshape(2,2,3)-origin
            answer=compare(image,stubs,"V" if row["vert"] else "H",net,model)
            del image
            save(name,dict(window=row,answer=answer,pin=ref.src.PIN,hf=ref.src.HF))
        else:
            check=json.loads(name.read_bytes())
            if check["window"]!=row or check["pin"]!=ref.src.PIN or check["hf"]!=ref.src.HF:
                raise ValueError("Different reference prediction")
        if i%5==0 or i==len(rows) or i==1:
            print("follower",i,len(rows),round(time.monotonic()-t,1),flush=True)


def evaluate(split):
    from .p4window import parse,cohort,pair
    from gaps.oxmeasure import quality,summarize
    import csv,hashlib
    folder=OUT/split
    rows=json.loads((folder/"windows.json").read_bytes())
    saved=[(folder/"follower"/(r["key"]+".json")).read_bytes() for r in rows]
    print("prediction digest",hashlib.sha256(b"\n".join(saved)).hexdigest())
    docs={}
    for file in cohort(split):
        doc=parse(file)
        if doc is not None:
            docs[doc[0]]=doc
    ledger=[]
    target=folder/"paired-follower"
    target.mkdir(exist_ok=False)
    for row,raw in zip(rows,saved,strict=True):
        key=row["key"]
        record=json.loads(raw)
        base=json.loads((folder/"estimates"/(key+".json")).read_bytes())
        if not (row==record["window"]==base["window"]==pair(docs[key]) and
                record["pin"]==ref.src.PIN and record["hf"]==ref.src.HF):
            raise ValueError("Input mismatch")
        other=record["answer"]
        hidden=docs[key][1][row["i"]+1:row["j"]]-np.asarray(base["origin"])
        paths=dict(line=base["predictions"]["line"],blend=base["predictions"]["blend"],
                   directed_blend=other["blend"],directed_line=other["line"])
        scores={k:quality(hidden,path) for k,path in paths.items()}
        item=dict(hidden=len(hidden),accepted=base["accepted"],alternate=other["accepted"],scores=scores)
        ledger.append(item)
        save(target/(key+".json"),item)
    data=[]
    for group,part in [("all",ledger),("proposed",[r for r in ledger if r["accepted"]]),
                       ("directed",[r for r in ledger if r["alternate"]]),
                       ("both",[r for r in ledger if r["accepted"] and r["alternate"]])]:
        for item in summarize(part):
            if item["group"]!="all":
                continue
            item["group"]=group
            data.append(item)
            print(group,item["method"],item["files"],round(item["mean"],3),item["all8"])
    with (target/"comparison.csv").open("x",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def secure_prediction(args):
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]="1"
    mc=np.core.multiarray
    alias=[] if mc._reconstruct.__module__=="numpy._core.multiarray" else [
          (mc._reconstruct,"numpy._core.multiarray._reconstruct")]
    allowed=[mc._reconstruct,*alias,np.ndarray,np.dtype,
             *[type(np.dtype(k)) for k in (np.uint32,np.int32,np.int64,np.uint8,np.float32,np.float64)]]
    with torch.serialization.safe_globals(allowed):
        predict(args)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("pilot","held"))
    p.add_argument("stage",choices=("predict","evaluate"))
    p.add_argument("--install",type=Path,default=Path("current"))
    p.add_argument("--manifest",type=Path,default=Path("tracer-reference.json"))
    p.add_argument("--backend",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=1)
    a=p.parse_args()
    if a.stage=="predict":
        secure_prediction(a)
    else:
        evaluate(a.split)
