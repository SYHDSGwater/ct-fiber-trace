"""Choose the PHerc. Paris 4 evaluation set using control metadata alone."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import argparse
import json

import numpy as np

from .paris import OUT
from .registration import manual_names,controlled
from gaps.sources import _flags

SHAPE=(18946,8174,8174)
BASE_SHAPE=(75784,32694,32694)
VOLUME="PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2/"
NAMES="b9132f1f4825c0881066c44393ad6a62492c66fb1d161fd9c14281f3a1c0e3d2"


def native_window(anchors,margin=56):
    v=np.asarray(anchors,float)
    lo=np.maximum(0,np.floor((v.min(0)-margin)/128.).astype(int))
    hi=np.minimum(np.ceil(np.asarray(SHAPE)/128).astype(int),
                  np.ceil((v.max(0)+margin+1)/128.).astype(int))
    if np.any(hi<=lo) or np.any(hi-lo>5):
        raise ValueError("Invalid crop")
    return dict(start=lo.tolist(),stop=hi.tolist())


def cohort(split):
    files=manual_names()
    if (len(files)!=645 or sha256("\n".join(p.name for p in files).encode()).hexdigest()!=NAMES):
        raise ValueError("Unexpected list of control files")
    if split not in ("pilot","held"):
        raise ValueError("Choose a split")
    return files[:80] if split=="pilot" else files[80:]


def parse(p):
    doc,cp,tag,binding=controlled(p)
    if (doc.get("type")!="vc3d_fiber" or doc.get("version")!=3 or
            tuple(doc.get("coordinate_base_shape_zyx") or BASE_SHAPE)!=BASE_SHAPE or
            not np.isfinite(cp).all()):
        raise ValueError("Unexpected control file or coordinate frame")
    x=cp[:,::-1]/4.
    if tag not in ("H","V") or _flags(doc)&{"needs_reoptimization","break","gap","damaged","kollesis_termination"}:
        return None
    if len(x)<5 or (x<0).any() or np.any(x>np.asarray(SHAPE)-1):
        return None
    controls=doc["control_points"]
    skip=np.array([bool(_flags(c)) for c in controls])
    seg=[c.get("segment_to_next") or {} for c in controls[:-1]]
    flag=np.array([bool(_flags(c)) for c in seg])
    failed=np.array([bool(s.get("failure_code") or s.get("lasagna_failure_code")) for s in seg])
    step=np.linalg.norm(np.diff(x,axis=0),axis=1)
    partition=np.cumsum(np.r_[0,flag|(step>176.)|(step<.05)])
    key=sha256(("v1/controls/"+p.name).encode()).hexdigest()[:20]
    return key,x,skip,partition,tag=="V",failed,step,bool(binding)


def pair(values):
    key,x,skip,partition,vertical,failed,step,bound=values
    candidates=[]
    for a in range(1,len(x)-3):
        for b in range(a+2,min(a+14,len(x)-1)):
            if (partition[b+1]!=partition[a-1] or skip[a-1:b+2].any()
                    or min(step[a-1],step[b])<4. or max(step[a-1],step[b])>160.):
                continue
            d=float(np.linalg.norm(x[b]-x[a]))
            if 56.<=d<=176.:
                candidates.append((abs(d-112.),a,b,d))
    if not candidates:
        return
    _,a,b,d=min(candidates)
    anchors=x[[a,b]]
    return dict(key=key,i=a,j=b,vert=bool(vertical),bound=bound,failed=bool(failed[a-1:b+1].any()),
                span_failure=bool(failed[a:b].any()),distance=d,hidden=b-a-1,
                stubs=x[[a-1,a,b+1,b]].tolist(),**native_window(anchors))


def select(split):
    tally=Counter()
    rows=[]
    files=cohort(split)
    for p in files:
        parsed=parse(p)
        if parsed is None:
            continue
        tally["eligible_files"]+=1
        row=pair(parsed)
        if row is not None:
            rows.append(row)
            tally["bound"]+=row["bound"]
            tally["earlier_failures"]+=row["span_failure"]
            tally["markers"]+=row["hidden"]
            tally["vertical"]+=row["vert"]
    if len({r["key"] for r in rows})!=len(rows):
        raise ValueError("Repeated identifier")
    folder=OUT/split
    folder.mkdir(exist_ok=True)
    dest=folder/"windows.json"
    if not dest.exists():
        with dest.open("x") as f:
            json.dump(rows,f,separators=(",",":"),allow_nan=False)
    if rows!=json.loads(dest.read_bytes()):
        raise ValueError("Plan mismatch")
    print("windows",split,len(files),len(rows),dict(tally),sha256(dest.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["pilot","held"])
    select(p.parse_args().split)
