"""Optional use of the pinned frame-conditioned follower on known endpoints."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import numpy as np

from . import engine
from .anchors import prepare,connect

MANIFEST=Path(__file__).resolve().parents[1]/"tracer-reference.json"
DIGEST="2a72786477414a5136d5aebdd79ae6bc8b4cd46c1da08207c8825985bb0bd456"


@contextmanager
def checked_loading(manifest):
    """Verify source metadata, keep the upstream weights-only deserializer."""
    raw=Path(manifest).read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("Unexpected source pin file")
    import torch
    key="TORCH_FORCE_WEIGHTS_ONLY_LOAD"
    old=os.environ.get(key)
    mc=np.core.multiarray
    alias=[] if mc._reconstruct.__module__=="numpy._core.multiarray" else [
          (mc._reconstruct,"numpy._core.multiarray._reconstruct")]
    allowed=[mc._reconstruct,*alias,np.ndarray,np.dtype,
             *[type(np.dtype(k)) for k in (np.uint32,np.int32,np.int64,np.uint8,np.float32,np.float64)]]
    os.environ[key]="1"
    try:
        with torch.serialization.safe_globals(allowed):
            yield
    finally:
        if old is None:
            os.environ.pop(key,None)
        else:
            os.environ[key]=old


def trace(image,stubs,limit,backend,install,families,batch=4):
    """Load the pinned follower for a dense crop. Never mask a loading failure."""
    from delivery import current as ref
    from delivery.p4follower import prepare as load_follower
    with checked_loading(MANIFEST):
        network=load_follower(install,MANIFEST,backend,1)
        tracer=ref.Follower(image,network)
        try:
            raw=tracer.predict(stubs,limit,families=families,batch=batch)
        finally:
            tracer.close()
    tracks,lengths,reasons=ref.resample(stubs,raw,limit)
    return tracks,dict(pin=ref.src.PIN,weights=ref.src.HF,stops=reasons,lengths=lengths.tolist())


def first(image,marks,family,backend,install):
    if backend not in ("cpu","cuda") or family not in ("H","V"):
        raise ValueError("The directed follower needs --family H or V and --backend cpu or cuda")
    (left,right),stubs,limit=prepare(marks,image.shape,family)
    tracks,directed=trace(image,stubs,limit,backend,install,[family,family],batch=2)
    a,b=stubs[:1],stubs[1:]
    decision=engine.choose(a,b,tracks,limit)
    directed["mass"]=float(decision.bounds.low[0,0])
    if decision.selected[0]<0:
        left,right,cases,stats=connect(image,marks,family,backend)
        stats.update(directed=directed,route="additional" if cases else "abstained")
        return left,right,cases,stats
    model=engine.correction.load_model(engine.MODEL,backend,engine.MODEL_SHA)
    cases=list(engine.reconstruct(image,a,b,tracks,decision,model))
    info=dict(known_pair=True,mass=directed["mass"],limit=limit,route="directed",
              directed=directed,marks_zyx=np.asarray(marks,float).tolist())
    return left,right,cases,info
