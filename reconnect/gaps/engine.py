"""Propose reviewable links between opposing banks of observed fiber tips.

The scoring routines do not take annotations, hidden paths or source identifiers.
No changes are made to input traces. The caller must review any proposed bridge.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ctfiber.geometry import resample
from . import correction
from .confirm import corridor
from .exclusion import Bounds,exclusive
from .profiles import features,norm
from .scores import weights,interpolate_pair


CUTOFF=.90
MODEL_SHA="58a7296031c03d6f02ab1c005091517bbe2849d2279ce574271cfb5d0639a5c3"
MODEL=Path(__file__).resolve().parents[1]/"model"/"correct.npz"


def forecast(image,ends,budget,backend="numpy",views=4):
    if backend=="numpy":
        from .track import predict
        return predict(image,ends,budget,backend=backend,views=views)
    if backend in ("cuda","cpu"):
        from .batched import Dense
        return Dense(image,device=backend,batch_size=16,views=views).predict(ends,budget)
    raise ValueError("Choose numpy, cpu or cuda")


@dataclass
class Decisions:
    bounds: Bounds
    scores: dict
    selected: np.ndarray


def choose(left,right,tracks,limit,*,family=None,threshold=CUTOFF):
    """Keep alternatives in the partition even when not selected for review."""
    if not 8.<=limit<=384.:
        raise ValueError("Supply a search distance between 8 and 384 voxels")
    if len(left)+len(right)>2048:
        raise ValueError("Tile the search. This method takes at most 2,048 tips.")
    f=features(left,right,tracks,limit)
    w=weights(f,"average")
    w[f["distance"]<8.]=0.
    if family is not None:
        a,b=(np.asarray(v,dtype=str) for v in family)
        if (a.shape!=(len(left),) or b.shape!=(len(right),) or
                not np.isin(np.concatenate((a,b)),["H","V",""]).all()):
            raise ValueError("Expected an H, V or empty label for each stub")
        mismatch=(a[:,None]!="")&(b!="")&(a[:,None]!=b)
        w[mismatch]=0.
    bounds=exclusive(w)
    return Decisions(bounds,f,bounds.select(threshold))


@dataclass
class Bridge:
    i: int
    j: int
    mass: float
    upper: float
    separation: float
    discrepancy: float
    reach: float
    blend: np.ndarray
    field: np.ndarray
    correction: np.ndarray
    line: np.ndarray
    diagnostics: dict
    flags: list


def reconstruct(volume,left,right,tracks,decision,network,*,field_backend="numpy"):
    """Return a provisional curve per selected link, preserving all fallback cases."""
    i=np.flatnonzero(decision.selected>=0)
    j=decision.selected[i]
    if not len(i):
        return
    guides=interpolate_pair(left[i],right[j],tracks[i],tracks[len(left)+j])["blend"]
    corrected=correction.batch(volume,guides,network,batch_size=2)
    for a,b,g,c in zip(i,j,guides,corrected,strict=True):
        base=resample(g,65)
        flags=[]
        stats={}
        f=corridor(volume,g,backend=field_backend)
        if f is None:
            flags.append("no corridor estimate")
            field=base.copy()
        else:
            field=resample(f.points,65)
            stats.update(field_uncertainty=float(np.max(f.spread)),
                         field_edge=float(np.max(f.edge_mass)),
                         field_cost=float(-f.log_support))
        if c is None:
            flags.append("no patch estimate")
            local=base.copy()
        else:
            local=resample(c.points,65)
            stats.update(dict(zip(correction.STATS,map(float,correction.summary(c)))))
        if f is None or c is None:
            result=base.copy()
        else:
            delta=float(norm(field-local).max())
            stats["peak_disagreement"]=delta
            if delta>4.:
                flags.append("path estimates differ by over 4 voxels")
            if stats["field_uncertainty"]>5. or stats["spread_max"]>3. or stats["escape_max"]>.02:
                flags.append("broad or off-center image response")
            result=.65*local+.35*field
        reach=float(decision.scores["reach_min"][a,b])
        length=float(decision.scores["distance"][a,b])
        if reach<.8:
            flags.append("short independent forecast")
        if length>192. or length<32.:
            flags.append("outside the usual gap range")
        result[[0,-1]]=left[a,1],right[b,1]
        if not np.all(np.isfinite(result)):
            raise ValueError("Nonfinite proposed path")
        if (result<0.).any() or (result>np.asarray(volume.shape)-1.).any():
            flags.append("path outside volume")
            result=base.copy()
        yield Bridge(int(a),int(b),float(decision.bounds.low[a,b]),float(decision.bounds.high[a,b]),
                     length,float(decision.scores["avg"][a,b]),reach,base,field,local,result,stats,flags)


def propose(image,left,right,limit=192,*,backend="numpy",model=MODEL,threshold=CUTOFF):
    """Connect strictly disjoint lists of Tip objects, returned in input order."""
    if not left or not right:
        return []
    keys=[x.key for x in (*left,*right)]
    if len(set(keys))!=len(keys):
        raise ValueError("Only one candidate tip per source in a review")
    if not 32<=limit<=384:
        raise ValueError("Use a maximum connection distance of 32–384 voxels")
    a,b=(np.stack([p.points for p in side]) for side in (left,right))
    labels=([p.family for p in left],[p.family for p in right])
    model=correction.load_model(model,backend,MODEL_SHA)
    tr,_=forecast(image,np.concatenate((a,b)),limit,backend)
    result=choose(a,b,tr,limit,family=labels,threshold=threshold)
    yield from reconstruct(image,a,b,tr,result,model)
