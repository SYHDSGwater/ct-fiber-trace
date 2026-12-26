"""Exploratory follow-up for overlapping runs of automated fiber tracing.

The primary benchmark does not use this option. Each group is a complete-link
set of closely overlapping terminal intervals. Partners compete as groups.
No fragment is overwritten, concatenated or discarded from the source.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from ctfiber.geometry import distances,interpolate,unit,resample
from .profiles import features,norm
from .scores import weights
from .exclusion import Bounds,exclusive
from .engine import Decisions,CUTOFF


def project(points,line):
    """Return continuous projection errors and arclengths for a small point set."""
    p=np.asarray(line,float)
    delta=np.diff(p,axis=0)
    d2=np.einsum("ij,ij->i",delta,delta)
    at=distances(p)
    offset=np.asarray(points,float)[:,None]-p[:-1]
    dot=np.einsum("qnk,nk->qn",offset,delta)
    t=np.clip(dot/np.maximum(1.e-15,d2),0.,1.)
    d=norm(offset-t[...,None]*delta)
    k=d.argmin(1)
    i=np.arange(len(d))
    return d[i,k],at[k]+np.sqrt(d2[k])*t[i,k]


def similar(a,b):
    """Near-coincident last 24 voxels after allowing one trace to end earlier."""
    if a.family!=b.family or np.linalg.norm(a.points[1]-b.points[1])>16.:
        return False
    ha,hb=[unit(v.points[1]-v.points[0]) for v in (a,b)]
    if ha@hb<.94:
        return False
    if (b.points[1]-a.points[1])@(ha+hb)<0:
        a,b=b,a
    # Project the shorter reach onto the longer one in reverse tip order.
    p=a.observed()[::-1]
    q=b.observed()[::-1]
    s=np.linspace(0,24,9)
    u=interpolate(p,distances(p),s)
    r=distances(q)
    q=q[:max(2,np.searchsorted(r,44.)+1)]
    err,where=project(u,q)
    return bool(np.max(err)<=1.5 and np.mean(err)<=.9 and
                np.all(np.diff(where)>=.8) and abs(where[-1]-where[0]-24.)<=2.)


def clusters(tips):
    if not tips:
        return []
    near=cKDTree([t.points[-1] for t in tips]).query_pairs(16.)
    adjacency=[set() for _ in tips]
    for i,j in sorted(near):
        if similar(tips[i],tips[j]):
            adjacency[i].add(j)
            adjacency[j].add(i)
    groups=[]
    for i in sorted(range(len(tips)),key=lambda k:tips[k].name):
        for g in groups:
            if all(j in adjacency[i] for j in g):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def pooled(a,b,tracks,limit,left,right):
    """Marginalize a uniform unknown representative before assigning groups."""
    ga,gb=clusters(left),clusters(right)
    f=features(a,b,tracks,limit)
    w=weights(f,"average")
    w[f["distance"]<8.]=0.
    mat=np.zeros((len(ga),len(gb)))
    chosen={}
    if len(left)!=len(a) or len(right)!=len(b) or not 8<=limit<=384:
        raise ValueError("Unexpected source banks")
    for i,ai in enumerate(ga):
        for j,bj in enumerate(gb):
            tags=(left[ai[0]].family,right[bj[0]].family)
            if tags[0] and tags[1] and tags[0]!=tags[1]:
                continue
            sub=w[np.ix_(ai,bj)]
            mat[i,j]=sub.mean()
            k,m=np.unravel_index(np.argmax(sub),sub.shape)
            chosen[i,j]=(ai[k],bj[m])
    interval=exclusive(mat)
    selected=interval.select(CUTOFF)
    # Expose one reviewable realization per selected pair. The reported mass
    # pertains to the group, never the identity of the chosen individual trace.
    low,high=np.zeros_like(w),np.zeros_like(w)
    match=np.full(len(a),-1,int)
    refs={}
    for i,j in enumerate(selected):
        if j<0:
            continue
        x,y=chosen[i,j]
        low[x,y],high[x,y]=interval.low[i,j],interval.high[i,j]
        match[x]=y
        refs[x,y]=ga[i],gb[j]
    return Decisions(Bounds(low,high),f,match),refs,ga,gb


def covered(line,a,b,neighbors,tolerance=4.):
    """Flag any existing line tracking all five interior probes and both stubs.

    A warning is evidence of spatial overlap only. A manually hidden excursion,
    or a dense bundle, can still produce a misleading projection.
    """
    marks=np.vstack((a[0],resample(line,7),b[0]))
    for name,path in neighbors:
        v=np.asarray(path,float)
        if np.any(v.max(0)<marks.max(0)-tolerance) or np.any(v.min(0)>marks.min(0)+tolerance):
            continue
        d,s=project(marks,v)
        if d.max()<=tolerance and (np.all(np.diff(s)>=-1.) or np.all(np.diff(s)<=1.)):
            return name
    return None


def review_groups(image,left,right,limit,backend,source_factory,stats):
    """Optional overlapping-run workflow. Retain ambiguous evidence for human review."""
    from . import engine
    stats["group_repeats"]=True
    stats["covered"]=[]
    stats["representatives"]=[]
    if not left or not right:
        return []
    a,b=[np.stack([tip.points for tip in g]) for g in (left,right)]
    tracks,_=engine.forecast(image,np.concatenate((a,b)),limit,backend)
    decision,refs,ga,gb=pooled(a,b,tracks,limit,left,right)
    stats["left_groups"],stats["right_groups"]=len(ga),len(gb)
    model=engine.correction.load_model(engine.MODEL,backend,engine.MODEL_SHA)
    candidates=list(engine.reconstruct(image,a,b,tracks,decision,model))
    if not candidates:
        return []
    active={k:True for k in range(len(candidates))}
    for old in source_factory():
        old_points=old.points
        for k in tuple(active):
            c=candidates[k]
            tags=(left[c.i].family,right[c.j].family)
            if old.family and any(tag and tag!=old.family for tag in tags):
                continue
            if covered(c.line,a[c.i],b[c.j],[(old.key,old_points)]) is not None:
                stats["covered"].append(dict(left=left[c.i].name,right=right[c.j].name,existing=old.key))
                del active[k]
        if not active:
            break
    result=[]
    for k in active:
        c=candidates[k]
        u,v=refs[c.i,c.j]
        c.group_sources=[[left[i].name for i in u],[right[j].name for j in v]]
        if len(u)>1 or len(v)>1:
            c.flags.append(f"Group match across {len(u)} and {len(v)} overlapping ends. Check representative IDs.")
        stats["representatives"].append(dict(left=left[c.i].name,right=right[c.j].name,
                                              sizes=[len(u),len(v)]))
        result.append(c)
    return result
