"""Geometry, one-sided, and common-workload controls without answer keys."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ctfiber.geometry import unit,distances,interpolate
from .exclusion import exclusive
from .profiles import features,norm
from .scores import cost,weights


def negative(n):
    return np.full(n,-1,int)


def top(d):
    n,m=d.shape
    out=negative(n)
    if n and m:
        rows=np.arange(n)
        j=np.argmin(d,axis=1)
        ok=np.isfinite(d[rows,j])
        out[ok]=j[ok]
    return out


def mutual(d):
    j=top(d)
    i=top(d.T)
    selected=np.flatnonzero(j>=0)
    j[selected[i[j[selected]]!=selected]]=-1
    return j


def fixed_count(d,k):
    """Global min cost for exactly k real pairs via unmatched dummy rows and columns."""
    n,m=d.shape
    if not 0<=k<=min(n,m):
        raise ValueError("Invalid number of requested pairs")
    out=negative(n)
    if k:
        a=np.zeros((n+m-k,n+m-k))
        a[:n,:m]=d
        a[n:,m:]=np.inf
        i,j=linear_sum_assignment(a)
        keep=(i<n)&(j<m)
        if keep.sum()!=k:
            raise ArithmeticError("Incorrect assignment size")
        out[i[keep]]=j[keep]
    return out


def maximum(w):
    n,m=w.shape
    picks=negative(n)
    if not n or not m:
        return picks
    score=np.zeros((n,m+n))
    score[:,:m]=np.log(np.maximum(w,1.e-200))
    i,j=linear_sum_assignment(score,maximize=True)
    take=(j<m)&(score[i,j]>0.)
    picks[i[take]]=j[take]
    return picks


def greedy(w,minimum=9.):
    n,m=w.shape
    out=negative(n)
    used=np.zeros(m,bool)
    i,j=np.nonzero(w>=minimum)
    for k in np.argsort(-w[i,j],kind="stable"):
        a,b=i[k],j[k]
        if out[a]<0 and not used[b]:
            out[a]=b
            used[b]=True
    return out


def independent(w,threshold=.90):
    frac=w/(1.+np.maximum(w.sum(axis=1,keepdims=True),w.sum(axis=0)))
    i,j=np.nonzero(frac>=threshold)
    if len(np.unique(i))!=len(i) or len(np.unique(j))!=len(j):
        raise RuntimeError("Independent selection not unique")
    out=negative(len(w))
    out[i]=j
    return out


def geometry(a,b,limit):
    """Use the two secants at the same gap-facing tips as the CT methods."""
    p=a[:,1]
    q=b[:,1]
    h=unit(p-a[:,0])[:,None]
    k=unit(b[:,0]-q)[None]
    chord=q[None]-p[:,None]
    d=unit(chord)
    l=norm(chord)
    valid=(l>=8.)&(l<=limit)
    # Hermite bending integrated over unit time, divided by squared span.
    bend=3*norm(h+k-2*d)**2+norm(h-k)**2
    # Distance on the opposite transverse plane from a ray. A backward
    # ray stops immediately. Limit extrapolation to the common budget.
    def ray(direct):
        cosine=np.sum(direct*d,axis=2)
        scale=np.where(cosine>0,np.minimum(l/np.maximum(cosine,1e-8),limit),0.)
        return norm(chord-scale[:,:,None]*direct)
    linear=.5*(ray(h)+ray(k))
    return {title:np.where(valid,score,np.inf)
            for title,score in [("nearest",l),("bend",bend),("ray",linear)]}


def cubic(a,b,n=129):
    t=np.linspace(0.,1.,n)[:,None]
    p,q=a[1],b[1]
    length=np.linalg.norm(q-p)
    h=unit(p-a[0])*length
    k=unit(b[0]-q)*length
    return p+(q-p)*(3*t**2-2*t**3)+h*t*(1-t)**2-k*t**2*(1-t)


def plane_clip(ends,tracks,axis,width,nleft):
    """Clip at the first crossing only. Repeated points stand for stopping."""
    out=tracks.copy()
    directions=np.where(np.arange(len(ends))<nleft,1,-1)
    for i,(stub,tr,sign) in enumerate(zip(ends,tracks,directions)):
        h=(tr[:,axis]-stub[1,axis])*sign
        idx=np.flatnonzero(h>=width)
        if len(idx):
            k=int(idx[0])
            if not k:
                raise ArithmeticError("Invalid starting position")
            f=(width-h[k-1])/max(1e-9,float(h[k]-h[k-1]))
            out[i,k:]=tr[k-1]+f*(tr[k]-tr[k-1])
    return out


def paired(f,count,stem="ct",*,extended=False):
    d=cost(f,"average")
    d=np.where(np.isfinite(d)&(f["distance"]>=8.),d,np.inf)
    w=weights(f,"average")
    w[f["distance"]<8.]=0.
    bb=exclusive(w)
    pred={stem+"_top":top(d),stem+"_fixed":fixed_count(d,count),
          stem+"_mutual":mutual(d),stem+"_p90":bb.select(.90)}
    if extended:
        for value in [.60,.75,.95,.99]:
            pred[stem+"_p"+str(int(value*100))]=bb.select(value)
        pred.update({stem+"_greedy":greedy(w),stem+"_independent":independent(w),
                     stem+"_map":maximum(w)})
        one=cost(f,"one")
        one=np.where(np.isfinite(one)&(f["distance"]>=8.),one,np.inf)
        pred.update({"one_top":top(one),"one_fixed":fixed_count(one,count),
                     "one_mutual":mutual(one),"one_p90":exclusive(weights(f,"one")).select(.90)})
    return pred


def primary(a,b,tracks,limit,selected,clip=None,*,extended=True):
    count=int(np.sum(selected>=0))
    pred={"main":selected}
    for name,d in geometry(a,b,limit).items():
        pred.update({name+"_top":top(d),name+"_mutual":mutual(d),
                     name+"_fixed":fixed_count(d,count)})
    f=features(a,b,tracks,limit)
    pred.update(paired(f,count,extended=extended))
    if not np.array_equal(pred["ct_p90"],selected):
        raise ValueError("Different decision from frozen cache")
    if clip is not None:
        pred.update(paired(features(a,b,clip,limit),count,"ctclip"))
    return pred
