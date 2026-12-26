"""Flag weak raw CT support and interior darkening on a matched mesh pair."""
from __future__ import annotations

from itertools import product
import numpy as np
from scipy.ndimage import label

THRESHOLD = 48
ENDPOINT = 64
STEPS = 8


def profile(before,after,reader):
    """Nearest CT center, exact 3 × 3 × 3 mean, including both endpoints."""
    if (before.shape!=after.shape or before.ndim!=2 or before.shape[1]!=3 or
            not len(before) or not np.isfinite(before).all() or not np.isfinite(after).all()):
        raise ValueError("Need corresponding finite points")
    t = np.linspace(0.,1.,STEPS+1)
    p = np.rint(before[:,None,:]*(1.-t[None,:,None])+after[:,None,:]*t[None,:,None]).astype(int)
    a,b = p.min((0,1))-1,p.max((0,1))+1
    if a.min()<0 or (b>=reader.shape).any():
        raise ValueError("Insufficient CT around a vertex")
    if np.prod(b-a+1)>256**3:
        if len(before)==1:
            raise ValueError("Displacement exceeds the supported range")
        mid = len(before)//2
        return np.vstack([profile(before[s],after[s],reader)
                          for s in (slice(0,mid),slice(mid,None))])
    block = reader.box(a,b)
    if block.shape!=tuple(b-a+1) or block.dtype!=np.uint8:
        raise ValueError("Incorrect volume crop")
    z,y,x = np.moveaxis(p-a,-1,0)
    total = np.zeros(z.shape,dtype=np.int32)
    for i,j,k in product(range(-1,2),repeat=3):
        total += block[z+i,y+j,x+k]
    return (total/27.).astype(np.float32)


def measure(sheet,reader,progress=None):
    sheet.check()
    h,w = sheet.domain.shape
    out = np.empty((h,w,STEPS+1),np.float32)
    for i in range(0,h,18):
        for j in range(0,w,36):
            sl = np.s_[i:i+18,j:j+36]
            a,b = sheet.before[sl],sheet.after[sl]
            out[sl] = profile(a.reshape(-1,3),b.reshape(-1,3),reader).reshape(out[sl].shape)
        if progress is not None:
            progress(min(i+18,h),h)
    return out


def component(mask,merit):
    """Most extreme vertex in the largest four-connected component. First wins ties."""
    labels,n = label(mask)
    if not n:
        return 0,None
    sizes = np.bincount(labels.ravel())[1:]
    group = int(sizes.argmax())
    index = int(np.argmax(np.where(labels==group+1,merit,-np.inf)))
    return int(sizes[group]),index


def flags(x):
    if (x.ndim!=3 or x.shape[-1]!=STEPS+1 or not x.size or not np.isfinite(x).all()
            or x.min()<0. or x.max()>255.):
        raise ValueError("Unexpected CT profiles")
    a,b = x[:,:,0],x[:,:,-1]
    low = x[:,:,1:-1].min(-1)
    dark0,dark1 = a<THRESHOLD,b<THRESHOLD
    lost,gained = ~dark0&dark1,dark0&~dark1
    dip = (np.minimum(a,b)>=ENDPOINT)&(low<THRESHOLD)
    return dark0,dark1,lost,gained,dip


def summarize(x,motion):
    if motion.shape!=x.shape[:2] or not np.isfinite(motion).all() or motion.min()<0.:
        raise ValueError("Invalid motion")
    dark0,dark1,lost,gained,dip = flags(x)
    a,b = x[:,:,0],x[:,:,-1]
    size0,idx0 = component(lost,a-b)
    size1,idx1 = component(gained,b-a)
    candidates = [("Becomes dark",idx0),("Becomes brighter",idx1),
                  ("Largest movement",int(motion.argmax()))]
    if dip.any():
        v = x[:,:,1:-1].min(axis=-1)
        candidates.append(("Dark between bright endpoints",int(np.argmin(np.where(dip,v,np.inf)))))
    selected = [(key,tuple(map(int,np.unravel_index(n,motion.shape))))
                for key,n in candidates if n is not None]
    count = lambda z:int(np.count_nonzero(z))
    result = dict(vertices=int(motion.size),threshold=THRESHOLD,endpoint=ENDPOINT,
                  before=count(dark0),after=count(dark1),
                  before_fraction=float(dark0.mean()),after_fraction=float(dark1.mean()),
                  became_dark=count(lost),became_bright=count(gained),interior_dip=count(dip),
                  largest_darkening=size0,largest_brightening=size1)
    if result["after"]-result["before"]!=result["became_dark"]-result["became_bright"]:
        raise ArithmeticError("Inconsistent transition totals")
    return result,selected
