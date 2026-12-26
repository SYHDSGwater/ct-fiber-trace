"""Conservative, review-only continuation beyond a neural confidence stop.

Preserve the official first pass point for point. A second run without
confidence stopping supplies a hypothesis, never a decision. A ridge walk
uses a separate public Lasagna prediction volume. It starts at the first
pass stop, not at a manually chosen target.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ctfiber.geometry import distances,interpolate
from .strand import sample,normalize,MissingCell

STATIONS = np.array([72.,48.,36.,24.,16.,12.,8.,4.,0.])
GRID = np.mgrid[-2:3,-2:3].reshape(2,-1).T
LENGTH = 224.
AGREE = 6.
BUFFER = 8.
MIN_ADD = 16.


def check(x):
    p = np.asarray(x,float)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.all(np.isfinite(p)):
        raise ValueError("Expected finite ZYX samples")
    return p


def stopped(x, length=LENGTH):
    line = check(x)
    s = distances(line)
    if s[-1]<=length:
        return line
    return np.vstack((line[s<length],interpolate(line,s,length)))


def at_tip(x):
    line = check(x)
    s = distances(line)
    if s[-1]<24.-1.e-5:
        raise ValueError("Need 24 voxels of observed history")
    return interpolate(line,s,np.maximum(0.,s[-1]-STATIONS))


def ridge_walk(field, arm, budget=LENGTH):
    """Forecast in the plane perpendicular to the predicted fiber axis.

    Work in L2 (approx. 9.6 micron) voxels. Each 4-voxel step uses one
    midpoint predictor and one 5 by 5 cross-section. Average offsets toward
    positive evidence, favoring proximity to the predicted center and width
    consistency. The orientations are axial, not directed.
    """
    arm = check(arm)
    if arm.shape!=(9,3) or not 0.<=budget<=LENGTH:
        raise ValueError("Invalid rollout arguments")
    p = arm[-1]
    h = normalize(p-arm[3])
    path = [p]
    if np.linalg.norm(h)<.99:
        return np.stack(path),"no heading"
    try:
        start = sample(field,arm[3:],h)
        normal = start.normal[-1]
        heading = normalize(.5*start.tangent[-1]+.5*h)
        mean = np.mean(start.width[:-1])
        count = 3.
        for _ in range(int(np.ceil(budget/4.))):
            half = sample(field,p+2.*heading,heading,normal)
            forward = normalize(.3*heading+.7*half.tangent[0])
            n = half.normal[0]
            height = normalize(n-np.sum(forward*n)*forward)
            across = np.cross(forward,height)
            if mean<.25 or min(np.linalg.norm(across),np.linalg.norm(heading))<.99:
                return stopped(path,budget),"no frame"
            offset = GRID[:,0,None]*(1.28*height)+GRID[:,1,None]*(1.6*across)
            x = sample(field,p+4.*forward+offset,forward,height)
            weights = np.exp(-.5*np.sum(GRID**2,axis=1)-6.*np.abs(x.width/mean-1.))
            weights *= (.008+x.strength)**2
            if weights.sum()<1.e-20:
                return stopped(path,budget),"unsupported width"
            weights /= weights.sum()
            d = normalize(4.*forward+weights@offset)
            if d@heading<.82:
                d = normalize(d+heading)
            if np.linalg.norm(d)<.99:
                return stopped(path,budget),"reversal"
            heading = normalize(.65*(weights@x.tangent)+.35*d)
            p = p+4.*d
            if (p<0.).any() or (p>np.asarray(field.shape)-1.).any():
                return stopped(path,budget),"outside"
            normal = weights@x.normal
            mean = (mean*count+weights@x.width)/(count+1.)
            count = min(count+1.,12.)
            path.append(p)
    except MissingCell as exc:
        return stopped(path,budget),str(exc)
    return stopped(path,budget),"budget"


def restart_walk(field, arm, accepted):
    """Recompute the previous 24 voxels through the accepted rollout."""
    a,b = check(arm),check(accepted)
    if a.shape!=(9,3) or np.linalg.norm(b[0]-a[-1])>.001:
        raise ValueError("History and first pass do not share a tip")
    taken = distances(b)[-1]
    if taken>=LENGTH-1.e-6:
        return b.copy(),"budget"
    history = a if taken<1.e-6 else at_tip(np.vstack((a[:-1],b)))
    tail,reason = ridge_walk(field,history,max(0.,LENGTH-taken))
    return np.vstack((b,tail[1:])),reason


@dataclass
class Extension:
    points: np.ndarray
    status: str
    added: float
    last_discrepancy: float | None
    peak_discrepancy: float | None


def extend(first, reason, second, witness, *, threshold=AGREE, buffer=BUFFER, blend=.5):
    """Offer a continuous prefix only, never resume after a disagreement."""
    x,y,z = map(check,(first,second,witness))
    if (not 0.<threshold<=32. or not 0.<=buffer<=32. or not 0.<=blend<=1. or
            np.linalg.norm(x[0]-y[0])>.001 or np.linalg.norm(x[0]-z[0])>.001):
        raise ValueError("Mismatched seeds or invalid comparison")
    def keep(status):
        return Extension(x.copy(),status,0.,None,None)
    if reason!="confidence":
        return keep("no confidence stop")
    a,b,c = map(distances,(x,y,z))
    used = a[-1]
    end = min(b[-1],c[-1],LENGTH)
    if end-used<MIN_ADD-1.e-6:
        return keep("too short")
    if np.linalg.norm(interpolate(y,b,used)-x[-1])>1. or np.linalg.norm(interpolate(z,c,used)-x[-1])>1.:
        return keep("different start at stop")
    at = 2.*np.arange(int(np.ceil(used/2.)),int(np.floor((end+1.e-6)/2.))+1)
    u,v = interpolate(y,b,at),interpolate(z,c,at)
    discrepancy = np.linalg.norm(u-v,axis=1)
    failures = np.flatnonzero(discrepancy>threshold)
    last = len(at)-1
    state = "available span"
    if len(failures):
        last = int(failures[0])-1-int(np.ceil(buffer/2.))
        state = "disagreement"
    if last<0 or at[last]-used<MIN_ADD-1.e-6:
        return keep("early disagreement")
    picks = np.flatnonzero((at>used+.5)&(at<=at[last]))
    t = np.clip((at[picks]-used)/MIN_ADD,0.,1.)
    weight = blend*(t*t*(3.-2.*t))[:,None]
    add = u[picks]+(v[picks]-u[picks])*weight
    path = stopped(np.vstack((x,add)))
    if not np.array_equal(path[:len(x)],x):
        raise ValueError("Original pre-stop geometry changed")
    total = distances(path)[-1]-used
    if total<MIN_ADD-1.:
        return keep("short blended span")
    return Extension(path,state,float(total),float(discrepancy[last]),
                     float(discrepancy[:last+1].max()))
