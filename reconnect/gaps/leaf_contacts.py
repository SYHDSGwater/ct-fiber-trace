"""Check all tiles of a complete sheet for non-adjacent triangle contacts.

Uses the same separating axes and tolerance as the small-mesh screen. A
second broad phase on grid tiles bounds memory for long helical surfaces.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from . import crossing
from .surface_views import faces


@crossing.njit
def apart(i,j,lo,hi):
    for k in range(3):
        if lo[i,k]>hi[j,k]+crossing.EPS or lo[j,k]>hi[i,k]+crossing.EPS:
            return True
    return False


@crossing.njit
def adjacent(i,j,tri):
    for k in range(3):
        p = tri[i,k]
        if p==tri[j,0] or p==tri[j,1] or p==tri[j,2]:
            return True
    return False


@crossing.njit
def pairs(order,axis,start,rows,low,high,tri,lo,hi,positions,normals,edges,cap):
    found = []
    count = 0
    for u in range(len(order)):
        a = order[u]
        end = high[a,axis]+crossing.EPS
        for v in range(u,len(order)):
            b = order[v]
            if low[b,axis]>end:
                break
            if apart(a,b,low,high):
                continue
            for k in range(start[a],start[a+1]):
                i = rows[k]
                skip = False
                for idx in range(3):
                    if (lo[i,idx]>high[b,idx]+crossing.EPS or
                            low[b,idx]>hi[i,idx]+crossing.EPS):
                        skip = True
                        break
                if skip:
                    continue
                for m in range(k+1 if a==b else start[b],start[b+1]):
                    j = rows[m]
                    if apart(i,j,lo,hi) or adjacent(i,j,tri):
                        continue
                    count += 1
                    if count>cap:
                        raise ValueError("Check cost exceeds the candidate limit")
                    if crossing.overlaps(positions[i],positions[j],normals[i],normals[j],
                                         edges[i],edges[j]):
                        found.append((min(i,j),max(i,j)))
    return found,count


@dataclass
class Report:
    cross: set
    small: set
    close: set
    candidates: int

    def totals(self):
        return dict(intersections=len(self.cross),degenerate=len(self.small),
                    close=len(self.close),tested=int(self.candidates))


def inspect(points,spacing=4.,*,tile=5,cap=60000000):
    """Check the exact float32 vertices, using double for all projections."""
    p = np.asarray(points)
    if (p.ndim!=3 or p.shape[-1]!=3 or min(p.shape[:2])<2 or not np.isfinite(p).all()
            or p.dtype!=np.float32 or not 0.<spacing<=100. or type(tile)is not int or
            not 1<=tile<=32 or type(cap)is not int or cap<1):
        raise ValueError("Need a dense float32 surface and valid tiling")
    if not crossing.COMPILED and p.size>300000:
        raise RuntimeError("Install numba for full-size sheets")
    valid = np.ones(p.shape[:2],bool)
    tri = np.ascontiguousarray(faces(valid))
    xyz = np.ascontiguousarray(p.reshape(-1,3)[tri],float)
    lo,hi = xyz.min(1),xyz.max(1)
    edges = np.ascontiguousarray(np.roll(xyz,-1,axis=1)-xyz)
    n = np.cross(edges[:,0],edges[:,1])
    small = set(np.flatnonzero(np.linalg.norm(n,axis=1)<1.e-7).tolist())
    # Each triangle is assigned exactly once, by its top-left vertex.
    i,j = np.divmod(tri[:,0],valid.shape[1])
    stride = (valid.shape[1]-2)//tile+1
    label = (i//tile)*stride+j//tile
    rows = np.argsort(label,kind="stable")
    start = np.r_[0,np.cumsum(np.bincount(label))]
    if np.min(np.diff(start))<1:
        raise ArithmeticError("Missing tile")
    low = np.minimum.reduceat(lo[rows],start[:-1],axis=0)
    high = np.maximum.reduceat(hi[rows],start[:-1],axis=0)
    axis = int(np.argmax(np.ptp(low,axis=0)/np.maximum((high-low).mean(0),.01)))
    order = np.argsort(low[:,axis],kind="stable")
    hits,count = pairs(order,axis,start,rows,low,high,tri,lo,hi,xyz,n,edges,cap)
    cross = set(hits)
    if len(cross)!=len(hits):
        raise ArithmeticError("Repeated face pair")
    near = crossing.close(p.astype(float),valid,spacing)
    return Report(cross,small,near,count)


def compare(sheet):
    """Report counts only. A clean result does not certify layer identity."""
    step = sheet.domain.step
    a,b = [inspect(p,step)for p in (sheet.check().before,sheet.after)]
    fields = ("cross","small","close")
    result = dict(before=a.totals(),after=b.totals())
    for k in fields:
        before,after = getattr(a,k),getattr(b,k)
        result["added_"+k] = len(after-before)
        result["removed_"+k] = len(before-after)
    return result
