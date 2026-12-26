"""Screen a fixed tifxyz triangulation in the actual stored precision.

Sweep overlapping bounding boxes. Use separating axes for closed
triangles without a shared vertex. Include in-plane axes to separate
coplanar triangles. Near-degenerate faces and distances at roundoff
require caution. This is a conservative review screen, not a proof
that a sheet is embedded, or that it is on the intended winding.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.spatial import cKDTree
from .surface_views import faces

try:
    from numba import njit
    COMPILED = True
except ImportError:
    COMPILED = False
    def njit(f):
        return f

EPS = 1.e-6


@njit
def separates(a,b,x,y,z):
    """Interval test in a direction, normalized by its length."""
    d = x*x+y*y+z*z
    if d<=1.e-26:
        return False
    tol = EPS*sqrt(d)
    # Subtract the first point before projection to keep differences local.
    low,high = 0.,0.
    lo,hi = np.inf,-np.inf
    for j in range(3):
        r = ((a[j,0]-a[0,0])*x+(a[j,1]-a[0,1])*y+(a[j,2]-a[0,2])*z)
        low,high = min(r,low),max(r,high)
        u = ((b[j,0]-a[0,0])*x+(b[j,1]-a[0,1])*y+(b[j,2]-a[0,2])*z)
        lo,hi = min(u,lo),max(u,hi)
    return high+tol<lo or hi+tol<low


@njit
def cross_test(a,b,u,v):
    return separates(a,b,u[1]*v[2]-u[2]*v[1],
                     u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])


@njit
def overlaps(a,b,na,nb,ea,eb):
    if separates(a,b,na[0],na[1],na[2]) or separates(a,b,nb[0],nb[1],nb[2]):
        return False
    for i in range(3):
        if cross_test(a,b,na,ea[i]) or cross_test(a,b,nb,eb[i]):
            return False
        for j in range(3):
            if cross_test(a,b,ea[i],eb[j]):
                return False
    return True


@njit
def sweep(order,axis,tri,lo,hi,xyz,normals,edges,limit):
    # Keep pairs of face IDs reproducible even when the sweep order changes.
    pairs = []
    count = 0
    for t in range(len(order)):
        i = order[t]
        h = hi[i,axis]+EPS
        for u in range(t+1,len(order)):
            j = order[u]
            if lo[j,axis]>h:
                break
            if (lo[i,0]>hi[j,0]+EPS or lo[j,0]>hi[i,0]+EPS or
                    lo[i,1]>hi[j,1]+EPS or lo[j,1]>hi[i,1]+EPS or
                    lo[i,2]>hi[j,2]+EPS or lo[j,2]>hi[i,2]+EPS):
                continue
            # Adjacent triangles share points by construction.
            same = False
            for k in range(3):
                q = tri[j,k]
                if q==tri[i,0] or q==tri[i,1] or q==tri[i,2]:
                    same = True
                    break
            if same:
                continue
            count += 1
            if count>limit:
                raise ValueError("Grid too tangled for the contact check")
            if overlaps(xyz[i],xyz[j],normals[i],normals[j],edges[i],edges[j]):
                pairs.append((min(i,j),max(i,j)))
    return pairs


def fallback(order,axis,tri,lo,hi,xyz,normals,edges,limit):
    """Vectorized broad phase when Numba is unavailable."""
    low = lo[order,axis]
    end = np.searchsorted(low,hi[order,axis]+EPS,side="right")
    pairs = []
    count = 0
    for t,i in enumerate(order):
        block = order[t+1:end[t]]
        ok = np.all((lo[block]<=hi[i]+EPS)&(lo[i]<=hi[block]+EPS),axis=1)
        cand = block[ok]
        same = np.any(tri[cand,:,None]==tri[i],axis=(1,2))
        for j in cand[~same]:
            count += 1
            if count>limit:
                raise ValueError("Grid too tangled for the contact check")
            if overlaps(xyz[i],xyz[j],normals[i],normals[j],edges[i],edges[j]):
                pairs.append((min(i,j),max(i,j)))
    return pairs


def intersections(points,tri,*,compiled=True):
    if len(tri)==0:
        return set(),set()
    xyz = np.ascontiguousarray(points.reshape(-1,3)[tri],float)
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite vertices")
    lo,hi = xyz.min(1),xyz.max(1)
    edges = np.ascontiguousarray(np.roll(xyz,-1,axis=1)-xyz)
    normals = np.cross(edges[:,0],edges[:,1])
    small = set(np.flatnonzero(np.linalg.norm(normals,axis=1)<1.e-7).tolist())
    axis = int(np.argmax(np.ptp(lo,axis=0)/np.maximum((hi-lo).mean(0),.01)))
    order = np.argsort(lo[:,axis],kind="stable")
    fn = sweep if compiled and COMPILED else fallback
    pairs = fn(order,axis,np.ascontiguousarray(tri),lo,hi,xyz,normals,edges,3000000)
    return set(pairs),small


def close(points,valid,spacing):
    indices = np.flatnonzero(valid)
    if len(indices)<2:
        return set()
    q = cKDTree(points[valid]).query_pairs(.70*float(spacing),output_type="ndarray")
    a = indices[q]
    i,j = np.unravel_index(a,valid.shape)
    far = np.maximum(abs(i[:,0]-i[:,1]),abs(j[:,0]-j[:,1]))>3
    return {tuple(x) for x in a[far].tolist()}


def stored(points,valid):
    """A power-of-two level multiplier preserves these float32 comparisons."""
    p = np.asarray(points)
    if (valid.ndim!=2 or valid.dtype!=bool or p.shape!=valid.shape+(3,) or
            valid.size>10**6 or not np.isfinite(p[valid]).all() or
            (abs(p[valid])>1.e8).any()):
        raise ValueError("Unexpected grid support")
    return np.where(valid[...,None],p,0.).astype(np.float32).astype(float)


@dataclass
class Screen:
    xyz: np.ndarray
    cross: set
    degenerate: set
    near: set

    @classmethod
    def inspect(cls,p,v,spacing,tri):
        if not np.isfinite(spacing) or not 0.<spacing<=100.:
            raise ValueError("Invalid vertex spacing")
        x = stored(p,v)
        cross,degenerate = intersections(x,tri)
        return cls(x,cross,degenerate,close(x,v,spacing))


def added(before,after,tri):
    """Report new contacts even if a different old contact was removed."""
    new = after.cross-before.cross
    degenerate = after.degenerate-before.degenerate
    close = after.near-before.near
    bad = np.zeros(before.xyz.shape[:2],bool)
    if new:
        bad.flat[tri[np.asarray(list(new),int)].ravel()] = True
    if degenerate:
        bad.flat[tri[np.asarray(list(degenerate),int)].ravel()] = True
    if close:
        bad.flat[np.asarray(list(close),int).ravel()] = True
    report = dict(cross_before=len(before.cross),cross_after=len(after.cross),new_cross=len(new),
                  degenerate_before=len(before.degenerate),degenerate_after=len(after.degenerate),
                  new_degenerate=len(degenerate),near_before=len(before.near),
                  near_after=len(after.near),new_near=len(close))
    return bad,report


def compare(before,after,valid,spacing):
    tri = faces(valid)
    start = Screen.inspect(before,valid,spacing,tri)
    end = Screen.inspect(after,valid,spacing,tri)
    return added(start,end,tri)
