"""Distances to a fixed pair of triangles on a helical mesh."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def dot(a,b):
    return np.einsum("ij,ij->i",a,b)


def segment_sq(q,a,b):
    v,r = b-a,q-a
    t = np.clip(dot(r,v)/np.maximum(dot(v,v),1.e-30),0.,1.)
    x = r-t[:,None]*v
    return dot(x,x)


def triangle_sq(q,a,b,c):
    """Distance to the closest edge or to the orthogonal projection inside."""
    x,y,v = b-a,c-a,q-a
    xx,yy,xy,xv,yv = dot(x,x),dot(y,y),dot(x,y),dot(x,v),dot(y,v)
    det = xx*yy-xy*xy
    good = det>np.maximum(1.e-24,1.e-12*xx*yy)
    safe = np.where(good,det,1.)
    p = (xv*yy-xy*yv)/safe
    r = (yv*xx-xy*xv)/safe
    inside = good&(p>=0.)&(r>=0.)&(p+r<=1.)
    w = v-p[:,None]*x-r[:,None]*y
    outside = np.minimum.reduce([segment_sq(q,a,b),segment_sq(q,b,c),segment_sq(q,c,a)])
    return np.where(inside,dot(w,w),outside)


@dataclass
class Locations:
    """Unique indices and barycentric weights of the original correspondences."""
    lattice: np.ndarray
    index: np.ndarray
    weights: np.ndarray
    start: float = 1850.
    step: float = 4.
    angular: int = 1536

    def vertices(self,pitch):
        if not np.isfinite(pitch) or pitch<=0.:
            raise ValueError("Expected positive pitch")
        i,j = self.lattice.T
        z = self.start+self.step*i
        u = j/float(self.angular)
        angle = (u-np.rint(u))*2.*np.pi
        y = np.column_stack([z,pitch*u*np.sin(angle),pitch*u*np.cos(angle)])
        return y.astype(np.float32)

    def measure(self,positions,reference):
        if (positions.shape!=(len(self.lattice),3) or reference.shape!=(len(self.index),3)
                or not np.isfinite(positions).all() or not np.isfinite(reference).all()):
            raise ValueError("Invalid positions or correspondences")
        v = positions[self.index].astype(float)
        surface = np.einsum("ij,ijk->ik",self.weights,v)
        dist = np.linalg.norm(surface-reference,axis=1)
        a,b,c,d = np.moveaxis(v,1,0)
        other = np.sqrt(np.minimum(triangle_sq(reference,a,b,d),triangle_sq(reference,a,c,d)))
        if (np.any(other>dist+1.e-5) or not np.isfinite(other).all()
                or not np.isfinite(dist).all()):
            raise ArithmeticError("Inconsistent distances to facets")
        return surface,dist,other


def locate(z,u,*,start=1850.,step=4.,angular=1536):
    """The cells have a lower-left to upper-right diagonal in both indices."""
    z,u = np.asarray(z,float),np.asarray(u,float)
    if (z.ndim!=1 or z.shape!=u.shape or not z.size or not np.isfinite(z).all()
            or not np.isfinite(u).all() or np.any(u<=0.)
            or not np.isfinite(start) or not 0.<step<=512.
            or type(angular) is not int or not 8<=angular<=32768):
        raise ValueError("Bad sampling frame")
    coord = np.column_stack(((z-start)/step,u*angular))
    if np.max(abs(coord))>2**30:
        raise ValueError("Locations outside index range")
    ij = np.floor(coord).astype(np.int64)
    f,g = (coord-ij).T
    weights = np.column_stack((1.-np.maximum(f,g),np.maximum(g-f,0.),
                               np.maximum(f-g,0.),np.minimum(f,g)))
    if not np.allclose(weights.sum(1),1.,rtol=0.,atol=1.e-12) or np.any(weights<0.):
        raise ArithmeticError("Invalid triangle weights")
    corners = ij[:,None,:]+np.asarray([(0,0),(0,1),(1,0),(1,1)])[None,:,:]
    lattice,inv = np.unique(corners.reshape(-1,2),axis=0,return_inverse=True)
    return Locations(lattice,inv.reshape(-1,4),weights,start,step,angular)
