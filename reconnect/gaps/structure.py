"""Local structure tensors along a read-only proposed line.

Use integer differences of a byte image at two scales. Summation and
diagonalization are double precision. The largest eigenvector describes the
normal of a stack of locally parallel plates when that description is valid.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from ctfiber.geometry import distances,interpolate,unit
from .continuation import check,LENGTH
from .transport import accumulate,orient

# (sample grid step, standard deviations, binomial prefilter)
KERNELS = ((1,(3.,6.),False),(2,(6.,10.,16.),False),(3,(8.,14.,20.),True))
RADII = tuple(s for _,v,_ in KERNELS for s in v)
PAD = 40
TRI = np.triu_indices(3)


def locations(arm,x):
    a,x = check(arm),check(x)
    if (a.shape!=(9,3) or np.linalg.norm(x[0]-a[-1])>.001 or
            distances(a)[-1]<24.-.01 or distances(x)[-1]>LENGTH+.01):
        raise ValueError("Need at least 24 voxels of prior history and a bounded line")
    path = np.vstack((a[:-1],x))
    s = distances(path)
    s -= s[len(a)-1]
    at = np.r_[np.arange(-24.,s[-1]-1.e-6,4.),s[-1]]
    p = interpolate(path,s,at)
    v = unit(interpolate(path,s,at+6.)-interpolate(path,s,at-6.))
    return at,p,v


@lru_cache(maxsize=4)
def kernel(step,widths,blur):
    # Widths are nominal. Truncate all kernels to 1.7 times the largest width.
    r = int(round(1.7*max(widths)/step))
    margin = r+1+int(blur)
    if margin*step>PAD:
        raise ValueError("Padding too small")
    grid = np.indices((2*r+1,)*3,dtype=float)-r
    sq = (grid**2).sum(axis=0).ravel()*step**2
    w = np.exp(-.5*sq[None,:]/np.square(widths)[:,None])
    w[:,sq>(r*step)**2] = 0.
    return margin,w/w.sum(axis=1,keepdims=True)


def tensors(image,centers,step,widths,blur):
    radius,w = kernel(step,widths,blur)
    packed = []
    for i in range(0,len(centers),12):
        block = []
        for center in centers[i:i+12]:
            key = tuple(slice(int(j-radius*step),int(j+radius*step+1),step) for j in center)
            block.append(image[key])
        x = np.stack(block).astype(np.float32)
        if blur:
            for axis in range(1,4):
                z = np.moveaxis(x,axis,0)
                x = np.moveaxis(.25*(z[:-2]+z[2:])+.5*z[1:-1],0,axis)
        g = np.stack([(x[:,2:,1:-1,1:-1]-x[:,:-2,1:-1,1:-1]),
                      (x[:,1:-1,2:,1:-1]-x[:,1:-1,:-2,1:-1]),
                      (x[:,1:-1,1:-1,2:]-x[:,1:-1,1:-1,:-2])],axis=1)
        g = g.reshape(len(x),3,-1).astype(float)/(2.*step)
        packed.append(np.stack([(g[:,j]*g[:,k])@w.T
                                for j,k in zip(*TRI,strict=True)],axis=-1))
    return np.concatenate(packed,axis=0)


def measure(image,origin,arm,line):
    """Compute six coefficients per symmetric matrix. Never pad a missing face."""
    if image.dtype!=np.uint8 or image.ndim!=3:
        raise ValueError("Need an unsigned byte CT crop")
    t,p,h = locations(arm,line)
    centers = np.rint(p).astype(int)-np.asarray(origin,dtype=int)
    if (centers<PAD).any() or (centers>=np.asarray(image.shape)-PAD).any():
        return None
    return np.round(np.concatenate([tensors(image,centers,*params)
                                    for params in KERNELS],axis=1),7)


@dataclass
class Frame:
    t: np.ndarray
    points: np.ndarray
    heading: np.ndarray
    normal: np.ndarray
    drift: np.ndarray
    values: np.ndarray
    contrast: np.ndarray
    reliability: np.ndarray


def frame(arm,line,data,index=4,*,sigma=4.):
    t,p,h = locations(arm,line)
    coeff = np.asarray(data,float)
    if (coeff.shape!=(len(t),len(RADII),6) or not np.isfinite(coeff).all()
            or not 0<=index<len(RADII) or not 0<=sigma<=32):
        raise ValueError("Unexpected tensor bank")
    a = np.zeros((len(t),3,3))
    a[:,TRI[0],TRI[1]] = coeff[:,index]
    a[:,TRI[1],TRI[0]] = coeff[:,index]
    if sigma:
        w = np.exp(-.5*((t-t[:,None])/sigma)**2)
        a = np.einsum("ij,jkl->ikl",w/w.sum(axis=1,keepdims=True),a)
    values,vectors = np.linalg.eigh(a)
    q = orient(vectors[:,:,2])
    d = accumulate(p,q)
    d -= np.interp(0.,t,d)
    c = np.sqrt(np.maximum(0.,values.sum(axis=1)))
    r = (values[:,2]-values[:,1])/np.maximum(.0001,values[:,2])
    return Frame(t,p,h,q,d,values,c,r)
