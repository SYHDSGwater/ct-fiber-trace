"""Accumulate motion normal to the local paper in a compact direction field.

A field of unoriented axes is not a global sheet coordinate. This estimates
a signed normal excursion along one proposed curve, with arbitrary overall
sign. Paper folds, a systematic tilt and label errors can all cause drift.
No mesh, page identity, other endpoint or ink information is used.
"""
from __future__ import annotations
from itertools import product

import numpy as np

from ctfiber.geometry import distances,interpolate,unit
from .continuation import check,LENGTH
from .strand import MissingCell,sample

SIDE = np.array([v for v in product((-1.,0.,1.),repeat=3) if any(v)])
CENTER = np.zeros((1,3))
GRID = np.vstack((CENTER,3.5*SIDE,8.*SIDE))
CHANNELS = ("s","strength","width","coherence","ax_z","ax_y","ax_x",
            "nz","ny","nx","near_z","near_y","near_x","far_z","far_y","far_x")
START = -24.
STRIDE = 2.


def stations(arm,line):
    """Use regular samples and the true terminal including a zero-length proposal."""
    arm,line = check(arm),check(line)
    if (arm.shape!=(9,3) or np.linalg.norm(arm[-1]-line[0])>.001 or
            distances(arm)[-1]<-START-.01 or distances(line)[-1]>LENGTH+.01):
        raise ValueError("Need a terminal history and a bounded proposal")
    x = np.vstack((arm[:-1],line))
    s = distances(x)
    s -= s[len(arm)-1]
    at = np.arange(START,s[-1]-1.e-6,STRIDE)
    at = np.append(at,s[-1])
    points = interpolate(x,s,at)
    direction = unit(interpolate(x,s,at+4.)-interpolate(x,s,at-4.))
    if np.min(np.linalg.norm(direction,axis=1))<.99:
        raise ValueError("Ambiguous direction")
    return at,points,direction


def pool(z,ref):
    """Magnitude records concentration. Do not suppress sign conflicts artificially."""
    agree = np.sum(z*ref[:,None],axis=-1)>=0.
    return np.mean(np.where(agree[...,None],z,-z),axis=1)


def measure(field,arm,line):
    at,p,h = stations(arm,line)
    for grid in (GRID,GRID[:27],CENTER):
        n = len(grid)
        try:
            y = sample(field,(p[:,None]+grid).reshape(-1,3),np.repeat(h,n,axis=0))
        except MissingCell:
            continue
        axes = y.normal.reshape(len(p),n,3)
        c = axes[:,0]
        near = pool(axes[:,1:27],c) if n>=27 else np.zeros_like(c)
        far = pool(axes[:,27:],c) if n>27 else np.zeros_like(c)
        a = np.column_stack((at,y.strength[::n],y.width[::n],y.coherence[::n],
                             y.tangent[::n],c,near,far))
        if a.shape!=(len(at),len(CHANNELS)) or not np.isfinite(a).all():
            raise ValueError("Invalid field evidence")
        # Keep full precision for station locations. Quantize only derived features.
        a[:,1:] = np.round(a[:,1:],6)
        return a
    return None


def orient(x):
    """Locally lift signs. Global sign has no meaning."""
    u = unit(x)
    if np.min(np.linalg.norm(u,axis=1))<.99:
        raise ValueError("Missing normals")
    same = np.sum(u[1:]*u[:-1],axis=1)>=0.
    return u*np.r_[1.,np.cumprod(np.where(same,1.,-1.))][:,None]


def accumulate(p,n):
    """Trapezoidal integral of the locally oriented normal along a 3-D path."""
    inc = np.sum(np.diff(p,axis=0)*.5*(n[1:]+n[:-1]),axis=1)
    return np.r_[0.,np.cumsum(inc)]


def moments(arm,line,data,weights=(.25,.5,.25),sigma=3.):
    """Return positions, local normal, signed excursion from the tip and raw signals."""
    at,p,h = stations(arm,line)
    a = np.asarray(data,float)
    w = np.asarray(weights,float)
    if (a.shape!=(len(at),len(CHANNELS)) or not np.isfinite(a).all()
            or np.max(np.abs(a[:,0]-at))>1.e-5):
        raise ValueError("Measurement stations disagree")
    if (w.shape!=(3,) or not np.isfinite(w).all() or w.min()<0.
            or w.sum()<=0. or not 0.<=sigma<=20.):
        raise ValueError("Invalid averaging kernel")
    part = a[:,7:].reshape(-1,3,3)
    raw = np.einsum("ijk,j->ik",part,w)
    use = np.linalg.norm(raw,axis=1)>.05
    vec = orient(np.where(use[:,None],raw,part[:,0]))
    if sigma:
        x = (at-at[:,None])/sigma
        smooth = np.exp(-.5*x*x)@vec
        vec = orient(smooth)
    drift = accumulate(p,vec)
    drift -= np.interp(0.,at,drift)
    return at,p,h,vec,drift,a
