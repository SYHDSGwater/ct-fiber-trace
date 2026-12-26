"""March from one observed terminal in a compact Lasagna direction field.

The direction and sheet normal channels encode axes. Align their signs *at
the voxel corners*, then average and normalize. A missing block is not air.
All point arrays in this module use ZYX coordinates at the array level.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import numpy as np

OFFSETS = np.array(list(product([0,1],repeat=3)),dtype=np.int64)
POWERS = np.array([2**32,2**16,1],dtype=np.int64)


class MissingCell(Exception):
    """A requested interpolation stencil is outside the stored data."""


def normalize(x):
    return x / np.maximum(1.e-10,np.linalg.norm(x,axis=-1,keepdims=True))


def decode(xy):
    """Decode the positive-Z hemisphere. Handle quantization near the equator."""
    xy = (np.asarray(xy,float)-128.)/127.
    z = np.sqrt(np.maximum(0.,1.-np.sum(xy**2,axis=-1)))
    return normalize(np.stack((z,xy[...,1],xy[...,0]),axis=-1))


def fetch(source, voxels):
    loc = voxels.reshape(-1,3)
    shape = np.asarray(source.shape)
    if (loc<0).any() or (loc>=shape).any():
        raise MissingCell("outside")
    low = loc.min(0)//64
    if np.all(low==loc.max(0)//64):
        data = source.cached(tuple(map(int,low)))
        if data is None:
            raise MissingCell("absent")
        a,b,c = (loc-low*64).T
        values = data[:,a,b,c].T
    else:
        keys = (loc//64)@POWERS
        values = np.empty((len(loc),6),np.uint8)
        for k in np.unique(keys):
            use = np.flatnonzero(keys==k)
            group = loc[use[0]]//64
            tile = source.cached(tuple(map(int,group)))
            if tile is None:
                raise MissingCell("absent")
            a,b,c = (loc[use]-group*64).T
            values[use] = tile[:,a,b,c].T
    return values.reshape(*voxels.shape[:-1],6)


def align(corners,w,reference):
    if reference is None:
        ref = corners[np.arange(len(corners)),w.argmax(axis=1)]
    else:
        ref = np.broadcast_to(reference,(len(corners),3))
    same = np.sum(corners*ref[:,None],axis=-1)>=0.
    vec = np.einsum("ij,ijk->ik",np.where(same,w,-w),corners)
    return normalize(vec),np.linalg.norm(vec,axis=1)


@dataclass
class Samples:
    tangent: np.ndarray
    normal: np.ndarray
    strength: np.ndarray
    width: np.ndarray
    coherence: np.ndarray


def sample(source, points, heading, normal=None):
    v = np.asarray(points,float).reshape(-1,3)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError("Bad interpolation positions")
    origin = np.floor(v).astype(np.int64)
    r = v-origin
    raw = fetch(source,origin[:,None]+OFFSETS)
    w = np.prod(np.where(OFFSETS[None]>0,r[:,None],1.-r[:,None]),axis=-1)
    t,consistency = align(decode(raw[...,1:3]),w,heading)
    n,_ = align(decode(raw[...,4:6]),w,normal)
    signals = np.einsum("ij,ijk->ik",w,raw[...,[0,3]])
    return Samples(t,n,signals[:,0]/255.,signals[:,1]/4.,consistency)


def axis_walk(source, arm, budget=224., step=2.):
    """Midpoint integration of the oriented compact fiber axis, no fits."""
    if not (0.<budget<=512. and .25<=step<=8.):
        raise ValueError("Invalid marching budget")
    p = np.asarray(arm[-1],float)
    h = normalize(p-arm[3])
    line = [p]
    traveled = 0.
    status = "limit"
    while traveled<budget-1.e-8:
        ds = min(step,budget-traveled)
        try:
            first = sample(source,p,h)
            middle = sample(source,p+.5*ds*first.tangent[0],first.tangent[0])
        except MissingCell as exc:
            status = str(exc)
            break
        k = middle.tangent[0]
        if np.linalg.norm(k)<.99:
            status = "ambiguous"
            break
        x = p + ds*k
        if (x<0).any() or (x>np.asarray(source.shape)-1.).any():
            status = "outside"
            break
        p,h = x,k
        line.append(p)
        traveled += ds
    return np.stack(line),status
