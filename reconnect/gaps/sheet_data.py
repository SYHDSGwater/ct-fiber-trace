"""Intensity and differential geometry for a regular masked tifxyz-like grid.

All coordinates entering this module must already be ZYX in CT voxels.
The sampler accepts a 3-D Zarr array or a compatible slice reader. It
reads only neighborhoods of the requested interpolation sites.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter,distance_transform_edt

from ctfiber.geometry import unit
from .patch_grid import MAXIMUM,SHIFT,image_sample


def differential(points,valid,axis):
    step = np.diff(points,axis=axis)
    low = (slice(None,-1),slice(None)) if axis==0 else (slice(None),slice(None,-1))
    high = (slice(1,None),slice(None)) if axis==0 else (slice(None),slice(1,None))
    both = valid[low]&valid[high]
    total = np.zeros_like(points,dtype=float)
    count = np.zeros_like(valid,dtype=float)
    for region in (low,high):
        total[region] += step*both[...,None]
        count[region] += both
    return total/np.maximum(count[...,None],1.),count


def frame(points,valid):
    """Use only observed immediate neighbors. Mark unsupported directions."""
    p = np.asarray(points,float)
    u,i = differential(p,valid,1)
    v,j = differential(p,valid,0)
    z = np.cross(u,v)
    ok = valid&(i>0)&(j>0)&(np.linalg.norm(z,axis=-1)>1.e-4)
    z[~ok] = [1.,0.,0.]
    return unit(z),ok,u,v


def extrapolate(points,valid,du,dv):
    """Supply side derivatives to masked convolutions near an edge."""
    if valid.all() or not valid.any():
        return points
    a,b = distance_transform_edt(~valid,return_distances=False,return_indices=True)
    i,j = np.indices(valid.shape)
    return points[a,b]+(i-a)[...,None]*dv[a,b]+(j-b)[...,None]*du[a,b]


def intensities(volume,points,*,block=128):
    """Sample raw CT and sigma 1.5 blur. Extra border covers kernel and linear weights."""
    p = np.asarray(points,float)
    if p.ndim<2 or p.shape[-1]!=3 or not np.isfinite(p).all():
        raise ValueError("Invalid CT locations")
    s = np.asarray(volume.shape,dtype=int)
    if s.shape!=(3,) or np.min(s)<1 or block<16:
        raise ValueError("Expected one 3-D intensity volume")
    a = p.reshape(-1,3)
    if (a<0.).any() or (a>s-1.).any():
        raise ValueError("Missing CT around a requested normal")
    out = np.empty((len(a),2),np.float32)
    if len(a):
        ids,inverse = np.unique(np.floor(a/block).astype(int),axis=0,return_inverse=True)
        order = np.argsort(inverse.reshape(-1),kind="stable")
        ends = np.cumsum(np.bincount(inverse.reshape(-1)))
        begin = 0
        for end in ends:
            choose = order[begin:end]
            begin = end
            x = a[choose]
            lo = np.maximum(0,np.floor(x.min(0)).astype(int)-7)
            hi = np.minimum(s,np.ceil(x.max(0)).astype(int)+8)
            image = np.asarray(volume[tuple(slice(i,j) for i,j in zip(lo,hi))])
            if image.shape!=tuple(hi-lo) or image.dtype!=np.uint8:
                raise ValueError("Missing uint8 CT chunk")
            raw = image.astype(np.float32)/255.
            blur = gaussian_filter(raw,sigma=1.5,mode="nearest")
            out[choose,0] = image_sample(raw,x-lo)
            out[choose,1] = image_sample(blur,x-lo)
    return out.reshape(p.shape[:-1]+(2,))


@dataclass
class Sheet:
    points: np.ndarray
    valid: np.ndarray
    spacing: float
    direction: np.ndarray
    supported: np.ndarray
    common: np.ndarray
    taper: np.ndarray
    profile: np.ndarray

    def place(self,correction):
        v = np.asarray(correction,float)
        if (v.shape!=self.valid.shape or not np.isfinite(v).all()
                or (abs(v)>MAXIMUM+1.e-6).any() or v[~self.valid].any()):
            raise ValueError("Invalid normal shift")
        return self.points+v[...,None]*self.direction


def geometry(points,valid,spacing,seed=None,radius=None):
    p = np.array(points,float,copy=True)
    v = np.asarray(valid)
    if (v.ndim!=2 or v.size==0 or min(v.shape)<2 or v.dtype!=np.bool_
            or p.shape!=v.shape+(3,) or not np.isfinite(p[v]).all()
            or not 1.<=float(spacing)<=12.):
        raise ValueError("Invalid surface geometry")
    p[~v] = 0.
    n,active,du,dv = frame(p,v)
    common = v.copy()
    taper = active.astype(float)
    sampled = v.copy()
    if seed is not None or radius is not None:
        c = np.asarray(seed,float)
        if c.shape!=(3,) or not np.isfinite(c).all() or radius is None or not 8.<=radius<=10000.:
            raise ValueError("Invalid center or radius")
        distance = np.linalg.norm(p-c,axis=2)
        common &= distance<=radius
        f = np.clip((radius+36.-distance)/36.,0.,1.)
        taper *= f*f*(3.-2.*f)
        sampled &= distance<=radius+68.
    # A nearest-neighbor continuation is used only outside the valid mask.
    p = extrapolate(p,v,du,dv)
    data = np.zeros(v.shape+(len(SHIFT),2),np.float16)
    return Sheet(p,v,float(spacing),n,active,common,taper,data),sampled


def observe(surface,volume,mask):
    v = surface
    if mask.shape!=v.valid.shape or mask.dtype!=np.bool_ or (mask&~v.valid).any():
        raise ValueError("Unknown CT support")
    p = v.points[mask][:,None]+v.direction[mask][:,None]*SHIFT[:,None]
    v.profile[mask] = intensities(volume,p)
