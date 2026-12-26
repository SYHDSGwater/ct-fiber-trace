"""An invertible change of radius on a periodic cylindrical coordinate grid.

Z and angle are fixed. The correction is in turns, and clamped to zero
outside its finite slab. No anchor, trace, scan ID or turn index is required.
"""
from __future__ import annotations
from dataclasses import asdict,dataclass
from pathlib import Path
import json
import numpy as np


@dataclass(frozen=True)
class Cylinder:
    z0: float = 1650.
    dz: float = 6.
    nz: int = 501
    na: int = 1024
    u0: float = 42.
    du: float = .25
    nu: int = 73

    def __post_init__(self):
        ns = self.shape
        if (not all(type(n) is int for n in ns) or min(ns)<3 or self.na<4
                or int(self.nz)*self.na*self.nu>250000000
                or not np.isfinite([self.z0,self.u0,self.dz,self.du]).all()
                or self.dz<=0 or self.u0<=0 or self.du<=0):
            raise ValueError("Invalid cylindrical chart")

    @property
    def shape(self):
        return self.nz,self.na,self.nu

    @property
    def z1(self):
        return self.z0+(self.nz-1)*self.dz

    @property
    def u1(self):
        return self.u0+(self.nu-1)*self.du

    def at(self,indices,dr):
        """Flat integer node indices to normalized spiral-space ZYX."""
        i,j,k = np.unravel_index(indices,self.shape)
        a = j*(2.*np.pi/self.na)
        r = (self.u0+self.du*k)*dr
        return np.stack([self.z0+self.dz*i,r*np.sin(a),r*np.cos(a)],axis=-1).astype(np.float32)


def bound(values,du,rate=.7):
    """Center of the greatest minorant and least majorant with bounded slope.

    Each envelope is rate-Lipschitz along the last dimension. The explicit
    endpoint cones protect the zero boundary conditions.
    """
    if not (0<rate<1 and np.isfinite(du) and du>0):
        raise ValueError("Expected a positive step and rate strictly below one")
    x = np.array(values,np.float32,copy=True)
    if not x.ndim or x.shape[-1]<2 or not np.isfinite(x).all():
        raise ValueError("Expected finite radius samples")
    edges = np.arange(x.shape[-1])
    step = np.float32(rate*du)
    cap = np.minimum(edges,edges[::-1]).astype(np.float32)*step
    np.clip(x,-cap,cap,out=x)
    y = x.copy()
    for a,b in ((x,y),(x[...,::-1],y[...,::-1])):
        for i in range(1,x.shape[-1]):
            a[...,i] = np.minimum(a[...,i],a[...,i-1]+step)
            b[...,i] = np.maximum(b[...,i],b[...,i-1]-step)
    mid = (x+y)*.5
    # Floating additions along a long ray can miss an endpoint by a few ulps.
    mid[...,0] = mid[...,-1] = 0.
    return mid


@dataclass
class Correction:
    chart: Cylinder
    delta: np.ndarray

    def check(self):
        c = self.chart
        x = self.delta
        if x.dtype!=np.float32 or x.shape!=c.shape or not np.isfinite(x).all():
            raise ValueError("Invalid correction grid")
        if np.any(x[[0,-1],:,:]!=0.) or np.any(x[:,:,[0,-1]]!=0.):
            raise ValueError("A finite slab needs zero boundary values")
        if np.any(np.diff(x,axis=-1)<=-c.du+1.e-6*c.du):
            raise ValueError("Radius must be strictly increasing")
        return self

    def save(self,path,meta=None):
        self.check()
        with Path(path).open("xb") as f:
            np.savez_compressed(f,delta=self.delta,chart=json.dumps(asdict(self.chart),allow_nan=False),
                                meta=json.dumps(meta,sort_keys=True,allow_nan=False))

    @classmethod
    def read(cls,path):
        with np.load(path,allow_pickle=False) as d:
            return cls(Cylinder(**json.loads(d["chart"].item())),d["delta"]).check(),json.loads(d["meta"].item())


class Radial:
    """Forward and inverse interpolation on the identical trilinear chart."""
    def __init__(self,correction,pitch,device="cpu"):
        import torch
        self.chart = correction.check().chart
        self.x = torch.as_tensor(np.ascontiguousarray(correction.delta),device=device).reshape(-1)
        self.pitch = float(pitch)
        if self.pitch<=0. or not np.isfinite(self.pitch):
            raise ValueError("Expected positive spiral pitch")

    def apply(self,s,inverse=False):
        import torch
        c = self.chart
        if s.shape[-1]!=3 or not torch.is_floating_point(s):
            raise ValueError("Expected floating ZYX positions")
        p = s.reshape(-1,3)
        radius = torch.linalg.vector_norm(p[:,1:],dim=-1)
        u = radius/self.pitch
        inside = (p[:,0]>c.z0)&(p[:,0]<c.z1)&(u>c.u0)&(u<c.u1)
        ids = torch.where(inside)[0]
        if len(ids)==0:
            return s
        q = p[ids]
        z = (q[:,0]-c.z0)/c.dz
        angle = torch.atan2(q[:,1],q[:,2])*(c.na/(2.*np.pi))
        a = torch.remainder(angle,c.na)
        iz = z.floor().long().clamp(0,c.nz-2)
        ia = a.floor().long().clamp(0,c.na-1)
        ib = (ia+1)%c.na
        f = (z-iz).clamp(0,1)
        g = (a-ia).clamp(0,1)
        stride = c.na*c.nu
        lower = (iz*c.na+ia)*c.nu
        upper = (iz*c.na+ib)*c.nu

        def value(k):
            x,y = lower+k,upper+k
            b = self.x
            return (1.-f)*((1.-g)*b[x]+g*b[y])+f*((1.-g)*b[x+stride]+g*b[y+stride])

        target = u[ids]
        t = (target-c.u0)/c.du
        if inverse:
            i = torch.zeros_like(iz)
            j = torch.full_like(iz,c.nu-1)
            # The same four weights define every radial node on this ray.
            # Binary search, then solve the one affine segment exactly.
            for _ in range((c.nu-2).bit_length()):
                mid = (i+j)//2
                left = mid.to(target.dtype)*c.du+value(mid)<=target-c.u0
                i = torch.where(left,mid,i)
                j = torch.where(left,j,mid)
            i = i.clamp(0,c.nu-2)
            d0,d1 = value(i),value(i+1)
            h = (target-c.u0-c.du*i.to(target.dtype)-d0)/(c.du+d1-d0)
            change = -((1.-h)*d0+h*d1)
        else:
            i = t.floor().long().clamp(0,c.nu-2)
            h = t-i
            change = (1.-h)*value(i)+h*value(i+1)
        out = p.clone()
        out[ids,1:] = q[:,1:]*(1.+change/target)[:,None]
        return out.reshape(s.shape)


class Shifted:
    def __init__(self,base,warp):
        self.base = base
        self.warp = warp

    def __call__(self,p):
        return self.warp.apply(self.base(p))

    def inv(self,s):
        return self.base.inv(self.warp.apply(s,inverse=True))
