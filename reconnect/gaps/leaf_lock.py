"""Refine a surface within its original half-integer boundaries.

An inverse displacement field lives on one *continuous* helical strip.
Each sample translates the center and its immediate surroundings. Linear
shoulders return to zero before moving any point into an adjacent turn.
"""
from __future__ import annotations

from dataclasses import dataclass,asdict
import json
from pathlib import Path

import numpy as np
from .radial_chart import Cylinder


CORE = .125
SHOULDER = .5-CORE
MAXIMUM = .225


def width(c):
    if c.u0!=int(c.u0) or c.u1!=int(c.u1) or c.u1-c.u0<3 or c.na%2:
        raise ValueError("Need integer limits spanning three turns and an even angular count")
    return int(c.u1-c.u0)*c.na+1


def remap(x,d,inverse=False):
    """Change normalized offsets within a turn. This NumPy version checks the torch map."""
    x,d = np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(d,dtype=float))
    if (not np.isfinite(x).all() or not np.isfinite(d).all() or np.any(abs(x)>.5000001)
            or np.any(abs(d)>MAXIMUM+1.e-7)):
        raise ValueError("Offset or adjustment outside a single sheet")
    if inverse:
        return x+d*np.clip((.5-abs(x))/SHOULDER,0.,1.)
    return np.where(x<d-CORE,(x+.5)/(1.+d/SHOULDER)-.5,
                    np.where(x>d+CORE,.5-(.5-x)/(1.-d/SHOULDER),x-d))


@dataclass
class Lift:
    """Signed inverse displacement in turns, interpolated in Z and continuous turn."""
    chart: Cylinder
    move: np.ndarray

    def check(self):
        c,x = self.chart,self.move
        if (x.dtype!=np.float32 or x.shape!=(c.nz,width(c)) or not np.isfinite(x).all()
                or np.max(abs(x))>MAXIMUM+1.e-7 or x[[0,-1]].any()
                or x[:,:c.na//2+1].any() or x[:,-(c.na//2+1):].any()):
            raise ValueError("Bad dimensions, exterior support or amplitude")
        return self

    def save(self,path,metadata):
        self.check()
        with Path(path).open("xb") as f:
            np.savez_compressed(f,chart=json.dumps(asdict(self.chart),allow_nan=False),
                                move=self.move,meta=json.dumps(metadata,sort_keys=True,allow_nan=False))

    @classmethod
    def read(cls,path):
        with np.load(path,allow_pickle=False) as f:
            c = Cylinder(**json.loads(f["chart"].item()))
            return cls(c,f["move"]).check(),json.loads(f["meta"].item())


def inspect(lift):
    c,x = lift.check().chart,lift.move
    peak = float(np.max(abs(x)))
    ratio = peak/SHOULDER
    return dict(knots=int(x.size),moved=int(np.count_nonzero(x)),max_absolute=peak,
                mean_absolute=float(np.mean(abs(x))),mean_shift=float(np.mean(x)),
                p95_absolute=float(np.quantile(abs(x),.95)),
                largest_angular_change=float(np.max(abs(np.diff(x,axis=1)))),
                largest_axial_change=float(np.max(abs(np.diff(x,axis=0)))),
                inverse_slope_min=1.-ratio,inverse_slope_max=1.+ratio,
                slope_min=1./(1.+ratio),slope_max=1./(1.-ratio))


class WithinTurn:
    """Piecewise-affine depth adjustment, exact in both directions on each ray."""
    def __init__(self,lift,pitch,device="cpu"):
        import torch
        self.chart = lift.check().chart
        self.pitch = float(pitch)
        if not np.isfinite(self.pitch) or self.pitch<=0.:
            raise ValueError("Expected positive spiral pitch")
        self.knots = torch.as_tensor(np.ascontiguousarray(lift.move),device=device).reshape(-1)
        self.width = width(self.chart)

    def apply(self,s,inverse=False):
        import torch
        if s.shape[-1]!=3 or not torch.is_floating_point(s):
            raise ValueError("Expected floating spiral coordinates")
        c = self.chart
        p = s.reshape(-1,3)
        radius = torch.linalg.vector_norm(p[:,1:],dim=1)
        u = radius/self.pitch
        live = torch.where((p[:,0]>c.z0)&(p[:,0]<c.z1)&(u>c.u0)&(u<c.u1))[0]
        if not len(live):
            return s
        q = p[live]
        depth = u[live]
        theta = torch.atan2(q[:,1],q[:,2])/(2.*np.pi)
        # If theta wraps by one, the rounded integer changes in the
        # opposite direction. Halfway cases have displacement exactly zero.
        layer = torch.floor(depth-theta+.5)+theta
        x = (depth-layer).clamp(-.5,.5)
        z = (q[:,0]-c.z0)/c.dz
        a = ((layer-c.u0)*c.na).clamp(0,self.width-1)
        i = z.floor().long().clamp(0,c.nz-2)
        j = a.floor().long().clamp(0,self.width-2)
        f,g = (z-i).clamp(0.,1.),(a-j).clamp(0.,1.)
        k = i*self.width+j
        m = k+self.width
        v = self.knots
        d = (1.-f)*((1.-g)*v[k]+g*v[k+1])+f*((1.-g)*v[m]+g*v[m+1])
        if inverse:
            change = d*((.5-x.abs())/SHOULDER).clamp(0.,1.)
        else:
            # On the left and right shoulders solve for the distance
            # to the *fixed* half-turn boundary, avoiding cancellation.
            left = -d*(.5+x)/(SHOULDER+d)
            right = -d*(.5-x)/(SHOULDER-d)
            change = torch.where(x<d-CORE,left,torch.where(x>d+CORE,right,-d))
        out = p.clone()
        out[live,1:] = q[:,1:]*(1.+change/depth)[:,None]
        return out.reshape(s.shape)
