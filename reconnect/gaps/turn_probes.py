"""Blind phase and band measurements along a chord between two supplied points.

The central estimate sees a single 192-cubed image. Other views rotate this
same image around its Z axis. Each phase field has its own offset and sign.
All input and output locations are ZYX.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .patch_grid import grid_sample,SIDE
from .phasor import forecast

STEPS = 129
D = np.arange(-6.,7.,2.)
LOCAL = np.stack(np.meshgrid(D,D,D,indexing="ij"),axis=-1).reshape(-1,3)
OFFSETS = np.vstack((np.zeros(3),np.eye(3)*2.,-np.eye(3)*2.))
VIEWS = {"v4":(0,),"v2":(0,1,2,3)}


def locations(pair):
    p = np.asarray(pair,float)
    if p.shape!=(2,3) or not np.isfinite(p).all():
        raise ValueError("Need two finite points")
    distance = np.linalg.norm(p[1]-p[0])
    if not 8.<=distance<=128.:
        raise ValueError("Pair separation out of range")
    ray = np.linspace(p[0],p[1],STEPS)
    a = ray[:,None,:]+OFFSETS
    b = p[:,None,:]+LOCAL
    x = np.concatenate([a.reshape(-1,3),b.reshape(-1,3)])
    if x.min()<0 or x.max()>SIDE-1:
        raise ValueError("Incomplete pair context")
    return x


def rotated(x,k):
    """The index map of np.rot90(image,k,axes=(1,2))."""
    if k not in range(4):
        raise ValueError("Expected a rotation about z")
    p = np.array(x,float)
    for _ in range(k):
        p = np.stack([p[...,0],SIDE-1.-p[...,2],p[...,1]],-1)
    return p


@dataclass
class Probes:
    ray: np.ndarray
    ends: np.ndarray

    def check(self,model):
        n = len(VIEWS[model])
        if self.ray.shape!=(n,STEPS,len(OFFSETS),2) or self.ends.shape!=(n,2,len(LOCAL),2):
            raise ValueError("Incomplete chord measurements")
        for a in (self.ray,self.ends):
            if (not np.isfinite(a).all() or np.max(abs(a[...,0]))>1024. or
                    not np.all((a[...,1]>=0.)&(a[...,1]<=1.))):
                raise ValueError("Invalid phase or band")
        np.testing.assert_allclose(self.ray[:,[0,-1],0],self.ends[:,:,len(LOCAL)//2],atol=.0001)
        return self


def legacy(model,image,device):
    import torch
    host = torch.device(device).type
    x = torch.as_tensor(np.ascontiguousarray(image),device=device)[None]
    with torch.autocast(host,dtype=torch.float16,enabled=host=="cuda"):
        y = model.forward_with_features(x,allow_grad=False)
    return {"phi":y["phase"],"band":y["band"].sigmoid()}


def observe(model,name,image,pair,device="cuda"):
    import torch
    if image.shape!=(SIDE,)*3 or image.dtype!=np.uint8 or name not in VIEWS:
        raise ValueError("Invalid turn-counting input")
    sites = locations(pair)
    run = legacy if name=="v4" else forecast
    values = []
    with torch.inference_mode():
        for k in VIEWS[name]:
            x = np.rot90(image,k,axes=(1,2))
            p = rotated(sites,k)
            maps = run(model,x,device)
            obs = np.column_stack([grid_sample(maps[tag],p)[:,0] for tag in ("phi","band")])
            values.append(obs.astype(np.float32))
            del maps
    a = np.stack(values)
    n = STEPS*len(OFFSETS)
    ray = a[:,:n].reshape(len(a),STEPS,len(OFFSETS),2)
    ends = a[:,n:].reshape(len(a),2,len(LOCAL),2)
    return Probes(ray,ends).check(name)


def centerline(doc):
    """Read the public axial geometry. Its points are in the same working frame."""
    line = np.array([[pt[k] for k in ("z","y","x")] for pt in doc["control_points"]],float)
    if (line.ndim!=2 or line.shape[1]!=3 or len(line)<2
            or not np.isfinite(line).all() or not np.all(np.diff(line[:,0])>0.)):
        raise ValueError("Need an ordered centerline")
    return line


def radial(pair,axis):
    """Positive if the second endpoint lies farther from the scroll axis."""
    p = np.asarray(pair,float)
    if (p.shape!=(2,3) or not np.isfinite(p).all()
            or p[:,0].min()<axis[0,0] or p[:,0].max()>axis[-1,0]):
        raise ValueError("Point outside the observed centerline")
    center = np.column_stack([np.interp(p[:,0],axis[:,0],axis[:,j]) for j in (1,2)])
    d = np.linalg.norm(p[:,1:]-center,axis=1)
    return float(d[1]-d[0])
