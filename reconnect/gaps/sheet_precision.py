"""Represent nominal sheet vertices in double precision until the model call."""
from __future__ import annotations

import numpy as np


def spiral(z,u,pitch):
    """Continuous turn u determines the angle and the uncorrected radius."""
    z,u = np.broadcast_arrays(np.asarray(z,dtype=np.float64),np.asarray(u,dtype=np.float64))
    if not (np.isfinite(z).all() and np.isfinite(u).all() and u.size and np.all(u>0.)
            and np.isfinite(pitch) and float(pitch)>0.):
        raise ValueError("A positive finite pitch and valid vertices are required")
    a = (u-np.rint(u))*(2.*np.pi)
    r = float(pitch)*u
    return np.stack([z,r*np.sin(a),r*np.cos(a)],axis=-1)


def vertices(locations,pitch):
    """Use the original integer lattice, without an initial float32 conversion."""
    i,j = locations.lattice.T
    return spiral(locations.start+locations.step*i,j/float(locations.angular),pitch)


def points(domain,start,stop,pitch):
    if not 0<=start<stop<=domain.rows*domain.columns:
        raise ValueError("Invalid block")
    z,u = domain.spiral(*np.divmod(np.arange(start,stop),domain.columns))
    return spiral(z,u,pitch)


def corrected(warp,xyz):
    """Only cast to single precision when ready for the original inverse fit."""
    import torch
    if (not isinstance(xyz,np.ndarray) or xyz.dtype!=np.float64 or xyz.ndim!=2
            or xyz.shape[1]!=3 or not xyz.shape[0] or not np.isfinite(xyz).all()):
        raise ValueError("Supply an N by 3 double precision array")
    p = torch.from_numpy(xyz)
    moved = p if warp is None else warp.apply(p,inverse=True)
    if moved.dtype!=torch.float64 or moved.shape!=p.shape or not torch.isfinite(moved).all():
        raise ArithmeticError("Invalid precision or output")
    return moved.float()


def map_sheet(model,pitch,domain=None,batch=16384):
    """Full texture mesh using the same construction as the distance study."""
    import torch
    from .leaf_geometry import Domain,Sheet
    if domain is None:
        domain = Domain()
    if not isinstance(batch,int) or batch<=0:
        raise ValueError("Need a positive integral batch size")
    n = domain.rows*domain.columns
    a,b = [np.empty((n,3),np.float32) for _ in range(2)]
    d = np.empty(n,np.float32)
    with torch.inference_mode():
        for first in range(0,n,batch):
            last = min(first+batch,n)
            src = points(domain,first,last,pitch)
            raw = corrected(model.warp,src)
            orig = corrected(None,src)
            d[first:last] = ((torch.linalg.vector_norm(raw[:,1:].double(),dim=1)
                              -torch.linalg.vector_norm(orig[:,1:].double(),dim=1))
                             /float(pitch)).cpu().numpy()
            a[first:last] = model.base.inv(orig).cpu().numpy()
            b[first:last] = model.base.inv(raw).cpu().numpy()
    shape = domain.shape+(3,)
    return Sheet(domain,a.reshape(shape),b.reshape(shape),d.reshape(domain.shape)).check()
