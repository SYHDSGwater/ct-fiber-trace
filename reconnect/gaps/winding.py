"""Inspect one continuation with two overlapping v4 winding estimates.

The model estimates a relative phase, a recto band and an embedding. Both
the sign and origin of phase can depend on the CT crop. Do not carry raw
phase, embedding vectors or surface identities from one crop to the next.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from ctfiber.geometry import unit
from .structure import locations
from .transport import orient

SIDE = 192
OFFSETS = np.arange(-18.,19.,2.)
CROSS = np.vstack((np.zeros((1,3)),np.eye(3)*2.,-np.eye(3)*2.))


@dataclass
class Window:
    origin: np.ndarray
    indices: np.ndarray
    xyz: np.ndarray


def windows(arm,line,shape):
    """Arclengths in [-24,120] and [88,224]. Every probe fits in its own cube."""
    t,p,_ = locations(arm,line)
    for lo,hi,mid in ((-24.,120.,48.),(88.,224.,156.)):
        if lo>0 and t[-1]<=120.0001:
            break
        idx = np.flatnonzero((t>=lo-.0001)&(t<=hi+.0001))
        j = np.argmin(np.abs(t-mid))
        origin = np.floor(p[j]).astype(int)-SIDE//2
        if (origin<0).any() or (origin+SIDE>np.asarray(shape)).any():
            raise ValueError("Incomplete winding window")
        x = p[idx]-origin
        if x.min()<19. or x.max()>SIDE-20.:
            raise ValueError("Winding probes too close to a window face")
        # Local network coordinates are XYZ. The CT itself is always ZYX.
        yield Window(origin,idx,x[:,::-1].copy())


def read(volume,xyz):
    """Evaluate a network volume at full-resolution voxel-center coordinates."""
    import torch
    from torch.nn import functional as F
    points = np.ascontiguousarray(xyz,dtype=np.float32)
    if (volume.ndim!=5 or volume.shape[0]!=1 or points.shape[-1]!=3 or
            points.min()<0 or points.max()>SIDE-1 or not np.isfinite(points).all()):
        raise ValueError("Unexpected winding measurements")
    where = torch.as_tensor(points,device=volume.device)
    grid = ((where+.5)*(2./SIDE)-1.).view(1,-1,1,1,3)
    value = F.grid_sample(volume.float(),grid,mode="bilinear",padding_mode="border",
                          align_corners=False)
    result = value[0,:,:,0,0].T.reshape(*points.shape[:-1],volume.shape[1])
    result = result.cpu().numpy().astype(float)
    if not np.isfinite(result).all():
        raise ValueError("Network returned a non-finite observation")
    return result


def observe(fields,window):
    x = window.xyz
    seven = x[:,None]+CROSS
    axial = read(fields["normal"],seven)
    if np.any(np.linalg.norm(axial,axis=2)>1.001):
        raise ValueError("Non-unit normal network")
    gram = np.einsum("mni,mnj->mij",axial,axial)
    lam,eig = np.linalg.eigh(gram)
    direction = orient(eig[:,:,2])
    profile = x[:,None]+OFFSETS[:,None]*direction[:,None]
    # Convert logits before interpolation as in the surface decoder.
    band = read(fields["band"].sigmoid(),profile)[:,:,0]
    phase = read(fields["phase"],profile)[:,:,0]
    p = read(fields["phase"],seven)[:,:,0]
    grad = (p[:,1:4]-p[:,4:])/4.
    # For half-resolution embeddings, sample directly in normalized coordinates.
    # This avoids a full 192^3 x 32 temporary. Renormalize at the sampled points.
    desc = unit(read(fields["embedding"],x))
    conf = lam[:,2]/7.
    def compact(a):
        return np.round(a,6).tolist()
    return dict(idx=window.indices.tolist(),band=compact(band),phase=compact(phase),
                normal=compact(direction[:,::-1]),gradient=compact(grad[:,::-1]),
                embedding=compact(desc),concentration=compact(conf))


def inspect(model,image,window,device):
    import torch
    if image.shape!=(SIDE,)*3 or image.dtype!=np.uint8:
        raise ValueError("Expected one full-resolution L2 CT cube")
    accelerator = torch.device(device).type
    x = torch.as_tensor(np.ascontiguousarray(image),device=device)[None]
    with torch.inference_mode():
        with torch.autocast(accelerator,dtype=torch.float16,enabled=accelerator=="cuda"):
            maps = model.forward_with_features(x,allow_grad=False)
        for key in ("feat","tokens","phase_half","emb_half"):
            maps.pop(key,None)
        return observe(maps,window)
