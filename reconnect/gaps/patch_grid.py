"""A local AtlasSurface grid and measured cross-sections through its vertices.

Public model inference uses the official level-2 CT frame. Model grids and
all geometry in this module are ZYX. Only calls to the volume sampler pass
XYZ. A query is one observed end, with no mesh, reference normal or target.
"""
from __future__ import annotations

from dataclasses import dataclass,fields
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates

from ctfiber.geometry import unit
from .winding import CROSS,SIDE,read

GRID = 49
SHIFT = np.arange(-16.,17.,2.)
SPAN = 80.
CHANNELS = ("ct","blur","band","phase","to_seed","to_middle","parallel")
MAXIMUM = 12.


def dot(x,y):
    return np.sum(x*y,axis=-1)


def tangents(p):
    """Central differences across grid columns and rows, one-sided at the edge."""
    return np.gradient(p,axis=1),np.gradient(p,axis=0)


def normal(p,fallback):
    col,row = tangents(p)
    h = np.cross(col,row)
    bad = np.linalg.norm(h,axis=2)<1.e-5
    h[bad] = fallback
    return unit(h)


def origin_of(arm,shape):
    p = np.asarray(arm,float)
    if p.shape!=(9,3) or not np.isfinite(p).all():
        raise ValueError("Need a nine-point terminal history")
    origin = np.floor(p[-1]).astype(np.int64)-SIDE//2
    if (origin<0).any() or (origin+SIDE>np.asarray(shape)).any():
        raise ValueError("Need a full 192-voxel CT cube")
    if ((p-origin<0)|(p-origin>SIDE-1)).any():
        raise ValueError("History outside the surface cube")
    return origin


@dataclass
class Tile:
    # cube-relative coordinates, in level-2 voxels
    points: np.ndarray
    valid: np.ndarray
    direction: np.ndarray
    offset_data: np.ndarray
    field: np.ndarray
    seed: np.ndarray
    history: np.ndarray
    spacing: np.ndarray

    @property
    def common(self):
        return self.valid&(np.linalg.norm(self.points-self.seed,axis=-1)<=SPAN)

    def place(self,correction):
        z = np.asarray(correction,float)
        if z.shape!=self.valid.shape or not np.isfinite(z).all() or (abs(z)>MAXIMUM+1.e-5).any():
            raise ValueError("Out-of-range adjustment")
        return self.points.astype(float)+z[...,None]*self.direction

    def check(self):
        grid = (GRID,GRID)
        shapes = (grid+(3,),grid,grid+(3,),grid+(len(SHIFT),len(CHANNELS)),grid+(3,),
                  (3,),(9,4),())
        for key,shape in zip(fields(self),shapes,strict=True):
            val = getattr(self,key.name)
            if (val.shape!=shape or val.dtype.kind not in ("b","f")
                    or not np.isfinite(val).all()):
                raise ValueError("Invalid grid evidence "+key.name)
        if (self.valid.dtype.kind!="b" or not 1.<=float(self.spacing)<=12. or
                (self.seed<SIDE/2.-1.e-4).any() or (self.seed>SIDE/2.+1.0001).any() or
                np.max(abs(np.linalg.norm(self.direction,axis=-1)-1.))>.0001):
            raise ValueError("Unexpected grid, spacing or normal")
        return self

    def arrays(self):
        self.check()
        return {k.name:getattr(self,k.name) for k in fields(self)}

    @classmethod
    def from_arrays(cls,mapping):
        return cls(**{k.name:mapping[k.name] for k in fields(cls)}).check()


def grid_sample(volume,p):
    """Clamp observations in the outer margin. No correction samples the reference."""
    x = np.clip(p[...,::-1],0.,SIDE-1.)
    return read(volume,x)


def image_sample(image,p):
    z = np.moveaxis(p,-1,0)
    return map_coordinates(image,z,order=1,mode="nearest",output=np.float32,prefilter=False)


def profile(image,p,valid,arm,axis,spacing,maps):
    """Take 17 physical samples at each vertex, retaining both signs of the normal."""
    n = normal(p,axis).astype(np.float32)
    seed = arm[-1]
    loc = p[...,None,:]+n[...,None,:]*SHIFT[:,None]
    def value(name,x):
        return grid_sample(maps[name],x)[...,0]
    def field(x):
        return grid_sample(maps["normal_zyx"],x)
    def embedding(x):
        return unit(grid_sample(maps["embedding"],x))
    raw = image.astype(np.float32)/255.
    blur = gaussian_filter(raw,sigma=1.5,mode="nearest")
    base = float(value("phase",arm[-1:])[0])
    aff = embedding(arm)
    desc = embedding(loc)
    mid = len(SHIFT)//2
    direction = field(loc)
    channels = np.stack((image_sample(raw,loc),image_sample(blur,loc),
                         value("band_p",loc),value("phase",loc)-base,
                         dot(desc,aff[-1]),dot(desc,desc[...,mid:mid+1,:]),
                         abs(dot(direction,n[...,None,:]))),axis=-1)
    del desc
    history = np.column_stack((value("band_p",arm),value("phase",arm)-base,
                               dot(aff,aff[-1]),image_sample(raw,arm)))
    return Tile(np.asarray(p,np.float32),valid,n,channels.astype(np.float16),
                direction[...,mid,:].astype(np.float32),seed.astype(float),
                history.astype(np.float32),np.array(spacing,np.float32)).check()


def query(model,image,local_arm,device="cuda"):
    """Decode one patch with a seven-sample normal at the observed end."""
    import torch
    from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.geometry import canonical_frame_np
    from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.surface_model import compute_surface_valid_mask
    arm = np.asarray(local_arm,float)
    if (arm.shape!=(9,3) or not np.isfinite(arm).all() or (arm<0.).any()
            or (arm>SIDE-1.).any() or image.shape!=(SIDE,)*3 or image.dtype!=np.uint8):
        raise ValueError("Invalid cube or arm")
    kind = torch.device(device).type
    with torch.inference_mode():
        x = torch.as_tensor(np.ascontiguousarray(image),device=device)[None]
        with torch.autocast(kind,dtype=torch.float16,enabled=kind=="cuda"):
            enc = model.encode_cube(x)
        tip = arm[-1:]
        axial = grid_sample(enc["normal_zyx"],tip+CROSS)
        _,vec = np.linalg.eigh(axial.T@axial)
        axis = vec[:,-1]
        frame = canonical_frame_np(axis)
        i = torch.zeros((1,),device=device,dtype=torch.long)
        a = torch.as_tensor(tip.copy(),device=device,dtype=torch.float32)
        f = torch.as_tensor(frame[None].copy(),device=device,dtype=torch.float32)
        with torch.autocast(kind,dtype=torch.float16,enabled=kind=="cuda"):
            out = model.decode_windings(enc,i,a,f)
        vertices = out["pts_33"].float()
        mask = compute_surface_valid_mask(vertices,enc,spacing=model.spacing)
        points = vertices[0].cpu().numpy().astype(float)
        use = mask[0].cpu().numpy().astype(bool)
        if points.shape!=(GRID,GRID,3) or use.shape!=points.shape[:2]:
            raise ValueError("Unexpected decoder dimensions")
        if not np.isfinite(points).all():
            raise ValueError("Nonfinite surface prediction")
        return profile(image,points,use,arm,axis,model.spacing,enc)
