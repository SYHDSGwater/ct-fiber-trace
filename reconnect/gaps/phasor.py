"""Measure a newer winding model on its own contours and fixed legacy sites.

No registration to an external surface. Coordinates are in the working
CT frame of the crop, with arrays in ZYX order throughout.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .patch_grid import SIDE,SHIFT,GRID,grid_sample,image_sample
from .sheet_data import geometry


def forecast(model,image,device):
    """Run one cube. Use the same quantization as the native per-cube exporter."""
    import torch
    if image.shape!=(SIDE,)*3 or image.dtype!=np.uint8:
        raise ValueError("Need a 192-cubed byte CT")
    kind = torch.device(device).type
    with torch.inference_mode():
        x = torch.as_tensor(np.ascontiguousarray(image),device=device)[None,None]
        with torch.autocast(kind,dtype=torch.float16,enabled=kind=="cuda"):
            output = model(x)
        band = torch.sigmoid(output["band"].float())
        phi = output["phi_192"].float()
        if not bool(torch.isfinite(band).all()&torch.isfinite(phi).all()):
            raise ValueError("Invalid model output")
        return dict(band=band,phi=phi)


def select(branches,history):
    """Pick one native contour using only its distance to the supplied fiber.

    The score is the median nearest-vertex distance over nine observed
    points, plus the terminal point distance. Ties follow extractor order.
    """
    def quality(branch):
        x = branch["xyz"][branch["mask"]][:,::-1]
        d = cKDTree(x).query(history)[0]
        return float(np.median(d)+d[-1])
    if not branches:
        return None,None
    scores = [quality(b) for b in branches]
    which = int(np.argmin(scores))
    return branches[which],scores[which]


def profiles(tile,maps,image=None):
    """Use the fixed offsets even when probing an earlier decoder grid."""
    v = tile.valid
    n = 2 if image is None else 3
    obs = np.zeros(v.shape+(len(SHIFT),n),np.float16)
    if v.any():
        p = tile.points[v].astype(float)[:,None]+tile.direction[v][:,None]*SHIFT[:,None]
        obs[v,:,0] = grid_sample(maps["phi"],p)[...,0]
        obs[v,:,1] = grid_sample(maps["band"],p)[...,0]
        if image is not None:
            obs[v,:,2] = image_sample(image,p)/255.
    return obs


@dataclass
class Readout:
    points: np.ndarray
    valid: np.ndarray
    native: np.ndarray
    base: np.ndarray
    history: np.ndarray

    def sheet(self,seed):
        return geometry(self.points,self.valid,2.,seed,80.)[0]

    def check(self):
        v = self.valid
        arrays = vars(self)
        shapes = dict(points=v.shape+(3,),valid=v.shape,native=v.shape+(len(SHIFT),3),
                      base=(GRID,GRID,len(SHIFT),2),history=(9,2))
        if (v.ndim!=2 or min(v.shape)<2 or v.dtype!=np.bool_ or v.size>10**6
                or any(arrays[k].shape!=s or not np.isfinite(arrays[k]).all()
                       for k,s in shapes.items())):
            raise ValueError("Bad phasor record")
        if (self.points[v]<-1.e-5).any() or (self.points[v]>SIDE-1.+1.e-5).any():
            raise ValueError("Surface outside cube")
        for a in (self.history,self.base,self.native):
            if (a[...,1:]<0.).any() or (a[...,1:]>1.).any():
                raise ValueError("Nonprobability values")
        if self.native[~v].any() or (self.points[~v]!=-1.).any():
            raise ValueError("Unexpected information outside native mask")
        return self


def run(model,extractor,image,arm,base,device="cuda"):
    """Return measured profiles only. No candidate method affects selection."""
    import torch
    a = np.asarray(arm,float)
    if a.shape!=(9,3) or not np.isfinite(a).all() or (a<0.).any() or (a>SIDE-1.).any():
        raise ValueError("Incorrect seed or arm")
    maps = forecast(model,image,device)
    phase = maps["phi"][0,0].half().cpu().numpy().astype(np.float32)
    band = (maps["band"][0,0]*255.).round().clamp(0.,255.).byte().cpu().numpy().astype(np.float32)/255.
    if not np.isfinite(phase).all() or np.ptp(phase)>512.:
        raise ValueError("Extreme winding prediction")
    branches = extractor(phase,band_p_np=band,fg_mask_np=image>0,grid_step=2,min_band_mean=.25)
    branch,score = select(branches,a)
    if branch is None:
        shape = (2,2)
        valid = np.zeros(shape,bool)
        p = np.full(shape+(3,),-1.,np.float32)
    else:
        valid = np.asarray(branch["mask"],bool)
        p = np.ascontiguousarray(branch["xyz"][...,::-1],dtype=np.float32)
        if int(branch["n_valid"])!=int(valid.sum()) or tuple(branch["scale"])!=(.5,.5):
            raise ValueError("Unexpected contour support")
    sheet,_ = geometry(p,valid,2.,a[-1],80.)
    with torch.inference_mode():
        native = profiles(sheet,maps,image)
        legacy = profiles(base,maps) if base is not None else np.zeros((GRID,GRID,len(SHIFT),2),np.float16)
        history = np.column_stack([grid_sample(maps[name],a)[:,0] for name in ("phi","band")])
    info = dict(branches=len(branches),score=score,sites=int(valid.sum()),core=int(sheet.common.sum()),
                chosen=({k:int(branch[k]) for k in ("k","branch","slice_axis")}
                        if branch is not None else None))
    return Readout(p,valid,native,legacy,history).check(),info
