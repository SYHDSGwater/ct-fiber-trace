"""Point-free measurement on a small lattice within one CT cube."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .patch_grid import SIDE,grid_sample
from .turn_probes import legacy
from .phasor import forecast

PITCH = 3
LIMIT = 72
AXES = np.arange(-LIMIT,LIMIT+1,PITCH)+SIDE//2
SITES = np.stack(np.meshgrid(AXES,AXES,AXES,indexing="ij"),axis=-1)
SHAPE = SITES.shape[:3]


@dataclass
class Field:
    phase: np.ndarray
    band: np.ndarray
    ct: np.ndarray

    def check(self):
        if (self.phase.dtype!=np.float16 or self.band.dtype!=np.uint8 or self.ct.dtype!=np.uint8
                or any(a.shape!=SHAPE for a in (self.phase,self.band,self.ct))
                or not np.isfinite(self.phase).all() or np.max(abs(self.phase))>1024.):
            raise ValueError("Invalid lattice field")
        return self


def quantize(phase,band,image):
    if (phase.shape!=SHAPE or band.shape!=SHAPE or not np.isfinite(phase).all()
            or not np.isfinite(band).all() or np.max(abs(phase))>1024.
            or image.shape!=(SIDE,)*3 or image.dtype!=np.uint8):
        raise ValueError("Invalid measurements")
    if np.any((band<-.00001)|(band>1.00001)):
        raise ValueError("Invalid band response")
    vals = np.rint(np.clip(band,0.,1.)*255.).astype(np.uint8)
    return Field(phase.astype(np.float16),vals,image[np.ix_(AXES,AXES,AXES)]).check()


def measure(net,model,image,device="cuda"):
    import torch
    if (image.dtype!=np.uint8 or image.shape!=(SIDE,)*3 or model not in ("v2","v4")):
        raise ValueError("Invalid volume or model")
    predict = forecast if model=="v2" else legacy
    with torch.inference_mode():
        out = predict(net,image,device)
        grid = SITES.reshape(-1,3).astype(np.float32)
        phi,band = [grid_sample(out[k],grid)[:,0].reshape(SHAPE) for k in ("phi","band")]
    return quantize(phi,band,image)
