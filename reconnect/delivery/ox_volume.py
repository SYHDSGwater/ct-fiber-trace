"""Bounded CT reads for review in the Oxford level-two coordinate system."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .restart_store import Archive,blocks
from .ox_plan import SHAPE


class CT:
    """Reuse verified 128³ source chunks across neighboring parts of the mesh."""
    def __init__(self,cache,fetch=False,keep=80):
        if not 1<=keep<=512:
            raise ValueError("Bad cache size")
        self.archive = Archive(Path(cache),"ox","ct",fetch)
        if tuple(self.archive.shape)!=SHAPE or self.archive.size!=128:
            raise ValueError("Unexpected CT frame")
        self.shape = SHAPE
        self.block = lru_cache(maxsize=keep)(self.archive._array)

    def box(self,lo,hi):
        lo,hi = np.asarray(lo,int),np.asarray(hi,int)
        if (lo.shape!=(3,) or hi.shape!=(3,) or (lo<0).any() or
                (hi>=np.asarray(self.shape)).any() or (hi<lo).any() or
                np.prod(hi-lo+1)>256**3):
            raise ValueError("Choose a smaller in-bounds CT extent")
        x = np.empty(tuple(hi-lo+1),np.uint8)
        for key in blocks(lo,hi,128,self.shape):
            origin = np.asarray(key)*128
            lower,upper = np.maximum(origin,lo),np.minimum(origin+127,hi)
            def relative(shift):
                return tuple(slice(a,b+1) for a,b in zip(lower-shift,upper-shift,strict=True))
            x[relative(lo)] = self.block(tuple(key))[relative(origin)]
        return x

    def sample(self,pts):
        if pts.ndim!=2 or pts.shape[1]!=3 or not len(pts) or not np.isfinite(pts).all():
            raise ValueError("Need finite CT positions")
        low = np.floor(pts.min(0)).astype(np.int64)
        high = np.ceil(pts.max(0)).astype(np.int64)
        if (low<0).any() or (high>=np.asarray(self.shape)).any():
            raise ValueError("CT positions outside the measured volume")
        if np.prod(high-low+1)>256**3:
            axis = np.argmax(high-low)
            median = np.median(pts[:,axis])
            left = pts[:,axis]<=median
            if left.all() or not left.any():
                left = pts[:,axis]<(low[axis]+high[axis])/2.
            out = np.empty(len(pts),np.float32)
            for subset in (left,~left):
                if not subset.any():
                    raise ArithmeticError("Cannot subdivide positions")
                out[subset] = self.sample(pts[subset])
            return out
        data = self.box(low,high)
        return map_coordinates(data,(pts-low).T,order=1,output=np.float32,mode="nearest",prefilter=False)

    def proof(self):
        return dict(self.archive.hashes)
