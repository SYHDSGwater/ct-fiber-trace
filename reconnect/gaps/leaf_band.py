"""Fit the band response without estimating a local phase or writing an alignment."""
from __future__ import annotations
from typing import NamedTuple

import numpy as np

from . import leaf_fit,radial_signals


class Tile(NamedTuple):
    index: np.ndarray
    window: np.ndarray
    band: np.ndarray


def sample(positions,tree,origin,volume):
    origin = np.asarray(origin)
    if (origin.shape!=(3,) or origin.dtype.kind not in "iu" or (origin<0).any()
            or volume.dtype!=np.uint8 or volume.shape!=(49,49,49)):
        raise ValueError("Supply the origin and the 49-cube of byte band probabilities")
    center = origin.astype(float)+96.
    ids = np.asarray(tree.query_ball_point(center,72.,p=np.inf,return_sorted=True),np.int32)
    shift = (positions[ids]-center).astype(np.float32)
    window = np.prod(radial_signals.taper(shift,outer=72.),axis=1)
    live = window>1.e-7
    index = ids[live]
    weight = window[live]
    if len(index)<8 or weight.sum()<2.:
        return None
    unit = (shift[live]+72.)/3.
    band = np.clip(radial_signals.observe(volume,unit)/255.,0.,1.)
    return Tile(index,weight.astype(np.float32),band.astype(np.float32))


def estimate(chart,positions,tiles,*,progress=None):
    """Consume an ordered iterator of (origin, byte band volume) pairs.

    Every 192-cube starts at origin in scan ZYX. Probability samples
    cover offsets 24 through 168 inclusive at a spacing of three voxels.
    Pass positions in the order of Cylinder.at, in the same scan frame.
    """
    support = radial_signals.Support(chart,positions)
    def measurements():
        n = 0
        seen = set()
        for i,(origin,band) in enumerate(tiles,1):
            item = sample(positions,support.tree,origin,band)
            key = tuple(map(int,origin))
            if key in seen:
                raise ValueError("Duplicate band tile")
            seen.add(key)
            if item is not None:
                n += len(item.index)
            if progress is not None and (i==1 or i%250==0):
                progress(i,n)
            yield item
    return leaf_fit.estimate(measurements(),chart,leaf_fit.OPTIONS["band"])
