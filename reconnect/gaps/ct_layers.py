"""Obtain a winding refinement from CT and the inverse coordinates of a fit.

No surface predictor or learned parameters are needed by this estimator.
The resulting field describes shifts relative to the original spiral.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import leaf_fit,radial_signals


class Measurement(NamedTuple):
    index: np.ndarray
    window: np.ndarray
    gray: np.ndarray


def sample(positions,tree,center,read_box):
    """Use the same overlap support as the full 192-cube comparison."""
    center = np.asarray(center)
    if center.shape!=(3,) or center.dtype.kind not in "iu" or np.any(center<72):
        raise ValueError("Expected an interior grid center")
    ids = np.asarray(tree.query_ball_point(center,72.,p=np.inf,return_sorted=True),np.int32)
    v = (positions[ids]-center.astype(float)).astype(np.float32)
    weights = np.prod(radial_signals.taper(v,outer=72.),axis=1)
    live = weights>1.e-7
    ids,weights = ids[live],weights[live]
    if len(ids)<8 or weights.sum()<2.:
        return None
    # The reader takes inclusive integer limits. The field comparison
    # cropped the same sublattice after loading an additional margin.
    cube = read_box(center-72,center+72)
    if cube.shape!=(145,145,145) or cube.dtype!=np.uint8:
        raise ValueError("Expected a 145-cube of uint8 CT")
    values = radial_signals.observe(cube[::3,::3,::3],(v[live]+72.)/3.)
    return Measurement(ids,weights.astype(np.float32,copy=False),values.astype(np.float32,copy=False))


def refine(chart,positions,origins,read_box,*,progress=None):
    """Return an invertible within-winding displacement using a CPU.

    positions is N by 3 in scan ZYX, in the order of Cylinder.at.
    origins are integer starts of the 192-cubes in the same coordinates.
    read_box(lo,hi) supplies a byte image at the fit resolution.
    """
    sites = np.asarray(origins)
    if (sites.ndim!=2 or not len(sites) or sites.shape[1]!=3 or sites.dtype.kind not in "iu"
            or (sites<0).any() or len(np.unique(sites,axis=0))!=len(sites)):
        raise ValueError("Need distinct nonnegative window starts")
    support = radial_signals.Support(chart,positions)
    def values():
        total = 0
        for i,origin in enumerate(sites,1):
            result = sample(positions,support.tree,origin.astype(np.int64)+96,read_box)
            if result is not None:
                total += len(result.index)
            yield result
            if progress and (i==1 or i%250==0 or i==len(sites)):
                progress(i,len(sites),total)
    return leaf_fit.estimate(values(),chart,leaf_fit.OPTIONS["intensity"])
