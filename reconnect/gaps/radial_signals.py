"""Compare independent local CT phases with a cylindrical coordinate field."""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .cell_model import LIMIT,PITCH,SIDE


def taper(distance,inner=40.,outer=72.):
    """The two weights in an overlap of regularly spaced cubes add to one."""
    if not 0<=inner<outer:
        raise ValueError("Invalid overlap")
    t = np.clip((outer-np.abs(distance))/(outer-inner),0.,1.)
    return t*t*(3.-2.*t)


def observe(tensor,local):
    return map_coordinates(tensor.astype(np.float32),local.T,order=1,mode="nearest",prefilter=False)


class Support:
    """Find chart samples actually seen in each physical field."""
    def __init__(self,chart,positions):
        if (positions.shape!=(int(np.prod(chart.shape)),3) or
                not np.isfinite(positions).all()):
            raise ValueError("Missing chart positions")
        self.positions = positions
        self.chart = chart
        self.tree = cKDTree(positions,balanced_tree=False,compact_nodes=False,leafsize=64)

    def crop(self,origin,field):
        field.check()
        center = np.asarray(origin,dtype=float)+SIDE//2
        ids = np.asarray(self.tree.query_ball_point(center,LIMIT,p=np.inf,return_sorted=True),np.int32)
        shift = (self.positions[ids]-center).astype(np.float32)
        window = np.prod(taper(shift,outer=LIMIT),axis=1)
        use = window>1.e-7
        x = (shift[use]+LIMIT)/PITCH
        return align(self.chart,ids[use],window[use],observe(field.phase,x),
                     observe(field.band,x)/255.,observe(field.ct,x))


def center(values,weights,width=.35):
    """Pseudo-Huber estimate of a single free local phase offset."""
    if (values.ndim!=1 or weights.shape!=values.shape or width<=0 or
            not np.isfinite(values).all() or not np.isfinite(weights).all()
            or np.any(weights<0) or weights.sum()<=0):
        raise ValueError("Invalid gauge observations")
    mean = np.average(values,weights=weights)
    for _ in range(6):
        w = weights/np.hypot(width,values-mean)
        mean = np.average(values,weights=w)
    return float(mean)


def profile(chart,ids,window):
    """Lift angles about the circular mean. The seam then adds a whole turn."""
    angle = ((ids//chart.nu)%chart.na).astype(float)/chart.na
    u = chart.u0+chart.du*(ids%chart.nu)
    moment = np.average(np.exp((2j*np.pi)*angle),weights=window)
    reference = np.angle(moment)/(2.*np.pi)
    unrolled = angle-np.rint(angle-reference)
    return u-unrolled,float(abs(moment))


@dataclass
class Signal:
    index: np.ndarray
    window: np.ndarray
    band: np.ndarray
    gray: np.ndarray
    error: np.ndarray
    sign: int
    bias: float
    coefficient: float
    quality: float

    def __len__(self):
        return len(self.index)

    def weights(self):
        return self.window*(.1+.9*self.band*self.band)


def align(chart,ids,window,phase,band,gray):
    """Match sign by covariance, then remove the arbitrary offset of the cube."""
    if (ids.ndim!=1 or ids.dtype.kind not in "ui" or
            any(a.shape!=ids.shape or not np.isfinite(a).all() for a in (window,phase,band,gray))
            or (window<=0).any() or (window>1.00001).any() or (band<0).any() or (band>1.00001).any()
            or (gray<0).any() or (gray>255.0001).any()
            or (ids<0).any() or (ids>=np.prod(chart.shape)).any() or np.any(ids[1:]<=ids[:-1])):
        raise ValueError("Invalid field samples")
    if len(ids)<8 or window.sum()<2.:
        return None
    ref,focus = profile(chart,ids,window)
    p = phase.astype(np.float64)
    b = np.clip(band,0.,1.)
    weights = window.astype(np.float64)*(.10+.90*b*b)
    w = weights/weights.sum()
    x = p-np.sum(w*p)
    y = ref-np.sum(w*ref)
    cov = np.sum(w*x*y)
    sx = np.sqrt(np.sum(w*x*x))
    sy = np.sqrt(np.sum(w*y*y))
    corr = float(np.clip(abs(cov)/max(sx*sy,1.e-12),0.,1.))
    sign = 1 if cov>=0. else -1
    residual = sign*p-ref
    bias = center(residual,weights)
    # Suppress sign ambiguity and near-constant or ill-conditioned fields.
    strength = np.clip((corr-.25)/.50,0.,1.)*np.clip((min(sx,sy)-.10)/.40,0.,1.)
    quality = float(strength*np.clip((focus-.90)/.08,0.,1.))
    return Signal(ids.astype(np.int32,copy=False),window.astype(np.float32,copy=False),
                  b.astype(np.float32,copy=False),gray.astype(np.float32,copy=False),
                  (residual-bias).astype(np.float32),sign,bias,corr,quality)
