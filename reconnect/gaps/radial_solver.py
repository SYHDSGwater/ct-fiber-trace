"""Recover a smooth change in radial depth from subvolumes with free phase origins."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter

from .radial_chart import Correction,bound
from .radial_signals import center


@dataclass(frozen=True)
class Profile:
    iterations: int = 4
    ridge: float = .045
    offset: float = .70
    width: float = .38
    gain: float = 1.
    cap: float = .58
    rate: float = .70
    smooth: tuple[float,float,float] = (1.,1.,.8)
    weighting: str = "band"

    def __post_init__(self):
        if (not isinstance(self.iterations,int) or self.iterations<1 or self.ridge<=0 or
                not 0<=self.offset<=1 or self.width<=0 or self.gain<=0 or self.cap<=0 or
                not 0<self.rate<1 or len(self.smooth)!=3 or min(self.smooth)<0 or
                self.weighting not in ("band","equal","bright") or
                not np.isfinite([self.ridge,self.width,self.gain,self.cap,*self.smooth]).all()):
            raise ValueError("Invalid radial adjustment parameters")


def smooth(x,width):
    return gaussian_filter(x,width,mode=("nearest","wrap","nearest"),truncate=3.)


def ramp(n,span):
    t = np.arange(n)
    a = np.clip(np.minimum(t,n-1-t)/span,0.,1.).astype(np.float32)
    return a*a*(3.-2.*a)


def blend(observations,chart,prev,fit,iteration):
    top = np.zeros(prev.size,np.float32)
    mass = np.zeros_like(top)
    flat = prev.reshape(-1)
    active = 0
    for item in observations:
        if item is None or item.quality<=0.:
            continue
        idx = item.index
        if fit.weighting=="equal":
            base = item.window
        elif fit.weighting=="bright":
            base = item.window*(.1+.9*np.clip(item.gray/128.,0.,1.)**2)
        else:
            base = item.weights()
        prior = flat[idx]
        adjustment = item.error
        if iteration and fit.offset:
            # Restore a fraction of the fitted local DC component. A global
            # constant remains tied to the original cylindrical coordinates.
            change = center(item.error-prior,base,fit.width)
            adjustment = item.error-fit.offset*change
        weight = (fit.width*item.quality)*base/np.hypot(fit.width,adjustment-prior)
        # Each chart position has at most one sample from this cube.
        top[idx] += weight*adjustment
        mass[idx] += weight
        active += 1
    if not active:
        raise ValueError("No oriented, nonconstant CT measurements")
    top = top.reshape(chart.shape)
    mass = mass.reshape(chart.shape)
    if max(fit.smooth)>0:
        top = smooth(top,fit.smooth)
        mass = smooth(mass,fit.smooth)
    top /= mass+np.float32(fit.ridge)
    return top,mass


def project(chart,trial,fit):
    # Preserve coordinates in the complement of the open cylindrical slab.
    trial = np.tanh(trial*(fit.gain/fit.cap))*fit.cap
    trial *= ramp(chart.nz,min((chart.nz-1)/3,120./chart.dz))[:,None,None]
    trial *= ramp(chart.nu,min((chart.nu-1)/3,2./chart.du))[None,None,:]
    return bound(trial,chart.du,fit.rate)


def solve(observations,chart,fit=Profile(),callback=None):
    if iter(observations) is observations:
        raise ValueError("Need a repeatable collection of cubes")
    current = np.zeros(chart.shape,np.float32)
    for i in range(fit.iterations):
        trial,mass = blend(observations,chart,current,fit,i)
        delta = project(chart,trial,fit)
        if callback is not None:
            callback(i+1,current,delta,mass)
        current = delta
    return Correction(chart,current).check()


def summarize(correction):
    c = correction.check().chart
    d = correction.delta
    scale = 1.+np.diff(d,axis=-1)/c.du
    return dict(nodes=int(d.size),moved=int(np.count_nonzero(d)),mean_shift=float(d.mean()),
                mean_absolute=float(np.mean(abs(d))),max_absolute=float(np.max(abs(d))),
                p95_absolute=float(np.quantile(abs(d),.95)),
                slope_min=float(np.min(scale)),slope_max=float(np.max(scale)),
                max_dz=float(np.max(abs(np.diff(d,axis=0)))/c.dz),
                max_angle_step=float(np.max(abs(d-np.roll(d,1,axis=1)))))
