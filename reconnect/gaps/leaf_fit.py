"""Estimate layer centers using periodic evidence on a frozen spiral grid."""
from __future__ import annotations

from dataclasses import dataclass,replace
import numpy as np
from scipy.ndimage import convolve1d,gaussian_filter

from .leaf_lock import Lift,MAXIMUM,width
from .radial_solver import ramp,smooth


@dataclass(frozen=True)
class Settings:
    channel: str = "phase"
    sigma: float = .20
    concentration: float = 5.
    spatial: float = .85
    radial: float = .7
    surface: float = 1.25

    def __post_init__(self):
        if (self.channel not in ("phase","relative","band","intensity") or
                not .03<=self.sigma<=.5 or not 0.<self.concentration<=30. or
                not all(0.<=t<=5. for t in (self.spatial,self.radial,self.surface))):
            raise ValueError("Unexpected channel or smoothing")


PRIMARY = Settings()
OPTIONS = {opt:replace(PRIMARY,channel=opt) for opt in ("phase","relative","band","intensity")}


def phasor(items,c,settings):
    """Average signed phases after removing the nominal coordinate, modulo one."""
    top = np.zeros(int(np.prod(c.shape)),np.complex64)
    mass = np.zeros(top.size,np.float32)
    for t in items:
        if t is None or t.quality<=0.:
            continue
        idx = t.index
        w = t.quality*t.window*(.16+.84*t.band)
        a = t.error
        if settings.channel=="phase":
            # Sign and the local *integer* origin have no effect on the
            # targeted zero set after alignment and wrapping.
            a = a+np.float32(t.bias-round(t.bias))
        phi = a*(2.*np.pi)
        top[idx] += w*(np.cos(phi)+1j*np.sin(phi))
        mass[idx] += w
    if not np.any(mass>0.):
        raise ValueError("No oriented surface evidence")
    sig = (settings.spatial,settings.spatial,settings.radial)
    z = smooth(top.reshape(c.shape),sig)
    z /= smooth(mass.reshape(c.shape),sig)+np.float32(.055)
    return z


def harmonic(items,c,settings):
    """First harmonic of the band response or brightness over a one-turn window."""
    if c.du!=.25:
        raise ValueError("Harmonic readout needs four radial samples per turn")
    signal = np.zeros(int(np.prod(c.shape)),np.float32)
    mass = np.zeros_like(signal)
    band = settings.channel=="band"
    for t in items:
        if t is None:
            continue
        value = t.band if band else t.gray/255.
        signal[t.index] += t.window*value
        mass[t.index] += t.window
    if not np.any(mass>0.):
        raise ValueError("Missing measurements")
    intensity = (signal/np.maximum(mass,1.e-6)).reshape(c.shape)
    good = (mass.reshape(c.shape)>.08).astype(np.float32)
    radius = np.arange(c.nu)*c.du+c.u0
    phase = radius[None,:]-np.arange(c.na)[:,None]/c.na
    basis = np.exp(-2j*np.pi*phase).astype(np.complex64)
    weights = np.array([1.,2.,2.,2.,1.],np.float32)/8.
    def average(x):
        return convolve1d(x,weights,axis=-1,mode="constant",cval=0.)
    # Do not turn missing radial neighbors into apparent edges.
    support = (average(good)>.999).astype(np.float32)
    z = average(intensity*basis[None,:,:])*support
    mean = average(intensity)*support
    sig = (settings.spatial,settings.spatial,0.)
    z = smooth(z,sig)
    z *= np.float32(2. if band else 3.5)/(smooth(mean,sig)+.04)
    z /= np.maximum(1.,abs(z))
    return z


def sample_helicoid(volume,c):
    """At every angle, read out each integer turn at its own nominal radius."""
    if volume.shape!=c.shape:
        raise ValueError("Unexpected grid shape")
    indices = np.arange(width(c))
    j = indices%c.na
    r = indices/(c.na*c.du)
    a = np.clip(np.floor(r).astype(int),0,c.nu-2)
    t = np.clip(r-a,0.,1.).astype(np.float32)
    result = np.empty((c.nz,len(j)),volume.dtype)
    for start in range(0,c.nz,32):
        x = volume[start:start+32]
        result[start:start+32] = (1.-t)*x[:,j,a]+t*x[:,j,a+1]
    return result


def posterior(response,settings):
    """Bounded displacement from an even Gaussian prior and a circular likelihood."""
    if not np.isfinite(response).all():
        raise ValueError("Invalid phase response")
    # Integrate +/- 3/8 turn by symmetric trapezoidal quadrature. Separate
    # the two sides to keep a real, symmetric response exactly centered.
    numerator = np.zeros(response.shape,np.float32)
    denominator = np.exp(settings.concentration*response.real)
    for i in range(1,17):
        d = i*(.375/16)
        a = 2.*np.pi*d
        b = -.5*(d/settings.sigma)**2
        scale = .5 if i==16 else 1.
        shift = float(settings.concentration*np.sin(a))*response.imag
        main = float(settings.concentration*np.cos(a))*response.real+b
        pos,neg = np.exp(main-shift),np.exp(main+shift)
        numerator += float(d*scale)*(pos-neg)
        denominator += scale*(pos+neg)
    return np.clip(numerator/denominator,-MAXIMUM,MAXIMUM).astype(np.float32)


def estimate(items,c,settings=PRIMARY):
    """The endpoints outside the cylinder remain fixed, including their half-turn support."""
    width(c)
    read = phasor if settings.channel in ("phase","relative") else harmonic
    response = sample_helicoid(read(items,c,settings),c)
    x = posterior(response,settings)
    if settings.surface:
        x = gaussian_filter(x,settings.surface,mode="nearest",truncate=3.)
    t = np.zeros(x.shape[1],np.float32)
    n = c.na//2
    t[n:-n] = ramp(len(t)-2*n,min(c.na*1.5,(len(t)-2*n-1)/3.))
    x *= t[None]
    x *= ramp(c.nz,min(120./c.dz,(c.nz-1)/3.))[:,None]
    return Lift(c,x).check()
