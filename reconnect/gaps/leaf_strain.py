"""Interpolate from a predicted sheet center with a bound on radial strain."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from .leaf_lock import MAXIMUM,Lift,WithinTurn,inspect

PROFILES = ("smooth","bounded","linear")
PEAK = .1
RATE = .025


def envelope(x,axis,rate=RATE):
    """Midpoint of the greatest Lipschitz minorant and least majorant on a line."""
    if axis not in (0,1) or rate<=0. or x.ndim!=2:
        raise ValueError("Expected 2D array and positive rate")
    a = np.moveaxis(x,axis,-1).astype(float)
    r = rate*np.arange(a.shape[-1],dtype=float)
    def near(y):
        lower = np.minimum.accumulate(y-r,axis=-1)+r
        upper = np.minimum.accumulate((y+r)[...,::-1],axis=-1)[...,::-1]-r
        return np.minimum(lower,upper)
    return np.moveaxis(.5*(near(a)-near(-a)),-1,axis).astype(np.float32)


def reduce_strain(lift,profile="smooth"):
    if profile not in PROFILES:
        raise ValueError("Unknown strain profile")
    c,x = lift.check().chart,lift.move
    x = x.copy()
    if profile!="linear":
        x = PEAK*np.tanh(x/.12)
    if profile=="smooth":
        # Neighboring turns at the same polar angle are one revolution apart.
        a = c.na
        avg = .75*x
        avg[:,a:] += .125*x[:,:-a]
        avg[:,:-a] += .125*x[:,a:]
        x = gaussian_filter(avg,(2.,2.),mode="nearest",truncate=3.)
        # Intersect the rate bound with the distance to the zero support.
        x = envelope(envelope(x,1),0)
        i = np.arange(c.nz)
        j = np.arange(x.shape[1])
        z = np.minimum(i,c.nz-1-i)
        r = np.maximum(0.,np.minimum(j,x.shape[1]-1-j)-a//2)
        bound = (RATE*np.minimum(z[:,None],r[None,:])).astype(np.float32)
        x = np.maximum(-bound,np.minimum(bound,x))
    out = Lift(c,x.astype(np.float32)).check()
    diagnostics(out,profile)
    return out


def diagnostics(lift,profile):
    if profile not in PROFILES:
        raise ValueError("Unknown profile")
    info = inspect(lift)
    s = info["max_absolute"]
    if s>(MAXIMUM if profile=="linear" else PEAK)+1.e-6:
        raise ArithmeticError("Excess shift")
    if profile=="smooth" and max(info["largest_angular_change"],info["largest_axial_change"])>RATE+1.e-6:
        raise ArithmeticError("Excess difference")
    info.update(inverse_slope_min=1.-2.*s,inverse_slope_max=1.+2.*s,
                slope_min=1./(1.+2.*s),slope_max=1./(1.-2.*s))
    return info


def transform(x,d,inverse=False):
    """Map an original local depth x to the refined frame, or back."""
    x,d = np.broadcast_arrays(np.asarray(x,float),np.asarray(d,float))
    if (not np.isfinite(x).all() or not np.isfinite(d).all() or
            np.any(abs(x)>.5000001) or np.any(abs(d)>MAXIMUM+1.e-7)):
        raise ValueError("Bad normalized shift or depth")
    if inverse:
        return x+d*(1.-2.*abs(x))
    return np.where(x<d,(x-d)/(1.+2.*d),(x-d)/(1.-2.*d))


class LinearDepth(WithinTurn):
    """Fixed half-turn boundaries with one constant derivative per half."""
    def apply(self,s,inverse=False):
        import torch
        if s.shape[-1]!=3 or not torch.is_floating_point(s):
            raise ValueError("Expected spiral coordinates")
        c = self.chart
        p = s.reshape(-1,3)
        u = torch.linalg.vector_norm(p[:,1:],dim=1)/self.pitch
        live = torch.where((p[:,0]>c.z0)&(p[:,0]<c.z1)&(u>c.u0)&(u<c.u1))[0]
        if not len(live):
            return s
        q = p[live]
        depth = u[live]
        theta = torch.atan2(q[:,1],q[:,2])/(2.*np.pi)
        layer = torch.floor(depth-theta+.5)+theta
        x = (depth-layer).clamp(-.5,.5)
        z = (q[:,0]-c.z0)/c.dz
        a = ((layer-c.u0)*c.na).clamp(0,self.width-1)
        i = z.floor().long().clamp(0,c.nz-2)
        j = a.floor().long().clamp(0,self.width-2)
        f,g = (z-i).clamp(0.,1.),(a-j).clamp(0.,1.)
        k = i*self.width+j
        m = k+self.width
        v = self.knots
        d = (1.-f)*((1.-g)*v[k]+g*v[k+1])+f*((1.-g)*v[m]+g*v[m+1])
        if inverse:
            change = d*(1.-2.*x.abs())
        else:
            change = torch.where(x<d,-d*(.5+x)/(.5+d),-d*(.5-x)/(.5-d))
        out = p.clone()
        out[live,1:] = q[:,1:]*(1.+change/depth)[:,None]
        return out.reshape(s.shape)
