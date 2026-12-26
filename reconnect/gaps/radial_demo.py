"""Synthetic cylindrical CT phase with sign flips, offsets and a known wave."""
from __future__ import annotations
import numpy as np

from .cell_model import Field,SITES
from .radial_chart import Cylinder
from .radial_signals import Support
from .radial_solver import solve,summarize,Profile

PITCH = 19.
AXIS = np.array([800.,800.])


def truth(z,a,u,c):
    v = (z-c.z0)/(c.z1-c.z0)
    r = (u-c.u0)/(c.u1-c.u0)
    envelope = np.clip(np.minimum.reduce([v,1-v,r,1-r])*4.,0.,1.)
    return .29*envelope*np.sin(7*a+z/29.+.15*u)*np.cos(z/23.-a)


def simulate(c,origin,sign,bias):
    x = (SITES+origin).astype(np.float32)
    x[...,1:] -= AXIS
    z,y,w = np.moveaxis(x,-1,0)
    a = np.arctan2(y,w)
    center = x[24,24,24]
    t = (a-np.arctan2(center[1],center[2]))/(2.*np.pi)
    phase = a/(2.*np.pi)-np.rint(t)
    u = np.hypot(y,w)/PITCH
    q = u-phase+truth(z,a,u,c)
    phi = sign*(q+bias)
    band = (132.+108.*np.cos(2.*np.pi*q)).astype(np.uint8)
    gray = (150.-73.*np.sin(2.*np.pi*q)).astype(np.uint8)
    return Field(phi.astype(np.float16),band,gray)


def observations(key=218):
    c = Cylinder(834.,6.,33,144,6.,.25,25)
    ids = np.arange(np.prod(c.shape))
    positions = c.at(ids,PITCH)
    z,y,x = positions.astype(float).T
    actual = truth(z,np.arctan2(y,x),np.hypot(y,x)/PITCH,c).reshape(c.shape)
    positions[:,1:] += AXIS
    platform = Support(c,positions)
    rng = np.random.default_rng(key)
    origins = np.unique(np.floor((positions-96.)/112.+.5).astype(int)*112,axis=0)
    rows = []
    for origin in origins:
        side = rng.choice([-1,1])
        signals = simulate(c,origin,side,rng.uniform(-24.,24.))
        item = platform.crop(origin,signals)
        if item is not None:
            rows.append(item)
    return c,actual,rows


def demo(key=218,profile=Profile()):
    c,actual,rows = observations(key)
    result = solve(rows,c,profile)
    return result,dict(cubes=len(rows),negative=sum(r.sign==-1 for r in rows),
                       reference_mae=float(np.mean(abs(actual))),
                       method_mae=float(np.mean(abs(actual-result.delta))),
                       **summarize(result))


if __name__=="__main__":
    import argparse,json
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",type=Path)
    a = p.parse_args()
    r,d = demo()
    print(json.dumps(d,indent=2,allow_nan=False))
    if a.dest:
        r.save(a.dest,{"synthetic":True})
