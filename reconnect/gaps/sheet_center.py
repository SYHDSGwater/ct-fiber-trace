"""Estimate and inspect a sheet from a dense masked band field.

The demonstration generates a synthetic scan and an imperfect inverse
fit. The estimator receives band probabilities only. The true geometry
is used to manufacture observations and to measure error after fitting.
"""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from . import leaf_band,leaf_fit,leaf_geometry,leaf_lock,tifxyz
from .radial_chart import Cylinder


def estimate(chart,probability,valid=None):
    """Fit a dense 0..1 band array sampled at the nodes of Cylinder.at."""
    p = np.asarray(probability)
    if valid is None:
        valid = np.ones(p.shape,bool)
    if (p.shape!=chart.shape or valid.shape!=p.shape or valid.dtype!=bool
            or p.dtype.kind!="f" or not valid.any()):
        raise ValueError("Expected a nonempty masked floating band map matching the chart")
    def tiles():
        flat = p.reshape(-1)
        keep = valid.reshape(-1)
        for left in range(0,len(flat),2**18):
            block = slice(left,left+2**18)
            ids = np.flatnonzero(keep[block])+left
            values = flat[ids]
            if not np.isfinite(values).all() or np.any(values<0.) or np.any(values>1.):
                raise ValueError("Valid pixels must be probabilities in [0,1]")
            if len(ids):
                yield leaf_band.Tile(ids,np.ones_like(ids,dtype=np.float32),
                                     values.astype(np.float32,copy=False))
    return leaf_fit.estimate(tiles(),chart,leaf_fit.OPTIONS["band"])


def array(path,output):
    """Read the small public interchange format. No framework or cloud dependency."""
    if output.exists():
        raise FileExistsError(output)
    with np.load(path,allow_pickle=False)as payload:
        chart = Cylinder(**json.loads(payload["chart"].item()))
        field = estimate(chart,payload["band"],payload["valid"] if "valid" in payload else None)
    output.parent.mkdir(exist_ok=True,parents=True)
    field.save(output,dict(channel="band",source="dense-grid"))
    return leaf_lock.inspect(field)


def shift(z,a):
    return 3.2*np.cos(.057*z+9.*a)+2.7*np.sin(5.*a+.018*z)+1.3*np.cos(.035*z-17.*a)


def observation(chart,pitch):
    """A controlled example with noise, angular seams and incomplete support."""
    rng = np.random.default_rng(2633)
    i,j,k = np.ogrid[:chart.nz,:chart.na,:chart.nu]
    z = chart.z0+i*chart.dz
    u = chart.u0+k*chart.du
    turns = j/chart.na
    offset = shift(z,turns*2.*np.pi)/pitch
    phase = u-turns+offset
    distance = phase-np.rint(phase)
    band = .05+.85*np.exp(-.5*(distance/.145)**2)
    data = np.clip(band+rng.normal(0.,.055,band.shape),0.,1.).astype(np.float32)
    gap = (z>=312.)&(z<=384.)&(turns>=.38)&(turns<=.52)
    present = np.broadcast_to(~gap,data.shape).copy()
    return data,present


def radial_sample(lift,z,u):
    """Bilinear center displacement at continuous sheet coordinates (z,u)."""
    from scipy.ndimage import map_coordinates
    c = lift.chart
    z,u = np.broadcast_arrays(np.asarray(z,float),np.asarray(u,float))
    if not np.isfinite(z).all() or not np.isfinite(u).all():
        raise ValueError("Invalid surface coordinates")
    ij = np.stack([(z-c.z0)/c.dz,(u-c.u0)*c.na]).reshape(2,-1)
    return map_coordinates(lift.move,ij,order=1,mode="constant",cval=0.,
                           prefilter=False,output=np.float64).reshape(z.shape)


def example():
    """Return a paired mesh, the fitted layer field, and synthetic errors."""
    volume = leaf_geometry.Phantom()
    domain,pitch = volume.grid,volume.pitch
    chart = Cylinder(z0=0.,dz=domain.step,nz=181,na=domain.angular,u0=7.,nu=29)
    band,valid = observation(chart,pitch)
    field = estimate(chart,band,valid)
    rows,cols = np.indices(domain.shape)
    z,u = domain.spiral(rows,cols)
    angle = 2.*np.pi*(u-domain.turn)
    correction = radial_sample(field,z,u)
    original = shift(z,angle)
    def inverse(turn):
        radius = pitch*turn+volume.corrugation(z,angle)+original
        return np.stack([z,volume.axis+radius*np.sin(angle),
                         volume.axis+radius*np.cos(angle)],axis=-1).astype(np.float32)
    sheet = leaf_geometry.Sheet(domain,inverse(u),inverse(u+correction),
                                correction.astype(np.float32)).check()
    ideal = volume.surface().after
    before,after = [np.linalg.norm(p.astype(float)-ideal,axis=-1)
                    for p in (sheet.before,sheet.after)]
    stats = dict(vertices=int(before.size),baseline=float(before.mean()),adjusted=float(after.mean()),
                 baseline_p95=float(np.quantile(before,.95)),adjusted_p95=float(np.quantile(after,.95)),
                 max_shift=float(abs(correction).max()),fraction_improved=float((after<before).mean()))
    return sheet,field,stats


def demo(dest):
    from delivery.ox_leaf import build,record
    if dest.exists():
        raise FileExistsError(dest)
    sheet,field,report = example()
    volume = leaf_geometry.Phantom()
    build(sheet,dest,volume,"Synthetic roll  ·  Estimated sheet center",rows=3,cols=5,width=208)
    record(dest/"errors.json",report)
    field.save(dest/"lift.npz",dict(channel="band",source="simulated"))
    support = np.ones(sheet.domain.shape,bool)
    for key in ("before","after"):
        label = "synthetic-"+key
        tifxyz.store(dest/label,getattr(sheet,key),support,sheet.domain.step,level=0,name=label)
    print("Synthetic distances",json.dumps(report,allow_nan=False))
    return report


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    d = sub.add_parser("demo",help="Run a reproducible example without downloading data")
    d.add_argument("dest",type=Path)
    d.set_defaults(call=demo)
    f = sub.add_parser("fit",help="Fit a user-supplied dense band field")
    f.add_argument("path",type=Path)
    f.add_argument("output",type=Path)
    f.set_defaults(call=array)
    opts = vars(p.parse_args())
    print(json.dumps(opts.pop("call")(**opts),allow_nan=False,indent=2))
