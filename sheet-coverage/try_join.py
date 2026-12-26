"""Try three overlapping synthetic windows on a CPU with no external data."""
from __future__ import annotations
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from delivery import ox_leaf
from gaps import leaf_geometry, sheet_center, tifxyz
from gaps.radial_chart import Cylinder
from join_windows import stitch


def window(roll,domain,lift):
    i,j=np.indices(domain.shape)
    z=domain.start_z+domain.step*i
    # Evaluate repeated columns from one integer index to avoid phase drift.
    u=(domain.turn*domain.angular+j-domain.angular//8)/domain.angular
    angle=2.*np.pi*(u-np.rint(u))
    shift=sheet_center.radial_sample(lift,z,u)
    spread=sheet_center.shift(z,angle)
    def xyz(radial):
        r=roll.pitch*radial+roll.corrugation(z,angle)+spread
        return np.stack([z,roll.axis+r*np.sin(angle),roll.axis+r*np.cos(angle)],axis=-1).astype(np.float32)
    return leaf_geometry.Sheet(domain,xyz(u),xyz(u+shift),shift.astype(np.float32)).check()


def example():
    roll=leaf_geometry.Phantom()
    chart=Cylinder(z0=0.,dz=roll.grid.step,nz=181,na=roll.grid.angular,u0=6.,nu=37)
    band,valid=sheet_center.observation(chart,roll.pitch)
    lift=sheet_center.estimate(chart,band,valid)
    parts=[window(roll,replace(roll.grid,turn=i),lift)for i in (9,10,11)]
    joined=stitch(parts)
    direct=window(roll,joined.domain,lift)
    for k in ("before","after","turns"):
        np.testing.assert_array_equal(getattr(joined,k),getattr(direct,k))
    roll.grid=joined.domain
    ideal=roll.surface().after
    errors=[np.linalg.norm(grid.astype(float)-ideal,axis=-1)for grid in (joined.before,joined.after)]
    summary=dict(windows=len(parts),overlap_per_seam=int(roll.grid.rows*(roll.grid.angular//4+1)),
                 vertices=errors[0].size,initial=float(errors[0].mean()),adjusted=float(errors[1].mean()),
                 p95=[float(np.quantile(x,.95))for x in errors],identical_to_direct=True)
    return joined,roll,summary


def run(dest):
    if dest.exists():
        raise FileExistsError("Choose a fresh output directory")
    pair,roll,report=example()
    ox_leaf.build(pair,dest,roll,"Synthetic roll / three joined windows",rows=3,cols=9,width=208)
    valid=np.ones(pair.domain.shape,bool)
    for k in ("before","after"):
        path=dest/("synthetic-"+k)
        tifxyz.store(path,getattr(pair,k),valid,pair.domain.step,level=0,name=path.name)
        restored=tifxyz.load(path,level=0)
        np.testing.assert_array_equal(restored.points,getattr(pair,k))
        if not restored.valid.all():raise ValueError("Missing output samples")
    ox_leaf.record(dest/"errors.json",report)
    print("Synthetic",report)
    print("Open",dest/"review.html")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    run(**vars(p.parse_args()))
