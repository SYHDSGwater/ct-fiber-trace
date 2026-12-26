"""Export a chosen window from a completed FR20 Band correction without rerunning Atlas.

Specify z bounds in working, not full-resolution, voxels. The two tifxyz
exports use original-volume coordinates. Supplying --ct builds a local
comparison from the given cache. Only --fetch permits missing CT reads.
"""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np

from delivery import ox_data, ox_leaf, ox_model, ox_plan, ox_positions
from delivery import ox_sheet, ox_volume, ox_workflow
from gaps.leaf_geometry import Domain
from gaps import sheet_precision
from far_window import PLAN, SEEDS, configure


def select(chart,turn,start,stop):
    """Include both z endpoints and one eighth of a turn on each side."""
    if not all(type(v) is int for v in (turn,start,stop)):
        raise ValueError("Use integer turn and height limits")
    if start < chart.z0 or stop > chart.z1:
        raise ValueError(f"Both heights must lie within {chart.z0:g} to {chart.z1:g}")
    if stop-start < 128 or (stop-start)%4:
        raise ValueError("Use an extent of at least 128 working voxels and a multiple of four")
    if turn-.125 < chart.u0+.5 or turn+1.125 > chart.u1-.5:
        raise ValueError("The selected turn and overlap run into the radial boundary")
    return Domain(turn=turn,start_z=float(start),step=4.,rows=(stop-start)//4+1,angular=1536)


def region_of(plan):
    c,_,pin=ox_plan.read(plan)
    regions=dict(ox_workflow.PLANS,far=PLAN)
    known=[k for k,v in regions.items()if v==pin]
    if len(known)!=1:
        raise ValueError("Use the published strip, full or far region")
    return c,known[0],pin


def export(data,plan,field,dest,*,turn,start,stop,seed="s1",ct=None,fetch=False,
           threads=3,contacts=False):
    if dest.exists():
        raise FileExistsError("Choose a fresh destination")
    if seed not in SEEDS or (fetch and ct is None):
        raise ValueError("Choose a seed and specify --ct when enabling CT downloads")
    if ct is not None and (dest.resolve().is_relative_to(ct.resolve()) or
                           ct.resolve().is_relative_to(dest.resolve())):
        raise ValueError("Use separate output and CT cache directories")
    t0=time.monotonic()
    chart,group,pin=region_of(plan)
    domain=select(chart,turn,start,stop)
    if contacts:
        from gaps import crossing
        if not crossing.COMPILED:
            raise RuntimeError("Install Numba for --contacts, or omit that flag for mesh export")
    configure(threads)
    lift,meta,src=ox_sheet.read(plan,seed,field)
    if meta["channel"]!="band" or lift.chart!=chart:
        raise ValueError("Expected a completed Band field for this window")
    ox_data.setup(data)
    state=ox_model.state(data,seed)
    net=ox_model.build(data,state)
    pitch=float(net.get_dr_per_winding().detach())
    tr=ox_sheet.attach(net.get_slice_to_spiral_transform(),pitch,lift)
    pair=sheet_precision.map_sheet(tr,pitch,domain)
    for grid in (pair.before,pair.after):
        if (not np.isfinite(grid).all() or np.any(grid<0) or
                np.any(grid>=np.asarray(ox_plan.SHAPE))):
            raise ArithmeticError("Projected window is outside the CT. Inspect the initial fit.")
    label=f"{group}-t{turn}-z{start}-{stop}"
    dest.mkdir(parents=True,exist_ok=False)
    stats=ox_sheet.save(dest/"sheet.npz",pair,src,meta,seed,pitch)
    ox_workflow.output_surfaces(dest/"surfaces",pair,seed,"band",label)
    if contacts:
        from gaps.leaf_contacts import compare
        stats["contact_screen"]=compare(pair)
    ox_workflow.write(dest/"geometry.json",stats)
    if ct is not None:
        volume=ox_volume.CT(ct,fetch=fetch,keep=128)
        title=f"Oxford FR20 / {seed.upper()} / {label}"
        ox_leaf.build(pair,dest/"review",volume,title,rows=3,cols=9,half=(12,32))
    doc=dict(domain=asdict(domain),plan=pin,region=group,seed=seed,
             state=ox_model.STATE[seed],field=ox_positions.hash_file(src),
             sheet=ox_positions.hash_file(dest/"sheet.npz"),
             contacts=contacts,review=ct is not None,unreviewed=True,
             input_level=2,export_level=0,elapsed_seconds=round(time.monotonic()-t0,2))
    ox_workflow.write(dest/"record.json",doc)
    print("Window",group,domain.shape,doc["elapsed_seconds"],"seconds",flush=True)
    return doc


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    for name in ("data","plan","field"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("turn","start","stop"):
        p.add_argument("--"+name,type=int,required=True)
    p.add_argument("--seed",choices=SEEDS,default="s1")
    p.add_argument("--ct",type=Path)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--contacts",action="store_true")
    p.add_argument("--threads",type=int,default=3)
    export(**vars(p.parse_args()))
