"""Inspect the same marked neighborhoods at finer parameter steps.

This is a local, post-hoc diagnostic. It neither changes the correction
nor replaces the original meshes or benchmark measurements.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

import face_change
from delivery import ox_data,ox_model,ox_positions,ox_precise,ox_sheet,ox_workflow
from gaps import leaf_contacts,leaf_geometry,sheet_precision
from far_window import configure


def combine(rectangles):
    """Merge touching boxes, then repeat if the new bounding box touches more."""
    pending=sorted(rectangles)
    merged=[]
    while pending:
        a=pending.pop()
        joined=False
        for i,b in enumerate(merged):
            if a[0]>b[2] or b[0]>a[2] or a[1]>b[3] or b[1]>a[3]:
                continue
            merged.pop(i)
            pending.append((min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])))
            joined=True
            break
        if not joined:
            merged.append(a)
    return sorted(merged)


def boxes(groups,shape,pad=4):
    h,w=shape
    expanded=[]
    for item in groups:
        i,j,k,l=item["box"]
        if not (0<=i<k<h and 0<=j<l<w):
            raise ValueError("Invalid local bounds")
        expanded.append((max(0,i-pad),max(0,j-pad),min(h-1,k+pad),min(w-1,l+pad)))
    return combine(expanded)


def project(domain,frame,factor,pitch,base,warp):
    i,j,k,l=frame
    height=(k-i)*factor+1
    width=(l-j)*factor+1
    rows=i+np.arange(height,dtype=float)[:,None]/factor
    cols=j+np.arange(width,dtype=float)[None,:]/factor
    z,u=domain.spiral(rows,cols)
    grid=sheet_precision.spiral(z,u,pitch).reshape(-1,3)
    return tuple(ox_precise.project(base,grid,w).reshape(height,width,3)for w in (None,warp))


def measure(a,b,spacing):
    dot=face_change.cosine(a,b)
    x,y=[leaf_contacts.inspect(p,spacing)for p in (a,b)]
    return dict(triangles=dot.size,opposed=int((dot<=0.).sum()),
                max_angle=float(np.degrees(np.arccos(dot.min()))),
                before=len(x.cross),after=len(y.cross),added=len(y.cross-x.cross),
                removed=len(x.cross-y.cross),
                degenerate_before=len(x.small),degenerate_after=len(y.small))


def total(batch):
    if not batch:
        return {"windows":0}
    return dict(windows=len(batch),**{
        k:(max if k=="max_angle"else sum)(x[k]for x in batch)for k in batch[0]})


def run(data,plan,field,sheet,flags,dest,*,threads=3):
    if dest.exists():
        raise FileExistsError(dest)
    configure(threads)
    mapped,meta=leaf_geometry.Sheet.load(sheet)
    marks=json.loads((flags/"locations.json").read_bytes())
    if (marks["source"]!=ox_positions.hash_file(sheet) or
            meta["correction"]!=ox_positions.hash_file(field) or meta["profile"]!="inner-band"):
        raise ValueError("Field, flags and surface do not match")
    seed=meta["seed"]
    if meta["state"]!=ox_model.STATE[seed]:
        raise ValueError("Different starting fit")
    lift,header,_=ox_sheet.read(plan,seed,field)
    if meta["plan"]!=header["inputs"]["plan"] or meta["observations"]!=header["inputs"]["ledger"]:
        raise ValueError("Different observation bank")
    ox_data.setup(data)
    ck=ox_model.state(data,seed)
    net=ox_model.build(data,ck)
    base=net.get_slice_to_spiral_transform()
    pitch=float(net.get_dr_per_winding().detach())
    warp=ox_sheet.attach(base,pitch,lift).warp
    zones=boxes(marks["groups"],mapped.domain.shape)
    rec=dict(groups=len(marks["groups"]),regions=len(zones),coarse_error=0.,levels=[])
    for factor in (1,2,4,8):
        checks=[]
        for frame in zones:
            i,j,k,l=frame
            x,y=project(mapped.domain,frame,factor,pitch,base,warp)
            for loc,view in ((x,mapped.before),(y,mapped.after)):
                a=view[i:k+1,j:l+1].astype(float)
                delta=np.linalg.norm(loc[::factor,::factor]-a,axis=-1)
                rec["coarse_error"]=max(rec["coarse_error"],float(delta.max()))
            checks.append(measure(x,y,mapped.domain.step/factor))
        rec["levels"].append(dict(factor=factor,**total(checks)))
        print("Sampling",seed,rec["levels"][-1],flush=True)
    print("Maximum coarse-vertex discrepancy",rec["coarse_error"],flush=True)
    ox_workflow.write(dest,rec)
    return rec


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("data","plan","field","sheet","flags","dest"):
        p.add_argument(k,type=Path)
    p.add_argument("--threads",type=int,default=3)
    run(**vars(p.parse_args()))
