"""Compare released FR20 fits to the near or far Band correction.

Write detailed results to a fresh, private directory. The separate summary
command excludes coordinates, individual measurements and reference arrays.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import time
from unittest.mock import patch

import numpy as np

import far_window
import graph_centers
from delivery import ox_data, ox_distance, ox_fibers, ox_gate, ox_graph
from delivery import ox_model, ox_patchscore, ox_plan, ox_positions, ox_precise
from delivery import ox_reference, ox_sheet, ox_workflow
from gaps import sheet_distance, sheet_precision

PLANS = {"near":ox_workflow.PLANS["full"],"far":far_window.PLAN}


def check_inputs(plan,correction,scope,seed):
    if scope not in PLANS or seed not in far_window.SEEDS:
        raise ValueError("Unknown experimental group")
    c,_,signature=ox_plan.read(plan)
    if signature!=PLANS[scope]:
        raise ValueError("Unexpected plan for this analysis")
    field,meta,src=ox_sheet.read(plan,seed,correction)
    if meta["channel"]!="band" or field.chart!=c:
        raise ValueError("Only Band is part of this study")
    return field,dict(scope=scope,seed=seed,plan=signature,method="band",
                      state=ox_model.STATE[seed],correction=ox_positions.hash_file(src),
                      ledger=meta["inputs"]["ledger"])


def in_chart(chart,z,u):
    return (z>chart.z0)&(z<chart.z1)&(u>chart.u0)&(u<chart.u1)


def write_npz(path,**kw):
    with path.open("xb") as out:
        np.savez_compressed(out,**kw)


def measure_anchors(data,ck,tr,dr,warp,dest):
    records=json.loads(ox_data.read(data,"anchors/anchors_held_records.json"))
    truth,tag,z,u,off,reject=ox_fibers.locate(records,ck,tr,dr)
    n=len(tag)
    if n!=3522 or len(np.unique(tag))!=22:
        raise ValueError("Inconsistent held fiber count")
    locations=sheet_distance.locate(np.tile(z,2),u.ravel())
    grid=sheet_precision.vertices(locations,float(dr))
    support=in_chart(warp.chart,z[None,:],u)
    references=np.tile(truth,(2,1))
    values=[]
    for method in (None,warp):
        v=ox_precise.project(tr,grid,method)
        _,d,f=locations.measure(v,references)
        values.append(np.stack([d,f]).reshape(2,2,n))
    write_npz(dest,distance=np.stack(values),support=support,tag=tag,off=off,reject=reject)
    return int(off.sum())


def trace_check(data,seed,ck,tr,dr,method,out):
    """Hold fixed the original 51 lines, cells and two winding assignments."""
    import s1_score as ref
    reports={}
    for name,transform in (("initial",tr),("band",method)):
        x=ox_reference.score(data,out/name,seed,ck,transform,dr,baseline=(name=="initial"))
        reports[name]=ox_reference.summarize(x)
    with patch.object(ref.S,"D",str((out/"initial").resolve())):
        lines=ref.S.load_lines(str(ox_data.lines(data)),8)
    truth,counts,loc=ox_distance.locations(tr,float(dr),lines)
    grid=sheet_precision.vertices(loc,float(dr))
    points=np.tile(truth,(2,1))
    original=ox_precise.project(tr,grid,None)
    moved=ox_precise.project(tr,grid,method.warp)
    dist0=loc.measure(original,points)[1].reshape(2,-1)
    dist1=loc.measure(moved,points)[1].reshape(2,-1)
    if dist0.shape!=(2,152139) or len(counts)!=51:
        raise ValueError("Unexpected manual reference set")
    delta=np.linalg.norm(moved.astype(float)-original,axis=1)
    reports["geometry"]=dict(vertices=len(grid),vertices_moved=int((delta>0).sum()),
                             max_motion=float(delta.max()),
                             initial_capped=np.minimum(dist0,24.).mean(axis=1).tolist(),
                             band_capped=np.minimum(dist1,24.).mean(axis=1).tolist(),
                             max_abs_change=float(np.max(np.abs(dist1-dist0))))
    return reports


def measure_seed(data,plan,correction,seed,scope,out,*,threads=3):
    import torch
    ox_data.setup(data)
    torch.set_num_threads(threads)
    field,doc=check_inputs(plan,correction,scope,seed)
    ck=ox_model.state(data,seed)
    net=ox_model.build(data,ck)
    tr=net.get_slice_to_spiral_transform()
    dr=net.get_dr_per_winding().detach()
    method=ox_sheet.attach(tr,dr,field)
    out.mkdir(parents=True,exist_ok=False)
    print("Checking lines and fibers",seed,scope,flush=True)
    report=trace_check(data,seed,ck,tr,dr,method,out/"lines")
    off=measure_anchors(data,ck,tr,dr,method.warp,out/"fibers.npz")
    if off!=report["initial"]["anchors_held_off"]:
        raise ValueError("Different held-annotation assignments")
    print("Checking original patch targets",seed,scope,flush=True)
    torch.set_num_threads(1)
    # The baseline and adjusted official patch scorers run with identical settings.
    ref,w,tag,z,u,selected,original=graph_centers.assign(data,ck,tr,dr,seed)
    score=ox_patchscore.score(data,seed,out/"satisfied.npz",ck,method,dr)
    report["patches"]=dict(initial=original,band=score["fraction"])
    torch.set_num_threads(threads)
    support=selected & in_chart(field.chart,z,u)
    values=np.full((2,2,len(z)),np.nan,dtype=np.float64)
    values[:,:,selected]=graph_centers.measure(
        tr,dr,method.warp,ref[selected].astype(float),z[selected],u[selected])
    header=dict(doc,baseline=original,sample=hashlib.sha256(ref.tobytes()).hexdigest())
    write_npz(out/"quads.npz",meta=json.dumps(header,allow_nan=False,sort_keys=True),
              heights=ref[:,0],tag=tag,area=w,eligible=selected,
              support=support,distance=values)
    doc["hashes"]={k:ox_positions.hash_file(out/k)for k in ("fibers.npz","quads.npz","satisfied.npz")}
    doc["measurements"]=report
    ox_workflow.write(out/"record.json",doc)
    print("Checked",scope,seed,report["patches"],report["geometry"],flush=True)


def run(data,plan,first,second,scope,dest,*,threads=3,fetch=False):
    if dest.exists():
        raise FileExistsError(dest)
    far_window.configure(threads)
    start=time.monotonic()
    records=[check_inputs(plan,path,scope,seed)[1]for path,seed in
             zip((first,second),far_window.SEEDS,strict=True)]
    if records[0]["ledger"]!=records[1]["ledger"] or not records[0]["ledger"]:
        raise ValueError("The two fits must use the same observation bank")
    ox_data.prepare(data,fetch=fetch,score=True)
    if ox_graph.check(data,fetch=fetch)!=(597,ox_gate.COORDINATES):
        raise ValueError("Unexpected held patch set")
    for seed,path in zip(far_window.SEEDS,(first,second),strict=True):
        measure_seed(data,plan,path,seed,scope,dest/seed,threads=threads)
    print("Pair finished",scope,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("scope",choices=tuple(PLANS))
    for field in ("data","plan","first","second","dest"):
        p.add_argument(field,type=Path)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--fetch",action="store_true")
    run(**vars(p.parse_args()))
