"""Sensitivity to replacing fixed reference CT points by FR20 round trips.

This calculation uses only the starting fits. No correction is loaded and
the observed errors never determine which points are retained.
"""
from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

import graph_centers
from far_window import FAR, configure
from roundtrip import describe
from window_measure import in_chart
from gaps.radial_chart import Cylinder
from delivery import ox_data,ox_fibers,ox_gate,ox_graph,ox_model,ox_workflow


def deviations(transform,ref):
    import torch
    results=[]
    with torch.inference_mode():
        for i in range(0,len(ref),16384):
            x=ref[i:i+16384]
            t=torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))
            y=transform.inv(transform(t)).cpu().numpy()
            results.append(np.linalg.norm(y.astype(float)-x.astype(float),axis=1))
    values=np.concatenate(results)
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite physical residual")
    return values


def initial(data,seed,threads):
    import torch
    ck=ox_model.state(data,seed)
    model=ox_model.build(data,ck)
    tr=model.get_slice_to_spiral_transform()
    dr=model.get_dr_per_winding().detach()
    records=json.loads(ox_data.read(data,"anchors/anchors_held_records.json"))
    x,ids,z,u,_,_=ox_fibers.locate(records,ck,tr,dr)
    markers=(deviations(tr,x),ids,z,u[0],np.ones(len(x),bool),np.ones(len(x)))
    torch.set_num_threads(1)
    try:
        ref,w,tag,h,t,valid,_=graph_centers.assign(data,ck,tr,dr,seed)
    finally:
        torch.set_num_threads(threads)
    patches=(deviations(tr,ref),tag,h,t,valid,w)
    return dict(patches=patches,fibers=markers)


def equal_means(v,ids):
    if v.shape!=ids.shape or v.ndim!=1 or not len(v):
        raise ValueError("Empty or inconsistent group")
    keys,ind=np.unique(ids,return_inverse=True)
    out=np.bincount(ind,weights=v)/np.bincount(ind)
    return len(keys),float(out.mean())


def selection(a,b,take):
    if not take.any():
        return dict(n=0)
    out=dict(n=int(take.sum()),by_seed=[])
    for obs in (a,b):
        values,tag,_,_,_,weight=obs
        v=values[take]
        stats=describe(v)
        stats["weighted_mean"]=float(np.average(v,weights=weight[take]))
        stats["groups"],stats["equal_group_mean"]=equal_means(v,tag[take])
        out["by_seed"].append(stats)
    for field,key in [("equal_group_mean","bound_equal_group"),("weighted_mean","bound_weighted")]:
        out[key]=sum(m[field]for m in out["by_seed"])
    return out


def compare(one,two):
    np.testing.assert_array_equal(one[1],two[1])
    np.testing.assert_array_equal(one[5],two[5])
    ok=one[4]&two[4]
    result=dict(all=selection(one,two,ok))
    for name,c in (("near",Cylinder()),("far",FAR)):
        sel=ok&in_chart(c,one[2],one[3])&in_chart(c,two[2],two[3])
        result[name]=selection(one,two,sel)
    return result


def run(data,out,*,threads=3):
    if out.exists():
        raise FileExistsError(out)
    configure(threads)
    ox_data.setup(data)
    if ox_graph.check(data)!=(597,ox_gate.COORDINATES):
        raise ValueError("Different graph patch files")
    original=[initial(data,s,threads)for s in ("s1","s2")]
    results={}
    for name in ("patches","fibers"):
        results[name]=compare(original[0][name],original[1][name])
        for k,v in results[name].items():
            print(name,k,v["n"],v.get("bound_weighted"),v.get("bound_equal_group"),flush=True)
    ox_workflow.write(out,results)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--threads",type=int,default=3)
    run(**vars(p.parse_args()))
