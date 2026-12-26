"""Evaluate two completed full-scope FR20 corrections in an isolated directory.

This command uses public annotations only after the fields are complete.
Keep the output private. The release contains only aggregate summaries.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import os
from unittest.mock import patch

import numpy as np

from gaps import sheet_precision
from . import ox_data,ox_distance,ox_gate,ox_graph,ox_metric,ox_model
from . import ox_patchscore,ox_plan,ox_positions,ox_precise,ox_reference
from . import ox_sheet,ox_workflow
from .restart_scores import export


def read_field(product,plan,seed):
    """A short preview or a mismatched input may never be used for this comparison."""
    run = json.loads((product/"record.json").read_bytes())
    selected = run["settings"]
    if (selected["scope"]!="full" or selected["seed"]!=seed or
            selected["channel"] not in ("band","intensity") or
            run["state"]!=ox_model.STATE[seed] or run["plan"]!=ox_workflow.PLANS["full"] or
            run["sheet"]!=ox_positions.hash_file(product/"sheet.npz")):
        raise ValueError("Expected one complete full-scope run per published seed")
    path = product/("band.npz" if selected["channel"]=="band" else "direct")
    field,meta,src = ox_sheet.read(plan,seed,path)
    with np.load(product/"sheet.npz",allow_pickle=False)as f:
        provenance = json.loads(f["meta"].item())["provenance"]
    if (provenance["correction"]!=ox_positions.hash_file(src) or
            provenance["state"]!=run["state"] or meta["channel"]!=selected["channel"]):
        raise ValueError("Different correction and exported surface")
    return path,meta["channel"]


def correspondence(positions,truth,counts,baseline):
    """Pool all points, including those censored by the official angular score."""
    y,dist,facet = positions
    n = counts.sum()
    if dist.size!=2*n or facet.size!=2*n or y.shape!=(2*n,3):
        raise ValueError("Wrong geometry layout")
    motion = np.linalg.norm(y-baseline,axis=1)
    step = np.diff(y,axis=0)
    residual = step-np.diff(np.tile(truth,(2,1)),axis=0)
    edges = [np.r_[np.linalg.norm(v,axis=1),0.]for v in (step,residual)]
    for a in edges:
        a[np.cumsum(np.tile(counts,2))-1] = 0.
    return dict(counts=counts,dist=dist,facet=facet,move=motion,
                edge=edges[0],error=edges[1])


def measure(data,plan,correction,seed,output,*,threads=2,reference=True):
    """One immutable pair of frames. The scorer reads each transform in turn."""
    import torch
    ox_data.setup(data)
    import s1_score as ref
    field,meta,path = ox_sheet.read(plan,seed,correction)
    if ox_plan.read(plan)[2]!=ox_workflow.PLANS["full"]:
        raise ValueError("The physical protocol requires the full original chart")
    torch.set_num_threads(threads)
    ck = ox_model.state(data,seed)
    net = ox_model.build(data,ck)
    dr = net.get_dr_per_winding().detach()
    base = net.get_slice_to_spiral_transform()
    method = ox_sheet.attach(base,dr,field)
    name = "inner-"+meta["channel"]
    for key,tr in (("initial",base),(name,method)):
        if key=="initial" and not reference:
            continue
        folder = output/key/seed
        original = key=="initial"
        torch.set_num_threads(threads)
        report = ox_reference.score(data,folder/"lines",seed,ck,tr,dr,baseline=original)
        scores = ox_reference.summarize(report)
        print("Angular",key,seed,scores["f025"],scores["jumps_per_1k"],flush=True)
        torch.set_num_threads(1)
        patch_info = ox_patchscore.score(data,seed,folder/"patches.npz",ck,tr,dr,baseline=original)
        ox_workflow.write(folder/"counts.json",dict(scores=scores,patches=patch_info))
    torch.set_num_threads(threads)
    dst = output/"distance"/seed
    dst.mkdir(parents=True,exist_ok=False)
    with patch.object(ref.S,"D",str((output/name/seed/"lines").resolve())):
        lines = ref.S.load_lines(str(ox_data.lines(data)),8)
    truth,counts,loc = ox_distance.locations(base,float(dr),lines)
    grid = sheet_precision.vertices(loc,float(dr))
    doc = dict(state=ox_model.STATE[seed],method=name,field=ox_positions.hash_file(path),files={})
    for k,warp in (("initial",None),(name,method.warp)):
        v = ox_precise.project(base,grid,warp)
        pos = loc.measure(v,np.tile(truth,(2,1)))
        if k=="initial":
            before = pos[0]
        result = correspondence(pos,truth,counts,before)
        f = dst/(k+".npz")
        ox_distance.save(f,**result)
        doc["files"][k] = ox_positions.hash_file(f)
        print("Distances",seed,k,len(truth),flush=True)
    ox_workflow.write(dst/"verified.json",doc)


def physical(output,channel):
    """Use the frozen grouping and paired block draws on both CPU projections."""
    rows,paired,tables = [],[],{}
    name = "inner-"+channel
    first = None
    for seed in ("s1","s2"):
        folder = output/"distance"/seed
        doc = json.loads((folder/"verified.json").read_bytes())
        if doc["method"]!=name or doc["state"]!=ox_model.STATE[seed]:
            raise ValueError("Unexpected pair")
        for method in ("initial",name):
            f = folder/(method+".npz")
            if ox_positions.hash_file(f)!=doc["files"][method]:
                raise ValueError("Different observations")
            with np.load(f,allow_pickle=False)as a:
                n = a["counts"]
                v = [a[k]for k in ("dist","facet","move","edge","error")]
            if (n.shape!=(51,) or n.sum()!=152139 or n.min()<200 or
                    any(x.shape!=(2*n.sum(),)or not np.isfinite(x).all()or x.min()<0. for x in v)
                    or np.any(v[1]>v[0]+1.e-5)):
                raise ValueError("Unexpected scoring sample")
            if first is None:
                first = n
            np.testing.assert_array_equal(n,first)
            for i,assignment in enumerate(ox_distance.KINDS):
                results,t = ox_metric.summary(*(x.reshape(2,-1)[i]for x in v),n)
                rows.append(dict(seed=int(seed[-1]),method=method,assignment=assignment,**results))
                tables[seed,method,assignment] = t
    for assignment in ox_distance.KINDS:
        diffs = []
        for seed in ("s1","s2"):
            p,q = [tables[seed,j,assignment]for j in (name,"initial")]
            diffs.append(np.column_stack((n,p[:,1:]-q[:,1:])))
        for row in ox_metric.resample(np.mean(diffs,axis=0)):
            paired.append(dict(method=name,assignment=assignment,**row))
            if row["metric"]=="mean24":
                print("Physical",assignment,row,flush=True)
    export(output/"physical.csv",rows)
    export(output/"paired.csv",paired)

def finish(data,output,channel,*,reference=None):
    physical(output,channel)
    base = output/"initial" if reference is None else reference
    candidate = output/("inner-"+channel)
    for label,ref in (("replay",base),("published",None)):
        decision = ox_gate.run(data,candidate,output/("gate-"+label),reference=ref)
        print("Compared to",label,decision["verdict"])


def run(cache,s1,s2,output,*,fetch=False,threads=2):
    if output.exists():
        raise FileExistsError(output)
    os.environ.setdefault("TORCHDYNAMO_DISABLE","1")
    os.environ.setdefault("VC_DISABLE_NATIVE_SPIRAL_SAMPLING","1")
    os.environ.setdefault("FIT_SPIRAL_TRITON","0")
    data = cache/"data"
    plan = cache/"plans/full.json"
    files = [read_field(path,plan,s)for path,s in ((s1,"s1"),(s2,"s2"))]
    if files[0][1]!=files[1][1]:
        raise ValueError("Do not mix correction methods")
    ox_data.prepare(data,fetch=fetch,score=True)
    ox_gate.source(data,fetch=fetch)
    if ox_graph.check(data,fetch=fetch)!=(597,ox_gate.COORDINATES):
        raise ValueError("Different evaluation geometry")
    output.mkdir(parents=True)
    for (path,channel),seed in zip(files,("s1","s2"),strict=True):
        measure(data,plan,path,seed,output,threads=threads)
    finish(data,output,channel)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    for name in ("cache","s1","s2"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--threads",type=int,default=2)
    run(**vars(p.parse_args()))
