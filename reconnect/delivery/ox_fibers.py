"""Physical distances to the same held fibers, with two frozen turn assignments.

Input and output point-level data stay private. The score table contains
only pooled statistics, equal-fiber averages and paired intervals.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from gaps import leaf_lock,sheet_distance as mesh,sheet_precision
from . import ox_data,ox_distance,ox_model,ox_plan,ox_precise,ox_positions
from .restart_scores import export

METHODS = ("initial","phase","band","intensity")
ASSIGN = ("reference","nearest")
METRICS = ("mean24","within2","within6","facet_mean24","facet_within2","facet_within6")


def locate(records,ck,tr,dr):
    import torch
    import sample_spiral
    import s1_score
    ids = sorted({r["source_fiber"]for r in records})
    zyx = np.array([r["p"][::-1]for r in records],np.float64)
    use = (zyx[:,0]>=ck["z_begin"])&(zyx[:,0]<ck["z_end"])
    original = zyx[use]
    tag = np.array([ids.index(r["source_fiber"])for r in records],int)[use]
    if (len(ids)!=22 or len(records)!=3522 or not use.any() or
            not np.all(np.bincount(tag,minlength=len(ids))>0)):
        raise ValueError("Unexpected fiber set")
    with torch.inference_mode():
        spiral = tr(torch.from_numpy(original.astype(np.float32)))
        phi,_,shifted = sample_spiral.get_theta_and_radii(spiral[:,1:],dr)
        angle = phi.numpy()
        q = (shifted/dr).numpy()
    ref = np.array([r["w_cont"] for r in records],float)[use]
    target,_,_,off,bad,reject = s1_score.anchor_rule(angle,q,ref)
    if bad.any():
        raise ValueError("Nonfinite anchors")
    u = np.stack([target,np.rint(q)])+angle[None,:].astype(float)/(2.*np.pi)
    return original,tag,spiral[:,0].numpy().astype(float),u,off,reject


def run(data,plan,source,seed,dest,*,weights=None,threads=2):
    import torch
    if dest.exists():
        raise FileExistsError(dest)
    ox_data.setup(data)
    torch.set_num_threads(threads)
    cfg = ox_model.state(data if weights is None else weights,seed)
    net = ox_model.build(data,cfg)
    tr = net.get_slice_to_spiral_transform()
    dr = net.get_dr_per_winding().detach()
    records = json.loads(ox_data.read(data,"anchors/anchors_held_records.json"))
    truth,tag,z,u,off,reject = locate(records,cfg,tr,dr)
    print("Record count",len(tag),"off",int(off.sum()),"rejected",int(reject.sum()),flush=True)
    locations = mesh.locate(np.tile(z,2),u.ravel())
    grid = sheet_precision.vertices(locations,float(dr))
    c,_,signature = ox_plan.read(plan)
    support = (z[None,:]>c.z0)&(z[None,:]<c.z1)&(u>c.u0)&(u<c.u1)
    values = []
    reference = np.tile(truth,(2,1))
    sources = {}
    for method in METHODS:
        field = None
        if method!="initial":
            lift = ox_distance.check_fields(seed,plan,source,method)
            field = leaf_lock.WithinTurn(lift,dr)
            sources[method] = ox_positions.hash_file(source/("inner-"+method+"-"+seed+".npz"))
        v = ox_precise.project(tr,grid,field)
        _,d,f = locations.measure(v,reference)
        values.append(np.stack([d,f]).reshape(2,2,-1))
    doc = dict(sha=ox_model.STATE[seed],plan=signature,sources=sources,
               methods=list(METHODS),assignments=list(ASSIGN))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("xb")as out:
        np.savez_compressed(out,values=np.stack(values),tag=tag,support=support,off=off,
                            reject=reject,meta=json.dumps(doc,allow_nan=False))
    print("Measured",seed,len(tag),support.sum(1),ox_positions.hash_file(dest),flush=True)


def features(d,f):
    if d.ndim!=1 or d.shape!=f.shape or not len(d) or np.any(f>d+1.e-5) or np.any(f<0.):
        raise ValueError("Unexpected distances")
    def part(x):
        return np.column_stack((np.minimum(x,24.),x<=2.,x<=6.))
    return np.hstack([part(d),part(f)])


def averages(rows,tag):
    if not (rows.shape==(len(tag),len(METRICS)) and tag.min()==0 and tag.max()==21
            and np.isfinite(rows).all() and np.all(np.bincount(tag)>0)):
        raise ValueError("Missing fiber or nonfinite metric")
    return np.stack([rows[tag==i].mean(axis=0)for i in range(22)])


def paired(deltas):
    if deltas.shape!=(2,22,len(METRICS)) or not np.isfinite(deltas).all():
        raise ValueError("Wrong shape for paired changes")
    d = deltas.mean(0)
    rng = np.random.default_rng(261226)
    weights = rng.multinomial(22,np.full(22,1./22),4000)/22.
    estimates = weights@d
    low,high = np.quantile(estimates,[.025,.975],axis=0)
    return d.mean(0),low,high


def summarize(folder,dest):
    if dest.exists():
        raise FileExistsError(dest)
    records,stats = [],[]
    means = {}
    labels = None
    for seed in ("s1","s2"):
        with np.load(folder/(seed+".npz"),allow_pickle=False)as f:
            v,tag,sup,off,reject = [f[k]for k in ("values","tag","support","off","reject")]
            meta = json.loads(f["meta"].item())
        if (meta["sha"]!=ox_model.STATE[seed] or tuple(meta["methods"])!=METHODS or
                tuple(meta["assignments"])!=ASSIGN or v.shape!=(len(METHODS),2,2,len(tag))
                or sup.shape!=(2,len(tag)) or sup.dtype!=bool):
            raise ValueError("Bad observations")
        if labels is not None:
            np.testing.assert_array_equal(tag,labels)
        labels = tag
        for a,method in enumerate(METHODS):
            for b,assign in enumerate(ASSIGN):
                vals = features(*v[a,:,b])
                m = averages(vals,tag)
                means[seed,method,assign] = m
                for mode,batch,count,fibers in (
                        ("equal_fiber",m,len(tag),22),
                        ("point",vals,len(tag),22),
                        ("in_support",vals[sup[b]],int(sup[b].sum()),len(np.unique(tag[sup[b]])))):
                    if count==0:
                        raise ValueError("No measured points")
                    row = dict(seed=int(seed[-1]),method=method,assignment=assign,average=mode,
                               count=count,fibers=fibers,initial_off=int(off.sum()),
                               initial_rejected=int(reject.sum()))
                    row.update(dict(zip(METRICS,batch.mean(0).tolist(),strict=True)))
                    records.append(row)
    for assign in ASSIGN:
        for k in METHODS[1:]:
            diffs = np.stack([means[s,k,assign]-means[s,"initial",assign]for s in ("s1","s2")])
            for metric,delta,lo,hi in zip(METRICS,*paired(diffs),strict=True):
                stats.append(dict(method=k,assignment=assign,metric=metric,delta=float(delta),
                                  lo=float(lo),hi=float(hi),draws=4000,fibers=22))
                if metric=="mean24":
                    print(assign,k,delta,lo,hi)
    dest.mkdir(parents=True)
    export(dest/"anchors.csv",records)
    export(dest/"paired.csv",stats)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True)
    a = modes.add_parser("measure")
    a.add_argument("data",type=Path)
    a.add_argument("plan",type=Path)
    a.add_argument("source",type=Path)
    a.add_argument("seed",choices=("s1","s2"))
    a.add_argument("dest",type=Path)
    a.add_argument("--weights",type=Path)
    a.add_argument("--threads",type=int,default=2)
    a.set_defaults(fn=run)
    b = modes.add_parser("summarize")
    b.add_argument("folder",type=Path)
    b.add_argument("dest",type=Path)
    b.set_defaults(fn=summarize)
    args = vars(p.parse_args())
    args.pop("fn")(**args)
