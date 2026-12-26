"""Pool fixed patch, held-fiber and trace measurements over the two FR20 fits.

The resulting JSON contains only aggregates. Keep the separate observation
folders private. All confidence intervals are descriptive, conditional on
the observed regions and initial models.
"""
from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

import graph_summary
import window_measure as trial
from delivery import ox_fibers, ox_model, ox_positions


def load(folder,scope):
    records,quads,markers=[],[],[]
    for i,seed in enumerate(("s1","s2")):
        here=folder/seed
        doc=json.loads((here/"record.json").read_bytes())
        for k,v in dict(seed=seed,scope=scope,method="band",state=ox_model.STATE[seed],
                        plan=trial.PLANS[scope]).items():
            if doc[k]!=v:
                raise ValueError("Wrong measurement provenance")
        for item in ("quads.npz","fibers.npz","satisfied.npz"):
            if ox_positions.hash_file(here/item)!=doc["hashes"][item]:
                raise ValueError("Measurements changed")
        with np.load(here/"quads.npz",allow_pickle=False) as f:
            info=json.loads(f["meta"].item())
            q={k:f[k]for k in ("tag","area","heights","distance","support","eligible")}
        for k in ("seed","scope","state","method","correction","plan","ledger"):
            if info[k]!=doc[k]:
                raise ValueError("Different measured field")
        if i and (doc["ledger"]!=records[0]["ledger"] or info["sample"]!=sample):
            raise ValueError("A different sample or observation inventory was used")
        sample=info["sample"]
        m=doc["measurements"]
        if (m["patches"]["initial"]!=info["baseline"] or
                not 0.<=m["patches"]["band"]<=1. or
                abs(info["baseline"]-graph_summary.BASELINE[seed])>.0001):
            raise ValueError("Baseline outside tolerance")
        with np.load(here/"fibers.npz",allow_pickle=False)as f:
            a={k:f[k] for k in ("distance","support","tag","off","reject")}
        if (a["tag"].shape!=(3522,) or a["support"].shape!=(2,3522) or
                a["support"].dtype!=bool or a["distance"].shape!=(2,2,2,3522) or
                not np.isfinite(a["distance"]).all() or np.any(a["distance"]<0) or
                int(a["off"].sum())!=m["initial"]["anchors_held_off"]):
            raise ValueError("Wrong held fiber measurements")
        if i:
            np.testing.assert_array_equal(a["tag"],markers[0]["tag"])
            for k in ("area","tag","heights"):
                np.testing.assert_array_equal(q[k],quads[0][k])
        records.append(doc)
        quads.append(q)
        markers.append(a)
    return records,quads,markers


def graph(items):
    a,b=items
    w,t,h=a["area"],a["tag"],a["heights"]
    n=len(t)
    if (n!=418437 or len(np.unique(t))!=597 or w.shape!=(n,) or
            h.shape!=(n,) or not np.isfinite(h).all() or
            not np.isfinite(w).all() or np.any(w<=0) or
            abs(w.sum()-167374800.)>.1):
        raise ValueError("Different graph area or inventory")
    for obs in items:
        s,d,m=obs["support"],obs["distance"],obs["eligible"]
        if (s.dtype!=bool or m.dtype!=bool or d.shape!=(2,2,n) or
                m.shape!=(n,) or s.shape!=(n,) or np.any(s&~m) or
                not np.isnan(d[:,:,~m]).all() or not np.isfinite(d[:,:,m]).all()):
            raise ValueError("Mismatched support")
    same=a["eligible"]&b["eligible"]
    inside=same&a["support"]&b["support"]
    if not same.any():
        raise ValueError("No common target")
    def summary(mask):
        if len(np.unique(t[mask])) < 10:
            return dict(patches=len(np.unique(t[mask])),centers=int(mask.sum()),
                        area=float(w[mask].sum()),reason="Fewer than ten patches")
        return graph_summary.window(w[mask],t[mask],h[mask],
                                    np.stack([r["distance"][:,:,mask]for r in items]))
    return dict(patches_in_catalog=597,represented=len(np.unique(t)),roi_centers=n,
                roi_area=float(w.sum()),unassigned_count=[int((~r["eligible"]).sum())for r in items],
                unassigned_area=[float(w[~r["eligible"]].sum())for r in items],
                coverage=float(w[same].sum()/w.sum()),
                inside_fraction_all=float(w[inside].sum()/w.sum()),
                inside_fraction_matched=float(w[inside].sum()/w[same].sum()),
                matched=summary(same),inside=summary(inside))


def marker_subset(x,tag,mask,*,all_fibers):
    k=len(ox_fibers.METRICS)
    if (x.shape!=(2,2,len(tag),k) or not np.isfinite(x).all() or
            mask.dtype!=bool or mask.shape!=tag.shape):
        raise ValueError("Unexpected fiber feature table")
    keys=np.unique(tag[mask])
    if all_fibers and not np.array_equal(keys,np.arange(22)):
        raise ValueError("Expected all 22 fibers")
    if len(keys)==0:
        return dict(n=0,fibers=0,reason="No common markers")
    table=np.stack([x[:,:,mask&(tag==key)].mean(axis=2)for key in keys],axis=2)
    avg=table.mean(axis=2)
    p=x[:,:,mask].mean(axis=2)
    result={}
    if all_fibers:
        changes,lows,highs=ox_fibers.paired(table[:,1]-table[:,0])
    for i,metric in enumerate(ox_fibers.METRICS):
        means=avg[:,:,i].mean(axis=0)
        delta=table[:,1,:,i]-table[:,0,:,i]
        item=dict(initial=float(means[0]),band=float(means[1]),delta=float(means[1]-means[0]),
                  by_seed_delta=delta.mean(1).tolist(),per_marker=p[:,:,i].mean(0).tolist())
        if all_fibers:
            np.testing.assert_allclose(item["delta"],changes[i],rtol=0.,atol=1e-10)
            item["paired_ci95"]=[float(lows[i]),float(highs[i])]
        if metric=="mean24":
            item["fiber_changes"]=graph_summary.classify(delta.mean(axis=0))
        result[metric]=item
    return dict(n=int(mask.sum()),fibers=len(keys),metrics=result)


def fibers(items):
    tag=items[0]["tag"]
    exact=np.ones(len(tag),dtype=bool)
    targets={}
    for j,assignment in enumerate(ox_fibers.ASSIGN):
        inside=items[0]["support"][j]&items[1]["support"][j]
        x=np.stack([np.stack([ox_fibers.features(*d[:,j,:])
                              for d in r["distance"]])for r in items])
        targets[assignment]=dict(all=marker_subset(x,tag,exact,all_fibers=True),
                                 inside=marker_subset(x,tag,inside,all_fibers=False))
    return targets


def pool(values):
    x=np.array(values,dtype=float)
    if x.shape!=(2,2) or not np.isfinite(x).all():
        raise ValueError("Expected two finite pairs of measurements")
    before,after=x.mean(axis=0)
    return dict(initial=float(before),band=float(after),delta=float(after-before),
                by_seed=x.tolist())


def existing(records):
    m=[r["measurements"]for r in records]
    keys=("f025","f05","jumps_per_1k","anchors_held_off","anchors_held_equal_fiber_off_rate")
    stats={key:pool([[x[arm][key]for arm in ("initial","band")] for x in m])for key in keys}
    stats["area"]=pool([[x["patches"][arm]for arm in ("initial","band")]for x in m])
    stats["geometry"]=[x["geometry"]for x in m]
    return stats


def verdict(area,marker,scores,scope):
    target=area["inside" if scope=="far"else "matched"]
    adequate=(target["patches"]>=50 and target["centers"]>=50000) if scope=="far" else area["coverage"]>=.95
    if adequate:
        item=target["metrics"]["center_mean24"]
        counts=target["metrics"]["center_transitions"]
        positive=(max(item["by_seed_delta"])<0 and item["paired_ci95"][1]<0 and
                  counts["adverse"]["fraction"]<=counts["reverse"]["fraction"])
    else:
        positive=False
    f=marker["reference"]["all"]["metrics"]["mean24"]
    manual=max(f["by_seed_delta"])<0 and f["paired_ci95"][1]<0
    identical=all(pair[0]==pair[1] for k in ("f025","f05","jumps_per_1k")for pair in scores[k]["by_seed"])
    stationary=all(g["vertices_moved"]==0 and g["max_abs_change"]==0 for g in scores["geometry"])
    return dict(patches_adequate=bool(adequate),patches_corroborate=bool(adequate and positive),
                held_fiber_reduction=bool(manual),manual_lines_unchanged=bool(identical and stationary))


def compare(folder,scope):
    records,observations,anchors=load(folder,scope)
    area=graph(observations)
    marker=fibers(anchors)
    scores=existing(records)
    return dict(scope=scope,patches=area,fibers=marker,scores=scores,
                diagnostics=verdict(area,marker,scores,scope))


def save(folder,scope,out):
    report=compare(folder,scope)
    with out.open("x",encoding="utf8")as f:
        f.write(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("Matched centers",report["patches"]["matched"]["metrics"]["center_mean24"])
    print("Held fibers",report["fibers"]["reference"]["all"]["metrics"]["mean24"])
    print("Diagnostics",report["diagnostics"])
    return report


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("scope",choices=tuple(trial.PLANS))
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    save(**vars(p.parse_args()))
