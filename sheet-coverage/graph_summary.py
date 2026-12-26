"""Summarize two private runs of graph_centers without exporting individual rows."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
from graph_centers import BASELINE, FIELD, ox_model

EPS = 1.e-6


def classify(delta):
    d = np.asarray(delta, dtype=float)
    if d.ndim != 1 or not d.size or not np.isfinite(d).all():
        raise ValueError("Need a finite set of paired changes")
    return dict(improved=int((d < -EPS).sum()), unchanged=int((np.abs(d)<=EPS).sum()),
                worsened=int((d > EPS).sum()), mean=float(d.mean()),
                minimum=float(d.min()), maximum=float(d.max()))


def blocks(tag, height, parts=10):
    ids,rank = np.unique(tag,return_inverse=True)
    if (rank.shape != height.shape or len(ids) < parts or
            not np.isfinite(height).all() or parts < 2):
        raise ValueError("Missing heights or too few patches")
    h = np.bincount(rank,weights=height) / np.bincount(rank)
    order = np.lexsort((ids,h))
    labels = np.empty(len(ids),np.int64)
    for k,subset in enumerate(np.array_split(order,parts)):
        labels[subset] = k
    return rank, labels[rank]


def interval(sums,weights,*,draws=4000):
    if (sums.shape != weights.shape or sums.ndim != 1 or
            len(sums) < 2 or not np.isfinite([sums,weights]).all() or
            (weights <= 0).any()):
        raise ValueError("Invalid block weights")
    n = len(weights)
    rng = np.random.default_rng(261227)
    idx = rng.integers(n,size=(draws,n))
    samples = sums[idx].sum(1) / weights[idx].sum(1)
    return np.quantile(samples, [.025,.975]).tolist()


def window(weight, tag, height, data):
    n = len(tag)
    if (data.shape != (2,2,2,n) or n == 0 or tag.ndim != 1 or
            weight.shape != (n,) or height.shape != (n,) or
            np.any(weight <= 0.) or np.any(data < 0.) or
            not np.isfinite(data).all() or not np.isfinite(weight).all() or
            np.any(data[:,:,1,:] > data[:,:,0,:] + 1.e-5)):
        raise ValueError("Invalid paired observations")
    mass = weight.sum()
    rank, group = blocks(tag,height)
    pw = np.bincount(rank,weights=weight)
    gw = np.bincount(group,weights=weight)
    result = dict(centers=n,patches=len(pw),area=float(mass),metrics={})
    summaries = result["metrics"]
    for kind,metric in enumerate(("center","facet")):
        raw = data[:,:,kind,:]
        for label,transform in [("mean24",lambda x:np.minimum(x,24.)),
                                ("within2",lambda x:x <= 2.),
                                ("within6",lambda x:x <= 6.)]:
            x = transform(raw).astype(float)
            values = (x @ weight) / mass
            pooled = values.mean(axis=0)
            changes = x[:,1,:]-x[:,0,:]
            paired = changes.mean(axis=0)
            gp = np.bincount(group,weights=paired*weight)
            qp = np.bincount(rank,weights=paired*weight) / pw
            per_patch = np.array([np.bincount(rank,weights=v*weight)/pw for v in x.mean(axis=0)])
            delta = pooled[1] - pooled[0]
            np.testing.assert_allclose(gp.sum()/gw.sum(),delta,rtol=0.,atol=1.e-10)
            np.testing.assert_allclose(qp.mean(),np.diff(per_patch.mean(axis=1))[0],atol=1.e-10)
            item = dict(initial=float(pooled[0]),band=float(pooled[1]),delta=float(delta),
                        s1=values[0].tolist(),s2=values[1].tolist(),
                        by_seed_delta=(values[:,1]-values[:,0]).tolist(),
                        equal_patch=per_patch.mean(axis=1).tolist(), equal_patch_delta=float(qp.mean()),
                        paired_ci95=interval(gp,gw))
            if label=="mean24":
                item.update(patch_changes=classify(qp),block_changes=classify(gp/gw))
            summaries[metric+"_"+label] = item
        worse = (raw[:,0,:] <= 6.) & (raw[:,1,:] > 12.)
        better = (raw[:,1,:] <= 6.) & (raw[:,0,:] > 12.)
        cross = {}
        for label,mask in [("adverse",worse),("reverse",better)]:
            rate = mask.astype(float) @ weight / mass
            cross[label] = dict(by_seed=rate.tolist(),counts=mask.sum(axis=1).tolist(),
                                fraction=float(rate.mean()))
        summaries[metric+"_transitions"] = cross
    return result


def load(folder):
    obs = []
    meta = []
    for seed in BASELINE:
        with np.load(folder/(seed+".npz"),allow_pickle=False) as z:
            data={k:z[k]for k in ["tag","area","heights","distance","support","eligible"]}
            info=json.loads(z["meta"].item())
        d,m,u = data["distance"],data["eligible"],data["support"]
        if (info["seed"]!=seed or info["state"]!=ox_model.STATE[seed] or
                info["correction"]!=FIELD[seed] or
                not np.isfinite(info["baseline"]) or abs(info["baseline"]-BASELINE[seed])>.0001 or
                m.dtype!=bool or u.dtype!=bool or data["tag"].dtype.kind!="i" or m.ndim!=1 or
                d.shape!=(2,2,len(m)) or np.any(u & ~m) or
                not np.isnan(d[:,:,~m]).all() or not np.isfinite(d[:,:,m]).all() or
                any(data[k].shape!=m.shape for k in ("area","heights","tag","support")) or
                np.any(data["area"]<=0) or not np.isfinite(data["area"]).all() or
                data["tag"].min()<0 or data["tag"].max()>=597):
            raise ValueError("Check seed, patch set, coordinates or inputs")
        if meta:
            if info["plan"]!=meta[0]["plan"] or info["sample"]!=meta[0]["sample"]:
                raise ValueError("Different plans or input sample")
            for k in ["tag","area","heights"]:
                np.testing.assert_array_equal(obs[0][k],data[k])
        meta.append(info)
        obs.append(data)
    return obs,meta


def compare(folder):
    items,meta=load(folder)
    a,b=items
    w,tag,h=a["area"],a["tag"],a["heights"]
    common=a["eligible"]&b["eligible"]
    inside=common & a["support"] & b["support"]
    data=np.stack([x["distance"]for x in items])
    def summary(sel):
        n=len(np.unique(tag[sel]))
        if n<10:
            return dict(centers=int(sel.sum()),area=float(w[sel].sum()),patches=n,
                        reason="Fewer than ten represented patches")
        return window(w[sel],tag[sel],h[sel],data[:,:,:,sel])
    out=dict(patches_in_catalog=597,represented=int(len(np.unique(tag))),roi_centers=len(tag),
             roi_area=float(w.sum()),unassigned_count=[int((~x["eligible"]).sum())for x in items],
             unassigned_area=[float(w[~x["eligible"]].sum())for x in items],
             baseline_fraction=[k["baseline"] for k in meta],
             coverage=float(w[common].sum()/w.sum()),
             inside_fraction_all=float(w[inside].sum()/w.sum()),
             inside_fraction_matched=float(w[inside].sum()/w[common].sum()),
             matched=summary(common),inside=summary(inside))
    main=out["matched"].get("metrics")
    if not main:
        out["corroborates"]=False
    else:
        q=main["center_mean24"]
        r=main["center_transitions"]
        out["corroborates"]=bool(max(q["by_seed_delta"]) < 0 and
                                  q["paired_ci95"][1] < 0 and out["coverage"] >= .95 and
                                  r["adverse"]["fraction"] <= r["reverse"]["fraction"])
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("report",type=Path)
    a=p.parse_args()
    results=compare(a.folder)
    payload=json.dumps(results,indent=2,allow_nan=False)+"\n"
    with a.report.open("x",encoding="utf8") as f:
        f.write(payload)
    print("Coverage",results["coverage"],"corroborates",results["corroborates"])
    for name in ("matched","inside"):
        area=results[name]
        print(name,area["centers"],area["patches"])
        if "metrics" in area:print(area["metrics"]["center_mean24"])
