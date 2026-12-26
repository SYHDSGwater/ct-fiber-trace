"""Summarize the private Oxford correspondence distances across complete lines."""
from __future__ import annotations
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from . import ox_distance as trial,ox_model,ox_positions
from .restart_scores import export


def average(arr):
    return float(np.mean(arr))


def summary(distance,facet,motion,step,error,n):
    boundaries = np.cumsum(n)-1
    keep = np.ones(len(step),bool)
    keep[boundaries] = False
    if np.any(step[~keep]!=0.) or np.any(error[~keep]!=0.):
        raise ValueError("Unexpected connector between lines")
    def features(x):
        return dict(mean24=average(np.minimum(x,24.)),within2=average(x<=2.),within6=average(x<=6.),
                    p50=float(np.median(x)),p90=float(np.percentile(x,90)),p99=float(np.percentile(x,99)))
    labels = np.repeat(np.arange(len(n)),n)
    totals = np.column_stack([n,np.bincount(labels,np.minimum(24.,distance)),
                 np.bincount(labels,distance<=2.),np.bincount(labels,distance<=6.),
                 np.bincount(labels,np.minimum(24.,facet)),np.bincount(labels,facet<=2.),
                 np.bincount(labels,facet<=6.)])
    result = dict(lines=len(n),sites=len(step),edges=int(keep.sum()),
                  **features(distance),**{"facet_"+k:v for k,v in features(facet).items()},
                  macro24=average(totals[:,1]/n),motion_mean=average(motion),
                  motion_p99=float(np.percentile(motion,99)),step_mean=average(step[keep]),
                  step_p99=float(np.percentile(step[keep],99)),step_over12=int(np.sum(step>12.)),
                  residual_step_mean=average(error[keep]),residual_step_p99=float(np.percentile(error[keep],99)))
    return result,totals


def read(folder,seed,name):
    child = folder/seed
    meta = json.loads((child/"complete.json").read_bytes())
    f = child/(name+".npz")
    if (meta["state"]!=ox_model.STATE[seed] or meta["angular"]!=1536 or meta["step"]!=4.
            or meta["phase_linear_max"]>.001 or meta["files"][f.name]!=ox_positions.hash_file(f)):
        raise ValueError("Unexpected inputs")
    with np.load(f,allow_pickle=False)as a:
        n = a["counts"]
        arrays = [a[k] for k in ("dist","facet","move","edge","error")]
    if n.shape!=(51,) or n.dtype.kind not in "iu" or n.sum()!=152139 or n.min()<200:
        raise ValueError("Unexpected lines")
    if any(x.shape!=(2*n.sum(),) or not np.isfinite(x).all() or (x<0.).any()for x in arrays):
        raise ValueError("Invalid distances")
    if np.any(arrays[1]>arrays[0]+1.e-5):
        raise ValueError("Bad triangle projection")
    for i,part in enumerate(trial.KINDS):
        result,stats = summary(*(a.reshape(2,-1)[i]for a in arrays),n)
        yield part,result,stats


def resample(changes):
    """Keep both initializations and every sample in the same line block."""
    if changes.shape!=(51,7) or np.any(changes[:,0]<=0.):
        raise ValueError("Bad block inputs")
    blocks = [changes[5*k:5*k+5].sum(0)for k in range(9)]+[changes[45:].sum(0)]
    block = np.stack(blocks)
    draws = np.random.default_rng(261227).multinomial(10,np.full(10,.1),size=4000)
    x = np.vstack([np.ones(10),draws])@block
    y = x[:,1:]/x[:,:1]
    for i,k in enumerate(("mean24","within2","within6","facet_mean24","facet_within2","facet_within6")):
        lo,hi = np.percentile(y[1:,i],[2.5,97.5])
        yield dict(metric=k,draws=len(draws),delta=float(y[0,i]),lo=float(lo),hi=float(hi))


def run(folder,dest):
    if dest.exists():
        raise FileExistsError(dest)
    detail = []
    means = {}
    for seed in ("s1","s2"):
        for method in trial.VARIANTS:
            for subset,values,stats in read(folder,seed,method):
                detail.append(dict(seed=int(seed[-1]),method=method,subset=subset,**values))
                means[seed,method,subset] = stats
    rows = []
    for subset in trial.KINDS:
        for method in trial.RULES:
            paired = []
            for seed in ("s1","s2"):
                a,b = means[seed,method,subset],means[seed,"initial",subset]
                if not np.array_equal(a[:,0],b[:,0]):
                    raise ValueError("Unpaired counts")
                paired.append(np.column_stack([a[:,0],a[:,1:]-b[:,1:]]))
            if not np.array_equal(paired[0][:,0],paired[1][:,0]):
                raise ValueError("Changed line counts")
            for r in resample(np.mean(paired,axis=0)):
                rows.append(dict(method=method,reference="initial",subset=subset,**r))
                if r["metric"]=="mean24":
                    print(subset,method,r["delta"],r["lo"],r["hi"])
    dest.mkdir(parents=True)
    export(dest/"geometry.csv",detail)
    export(dest/"paired.csv",rows)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("dest",type=Path)
    run(**vars(p.parse_args()))
