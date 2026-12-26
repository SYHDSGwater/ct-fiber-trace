"""Adverse tails and per-line consistency on the frozen physical sample."""
from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from . import ox_metric,ox_distance,ox_positions
from .restart_scores import export


def groups(delta,n):
    """Ten axial groups. The last one contains six lines."""
    if n.shape!=(51,) or np.any(n<1) or delta.shape!=n.shape or not np.isfinite(delta).all():
        raise ValueError("Need 51 complete line totals")
    block = np.arange(51)//5
    block[-1] = 9
    rows = delta/n
    means = np.bincount(block,delta)/np.bincount(block,n)
    return dict(improved=int((delta<0.).sum()),lines=len(n),
                mean_delta=float(delta.sum()/n.sum()),worst_line=float(rows.max()),
                best_line=float(rows.min()),blocks=len(means),blocks_improved=int((means<0.).sum()),
                worst_block=float(means.max()),best_block=float(means.min()))


def changes(p,q,s,t,n):
    if p.shape!=(int(n.sum()),) or any(x.shape!=p.shape or not np.isfinite(x).all()
                                       for x in (p,q,s,t)):
        raise ValueError("Need paired distances")
    start = np.r_[0,np.cumsum(n)[:-1]]
    delta = np.add.reduceat(np.minimum(q,24.)-np.minimum(p,24.),start)
    rate = lambda x:int(np.count_nonzero(x))
    return delta,dict(nearest_to_far=rate((p<=6.)&(q>12.)),far_to_nearest=rate((p>12.)&(q<=6.)),
                      near_before=rate(p<=6.),near_after=rate(q<=6.),sites=len(p),
                      long_before=rate(s>12.),long_after=rate(t>12.),
                      long_added=rate((s<=12.)&(t>12.)),long_removed=rate((s>12.)&(t<=12.)),
                      edges=len(p)-len(n))


def run(folder,dest):
    if dest.exists():
        raise FileExistsError(dest)
    rows,precision,costs,control = [],[],[],[]
    combined = {}
    mask = None
    for seed in ("s1","s2"):
        p = folder/seed
        summary = json.loads((p/"precision.json").read_bytes())
        if (summary["seed"]!=seed or not summary["sensitivity"]
                or summary["index"]!=ox_positions.hash_file(p/"complete.json")):
            raise ValueError("Incorrect numerical comparison")
        for k in ("before","after"):
            control.append(dict(seed=int(seed[-1]),precision=k,**summary[k]))
        def arrays(method):
            list(ox_metric.read(folder,seed,method))
            with np.load(p/(method+".npz"),allow_pickle=False)as f:
                return f["counts"],f["dist"].reshape(2,-1),f["edge"].reshape(2,-1)
        n,d,e = arrays("initial")
        if mask is None:
            mask = n
        np.testing.assert_array_equal(mask,n)
        for method in ox_distance.RULES:
            m,a,b = arrays(method)
            np.testing.assert_array_equal(n,m)
            data = summary["methods"][method]
            precision.append(dict(seed=int(seed[-1]),method=method,
                                  median_bound=data["mean_bound"][0],nearest_bound=data["mean_bound"][1],
                                  **data["change"]))
            for i,subset in enumerate(ox_distance.KINDS):
                delta,result = changes(d[i],a[i],e[i],b[i],n)
                keys = dict(method=method,seed=int(seed[-1]),assignment=subset)
                costs.append(dict(**keys,**result))
                rows.append(dict(**keys,**groups(delta,n)))
                combined.setdefault((method,subset),[]).append(delta)
    for (method,subset),pair in combined.items():
        if len(pair)!=2:
            raise ValueError("Both initializations must contribute")
        row = dict(method=method,seed=0,assignment=subset,**groups(np.mean(pair,0),mask))
        print(method,subset,row["improved"],row["worst_line"],row["worst_block"])
        rows.append(row)
    dest.mkdir(parents=True)
    for name,table in (("spatial",rows),("rounding",precision),("adverse",costs),("precision",control)):
        export(dest/(name+".csv"),table)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("dest",type=Path)
    run(**vars(p.parse_args()))
