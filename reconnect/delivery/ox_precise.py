"""Rerun the fixed FR20 distance protocol with late vertex rounding.

The original evaluator and 0.001-voxel tolerance are kept intact.
The older float32 vertices are retained for a sensitivity analysis only.
Run one instance per process.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import json
from unittest.mock import patch

import numpy as np

from gaps import leaf_lock,leaf_strain,sheet_precision
from . import ox_data,ox_distance as trial,ox_positions


def norms(v):
    return np.linalg.norm(v.astype(np.float64),axis=1)


def describe(x):
    x = np.asarray(x,dtype=float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or np.min(x)<0.:
        raise ValueError("Need finite nonnegative distances")
    return dict(count=int(len(x)),positive=int((x>0.).sum()),over_limit=int((x>.001).sum()),
                average=float(x.mean()),p99=float(np.quantile(x,.99)),maximum=float(x.max()))


def project(base,grid,warp):
    import torch
    out = []
    with torch.inference_mode():
        for i in range(0,len(grid),16384):
            v = sheet_precision.corrected(warp,grid[i:i+16384])
            out.append(base.inv(v).cpu().numpy())
    return np.vstack(out)


def inputs(grid,warp):
    import torch
    p = torch.from_numpy(grid)
    with torch.inference_mode():
        u = torch.linalg.vector_norm(p[:,1:],dim=1)/warp.pitch
        t = torch.atan2(p[:,1],p[:,2])/(2.*np.pi)
        x = u-(torch.floor(u-t+.5)+t)
        v = torch.cat([warp.apply(a,inverse=True)for a in p.split(16384)])
    return x.numpy(),v.numpy()


def agreement(grid,pitch,phase,linear):
    """Exercise both depth functions independently, including off-center cases."""
    if not np.array_equal(phase.move,linear.move):
        raise ValueError("Different displacement tables")
    x,a = inputs(grid,leaf_lock.WithinTurn(phase,pitch))
    y,b = inputs(grid,leaf_strain.LinearDepth(linear,pitch))
    np.testing.assert_array_equal(x,y)
    same = x==0.
    np.testing.assert_array_equal(a[same],b[same])
    return dict(offset=describe(abs(x)),warp=describe(norms(a-b)),
                cast=describe(norms(a.astype(np.float32)-b.astype(np.float32))))


def run(data,plan,source,seed,dest,weights=None,threads=2,*,sensitivity=True):
    legacy = trial.transfers
    info = dict(seed=seed,sensitivity=bool(sensitivity),methods={})
    memo = {}
    def evaluate(base,dr,lattice,field,linear=False):
        name = trial.VARIANTS[len(info["methods"])]
        if (name=="initial")!=(field is None) or linear!=(name in leaf_strain.PROFILES):
            raise ArithmeticError("Unexpected protocol order")
        warp = None if field is None else (leaf_strain.LinearDepth if linear else
                                          leaf_lock.WithinTurn)(field,dr)
        grid = sheet_precision.vertices(lattice,dr)
        if not np.array_equal(lattice.vertices(dr),grid.astype(np.float32)):
            raise ArithmeticError("Different original lattice")
        refined = project(base,grid,warp)
        if not np.isfinite(refined).all():
            raise ArithmeticError("Invalid projected vertices")
        record = {"vertices":len(grid)}
        info["methods"][name] = record
        if name=="phase":
            memo.update(field=field,refined=refined)
        if name=="linear":
            info["early"] = agreement(lattice.vertices(dr),dr,memo["field"],field)
            info["late"] = agreement(grid,dr,memo["field"],field)
            info["after"] = describe(norms(refined-memo["refined"]))
            if info["late"]["cast"]["positive"] or info["after"]["over_limit"]:
                raise ArithmeticError("Double precision center check failed")
        if sensitivity:
            old = legacy(base,dr,lattice,field,linear)
            record["change"] = describe(norms(refined-old))
            if name=="initial":
                np.testing.assert_array_equal(refined,old)
            if name=="phase":
                memo["old"] = old
            if name=="linear":
                info["before"] = describe(norms(old-memo["old"]))
                print("Centers",json.dumps({k:info[k]for k in ("before","after")}),flush=True)
            sampled = np.einsum("ij,ijk->ik",lattice.weights,(refined-old)[lattice.index].astype(float))
            record["paired_change"] = describe(norms(sampled))
            # A bound on the change in any mean of capped distances follows
            # from the reverse triangle inequality at fixed correspondences.
            record["mean_bound"] = [float(r.mean())for r in norms(sampled).reshape(2,-1)]
        return refined

    with patch.object(trial,"transfers",evaluate):
        trial.run(data,plan,source,seed,dest,weights=weights,threads=threads)
    if tuple(info["methods"])!=trial.VARIANTS:
        raise ArithmeticError("Incomplete comparison")
    info["index"] = ox_positions.hash_file(dest/"complete.json")
    ox_data.store(dest/"precision.json",json.dumps(info,indent=2,allow_nan=False).encode("ascii"))
    return info


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("data","plan","source"):
        p.add_argument(key,type=Path)
    p.add_argument("seed",choices=("s1","s2"))
    p.add_argument("dest",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--skip-legacy",action="store_false",dest="sensitivity")
    run(**vars(p.parse_args()))
