"""Round-trip checks on the unmodified FR20 transform at the sampled nodes."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from delivery import ox_data,ox_model,ox_workflow
from gaps.radial_chart import Cylinder
from far_window import FAR,configure


def describe(errors):
    x=np.asarray(errors,dtype=float)
    if x.ndim!=1 or not x.size or not np.isfinite(x).all() or (x<0).any():
        raise ValueError("Missing or invalid round-trip residuals")
    v=np.quantile(x,[.5,.99,.999,1.])
    return dict(count=len(x),mean=float(x.mean()),median=float(v[0]),p99=float(v[1]),
                p999=float(v[2]),maximum=float(v[3]),
                above_005=int((x>.05).sum()),above_025=int((x>.25).sum()),
                above_1=int((x>1.).sum()),above_2=int((x>2.).sum()))


def evaluate(transform,grid,pitch):
    import torch
    ids=np.arange(0,int(np.prod(grid.shape)),997)
    points=torch.from_numpy(grid.at(ids,pitch))
    with torch.inference_mode():
        ct=torch.cat([transform.inv(a)for a in points.split(16384)])
        roundtrip=torch.cat([transform(x)for x in ct.split(16384)])
        errors=torch.linalg.vector_norm(points-roundtrip,dim=1).numpy()
    return describe(errors)


def check(data,seed,*,threads=2):
    configure(threads)
    ox_data.setup(data)
    ck=ox_model.state(data,seed)
    net=ox_model.build(data,ck)
    tr=net.get_slice_to_spiral_transform()
    pitch=float(net.get_dr_per_winding().detach())
    out={}
    for key,c in (("near",Cylinder()),("far",FAR)):
        out[key]=evaluate(tr,c,pitch)
        print("Closure",seed,key,out[key],flush=True)
    return out


def run(data,dest,*,threads=2):
    if dest.exists():
        raise FileExistsError(dest)
    results={s:check(data,s,threads=threads) for s in ("s1","s2")}
    ox_workflow.write(dest,results)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--threads",type=int,default=2)
    run(**vars(p.parse_args()))
