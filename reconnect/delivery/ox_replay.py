"""Evaluate one radius correction, paired to its own frozen reference."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np

from gaps.radial_chart import Correction,Radial,Shifted
from gaps.radial_solver import summarize
from . import ox_correct,ox_data,ox_model,ox_patchscore,ox_plan,ox_reference


def attach(model,correction,dr,device="cpu"):
    warp = Radial(correction,dr,device)
    return Shifted(model.get_slice_to_spiral_transform(),warp)


def validate(corr,meta,grid,plan,seed):
    head = meta["inputs"]
    if (head["seed"]!=seed or head["state"]!=ox_model.STATE[seed] or
            corr.chart!=grid or head["plan"]!=plan or head["pilot"] is not None or not head["ledger"]):
        raise ValueError("Correction must cover the complete bank for this fitted chart")
    profile = meta["profile"]
    if profile not in ox_correct.PROFILES:
        raise ValueError("Unrecognized correction")
    from dataclasses import asdict
    declared = json.loads(json.dumps(asdict(ox_correct.PROFILES[profile])))
    if declared!=meta["specification"]:
        raise ValueError("Different correction specification")
    info = summarize(corr)
    f = ox_correct.PROFILES[profile]
    if (info["slope_min"]<1.-f.rate-1.e-5 or info["slope_max"]>1.+f.rate+1.e-5 or
            info["max_absolute"]>f.cap+1.e-5):
        raise ArithmeticError("Bad radial slope or bound")
    return info


def probes(corr,method,depth=49152,seed=976):
    import torch
    r = np.random.default_rng(seed)
    c = corr.chart
    z = r.uniform(c.z0,c.z1,depth)
    a = r.uniform(-np.pi,np.pi,depth)
    u = r.uniform(c.u0,c.u1,depth)
    rho = u*method.warp.pitch
    s = torch.tensor(np.column_stack((z,rho*np.sin(a),rho*np.cos(a))),dtype=torch.float32)
    def forward(model,values):
        return torch.cat([model(batch) for batch in values.split(16384)])
    def distance(x,y):
        diff = torch.linalg.vector_norm(x-y,dim=1)
        if not torch.isfinite(diff).all():
            raise ArithmeticError("Nonfinite closure")
        return np.quantile(diff.numpy(),[.5,.99,.999,1.]).tolist()
    with torch.inference_mode():
        w = method.warp.apply(s)
        t = method.warp.apply(w,inverse=True)
        if not torch.equal(s[:,0],w[:,0]):
            raise ArithmeticError("Z changed")
        x = forward(method.base.inv,s)
        base = forward(method.base,x)
        view = forward(method,x)
        y = forward(method.inv,view)
        z0 = forward(method.base.inv,base)
        moved = forward(method.inv,s)
    return dict(probes=len(s),warp_closure=distance(t,s),input_roundtrip=distance(z0,x),
                corrected_roundtrip=distance(x,y),mesh_displacement=distance(moved,x))


def evaluate(data,plan,seed,path,dest,weights=None,threads=3,checks=True):
    ox_data.setup(data)
    import torch
    torch.set_num_threads(threads)
    grid,_,signature = ox_plan.read(plan)
    delta,meta = Correction.read(path)
    info = validate(delta,meta,grid,signature,seed)
    ck = ox_model.state(data if weights is None else weights,seed)
    m = ox_model.build(data,ck)
    dr = m.get_dr_per_winding().detach()
    result = attach(m,delta,dr)
    folder = Path(dest)
    folder.mkdir(parents=True,exist_ok=False)
    if checks:
        info.update(probes(delta,result))
    print("Geometry checks",json.dumps(info,allow_nan=False),flush=True)
    rec = ox_reference.score(data,folder/"lines",seed,ck,result,dr)
    print("Line and anchor scores",json.dumps(ox_reference.summarize(rec),allow_nan=False),flush=True)
    torch.set_num_threads(1)
    patch = ox_patchscore.score(data,seed,folder/"patches.npz",ck,result,dr)
    report = dict(profile=meta["profile"],seed=seed,diagnostics=info,scores=ox_reference.summarize(rec),
                  patches=patch)
    ox_data.store(folder/"summary.json",json.dumps(report,indent=2,allow_nan=False).encode("ascii"))
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("seed",choices=tuple(ox_model.STATE))
    p.add_argument("path",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--threads",type=int,default=3)
    evaluate(**vars(p.parse_args()))
