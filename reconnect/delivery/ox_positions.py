"""Map uniform cylindrical nodes to the original scan and check closure."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
import time

import numpy as np

from . import ox_data,ox_model,ox_plan


def hash_file(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def generate(grid,tr,dr,path,device="cpu",batch=16384,probe_every=997):
    import torch
    start = time.monotonic()
    shape = (int(np.prod(grid.shape)),3)
    residual = []
    lower = np.full(3,np.inf)
    upper = -lower
    with path.open("xb") as out,torch.inference_mode():
        header = dict(descr=np.dtype(np.float32).str,fortran_order=False,shape=shape)
        np.lib.format.write_array_header_2_0(out,header)
        for i in range(0,shape[0],batch):
            ids = np.arange(i,min(i+batch,shape[0]))
            s = torch.from_numpy(grid.at(ids,dr)).to(device)
            v = tr.inv(s)
            y = v.detach().cpu().numpy().astype(np.float32,copy=False)
            if not np.isfinite(y).all():
                raise ArithmeticError("Nonfinite inverse")
            lower = np.minimum(lower,y.min(0))
            upper = np.maximum(upper,y.max(0))
            out.write(y.tobytes(order="C"))
            sub = slice((-i)%probe_every,None,probe_every)
            if len(s[sub]):
                val = torch.linalg.vector_norm(tr(v[sub])-s[sub],dim=-1)
                residual.extend(val.detach().cpu().tolist())
            if i==0 or i//batch%100==99:
                print("Nodes",i+len(ids),shape[0],round(time.monotonic()-start,1),flush=True)
    if not residual or not np.isfinite(residual).all():
        raise ArithmeticError("Missing closure probes")
    return dict(nodes=shape[0],minimum=lower.tolist(),maximum=upper.tolist(),
                probes=len(residual),errors=np.quantile(residual,[.5,.9,.99,.999,1]).tolist())


def read(folder,grid,seed):
    name = folder/("positions-"+seed+".npy")
    record = json.loads(name.with_suffix(".json").read_bytes())
    if (record["state"]!=ox_model.STATE[seed] or record["grid"]!=asdict(grid) or
            record["sha256"]!=hash_file(name)):
        raise ValueError("Different frozen geometry")
    positions = np.load(name,mmap_mode="r",allow_pickle=False)
    if positions.shape!=(int(np.prod(grid.shape)),3) or positions.dtype!=np.float32:
        raise ValueError("Wrong node format")
    return positions


def record(folder,grid,seed,tr,dr,device="cpu",batch=16384):
    folder.mkdir(parents=True,exist_ok=True)
    name = folder/("positions-"+seed+".npy")
    stats = generate(grid,tr,float(dr),name,device,batch)
    data = dict(grid=asdict(grid),sha256=hash_file(name),state=ox_model.STATE[seed],
                backend=device,batch=batch,stats=stats,pitch=float(dr))
    ox_data.store(name.with_suffix(".json"),json.dumps(data,allow_nan=False).encode("ascii"))
    read(folder,grid,seed)
    print("Checked",data["sha256"],stats["probes"],stats["errors"],flush=True)


def run(data,plan,seed,dest,weights=None,threads=3,device="cpu",batch=16384):
    ox_data.setup(data)
    import torch
    torch.set_num_threads(threads)
    grid,_,_ = ox_plan.read(plan)
    ck = ox_model.state(data if weights is None else weights,seed)
    m = ox_model.build(data,ck,device=device)
    record(dest,grid,seed,m.get_slice_to_spiral_transform(),m.get_dr_per_winding().detach(),device,batch)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("seed",choices=tuple(ox_model.STATE))
    p.add_argument("dest",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--batch",type=int,default=16384)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    run(**vars(p.parse_args()))
