"""Build an additional Sheet Center field away from the original scoring lines.

The application path does not read a trace, patch or anchor. Start each stage
from the same dedicated directory and put the sibling reconnect directory on
PYTHONPATH. Keep the cache and all real outputs private.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json
import os
import time

import numpy as np

from delivery import ox_band, ox_cells, ox_checkpoint, ox_data, ox_model
from delivery import ox_plan, ox_positions, ox_workflow, phasor_source
from gaps.leaf_geometry import Domain
from gaps.radial_chart import Cylinder


FAR = Cylinder(z0=5148., nz=409, u0=12., nu=209)
PREVIEW = Domain(turn=50, start_z=5350., step=4., rows=501)
PLAN = "abde79c38626bc959f735fe43753e1bd3fcb49abcc2de9513e83f149bb82eb79"
SEEDS = ("s1","s2")


def configure(threads=3):
    for k,v in {"TORCHDYNAMO_DISABLE":"1", "VC_DISABLE_NATIVE_SPIRAL_SAMPLING":"1",
                "FIT_SPIRAL_TRITON":"0"}.items():
        os.environ.setdefault(k,v)
    import torch
    if not 1 <= threads <= 32:
        raise ValueError("Use between one and 32 CPU threads")
    torch.set_num_threads(threads)


def checked(path):
    chart,origins,digest=ox_plan.read(path)
    if digest!=PLAN or chart!=FAR or len(origins)!=8941:
        raise ValueError("Not the frozen far-region sampling plan")
    return origins


def separation(plan,old):
    points=checked(plan)
    _,first,prior=ox_plan.read(old)
    if prior!=ox_workflow.PLANS["full"] or len(first)!=5572:
        raise ValueError("Expected the 5,572-box plan")
    def inventory(group):
        return {block for row in group for block in ox_cells.footprint(row)}
    a,b=inventory(first),inventory(points)
    gap=int(points[:,0].min())-int(first[:,0].max())-ox_plan.SIDE
    if gap!=144 or a & b or len(a)!=6814 or len(b)!=8278:
        raise ValueError("Spatial separation check failed")
    return dict(near_boxes=len(first),far_boxes=len(points),axial_gap=gap,
                near_chunks=len(a),far_chunks=len(b),shared_chunks=len(a & b))


def plan_stage(home,*,fetch=False):
    data=home/"data"
    output=home/"far.json"
    ox_data.prepare(data,fetch=fetch)
    ox_checkpoint.obtain(data,"s1",fetch=fetch)
    ox_data.setup(data)
    if not output.exists():
        ck=ox_model.state(data,"s1")
        net=ox_model.build(data,ck)
        tr=net.get_slice_to_spiral_transform()
        pitch=float(net.get_dr_per_winding().detach())
        raw=ox_plan.request(FAR,tr,pitch)
        ox_plan.write(output,raw)
    origins=checked(output)
    print("Checked origins",len(origins),PLAN,flush=True)


def tiles_stage(home,*,fetch=False,workers=6,cache_only=False):
    """Infer the specified origins only. A completed tile bank is verifiable offline."""
    import torch
    if not cache_only and not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA accelerator for Atlas v2")
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("Choose 1 to 8 CT readers")
    plan=home/"far.json"
    checked(plan)
    opts=SimpleNamespace(plan=plan,cache=home/"ct",workers=workers,
                         dest=home/"atlas-bank",device="cuda",model="v2",
                         through=None,warm=True,fetch=fetch,
                         atlas=home/"atlas",install=home/"winding")
    ox_cells.run(opts)
    if not cache_only:
        phasor_source.install(opts.atlas,opts.install,download=fetch)
        opts.warm=opts.fetch=False
        ox_cells.run(opts)


def crosscheck(grid,pitch,cpu,gpu,*,device="cuda",step=997):
    """Hold the cylinder fixed. Compare inverse coordinates in CT voxels."""
    import torch
    idx=np.arange(0,int(np.prod(grid.shape)),step)
    source=torch.from_numpy(grid.at(idx,pitch))
    with torch.inference_mode():
        err=torch.cat([torch.linalg.vector_norm(
            cpu.inv(x)-gpu.inv(x.to(device)).cpu(),dim=1) for x in source.split(16384)])
    residual=err.numpy().astype(float)
    q=np.quantile(residual,[.5,.99,1.])
    print("Projection check",len(idx),q,flush=True)
    if not np.isfinite(residual).all() or q[-1] > .05:
        raise ArithmeticError("CPU and GPU differ by more than 0.05 voxel")
    return dict(step=step,count=int(len(idx)),median=float(q[0]),p99=float(q[1]),maximum=float(q[2]))


def positions_stage(home,seed,*,device="cpu",fetch=False):
    data=home/"data"
    output=home/"positions"
    checked(home/"far.json")
    if seed not in SEEDS or device not in ("cpu","cuda"):
        raise ValueError("Unknown checkpoint or device")
    if (output/("positions-"+seed+".npy")).exists():
        raise FileExistsError("Use a fresh position file")
    ox_checkpoint.obtain(data,seed,fetch=fetch)
    ox_data.setup(data)
    ck=ox_model.state(data,seed)
    net=ox_model.build(data,ck,device=device)
    transform=net.get_slice_to_spiral_transform()
    pitch=float(net.get_dr_per_winding().detach())
    check=dict(device=device,seed=seed,state=ox_model.STATE[seed],plan=PLAN)
    if device=="cuda":
        cpu=ox_model.build(data,ck,device="cpu").get_slice_to_spiral_transform()
        check.update(crosscheck(FAR,pitch,cpu,transform))
        del cpu
    ox_positions.record(output,FAR,seed,transform,pitch,device=device)
    ox_workflow.write(output/("backend-"+seed+".json"),check)


def solve_stage(home,seed):
    folder=home/"positions"
    checked(home/"far.json")
    meta=json.loads((folder/("positions-"+seed+".json")).read_bytes())
    test=json.loads((folder/("backend-"+seed+".json")).read_bytes())
    if (seed not in SEEDS or test["seed"]!=seed or test["state"]!=ox_model.STATE[seed]
            or test["plan"]!=PLAN or test["device"]!=meta["backend"]
            or test["device"] not in ("cpu","cuda")):
        raise ValueError("Different position provenance")
    if test["device"]=="cuda" and not (
            test["step"]==997 and test["count"]==(int(np.prod(FAR.shape))+996)//997
            and 0 <= test["maximum"] <= .05):
        raise ValueError("Missing projection check")
    ox_band.run(home/"far.json",folder,seed,home/"atlas-bank",
                home/("band-"+seed+".npz"),device="cuda")


def view_stage(home,seed,dest,*,fetch=False,review=True,contacts=True):
    plan=home/"far.json"
    checked(plan)
    data=home/"data"
    ox_data.setup(data)
    dest.mkdir(parents=True,exist_ok=False)
    return ox_workflow.make_sheet(
        dest,home,data,plan,home/("band-"+seed+".npz"),PREVIEW,
        dict(seed=seed,scope="far",channel="band"),fetch,review,contacts)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","tiles","coordinates","solve","view","separation"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--seed",choices=SEEDS,default="s1")
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--old-plan",type=Path)
    parser.add_argument("--cache-only",action="store_true")
    a=parser.parse_args()
    folder=a.folder
    if a.stage=="separation":
        if not a.old_plan:parser.error("--old-plan is required")
        print(separation(folder/"far.json",a.old_plan))
        return
    start=time.monotonic()
    configure(a.threads)
    if a.stage=="plan":
        folder.mkdir(parents=True,exist_ok=True)
        plan_stage(folder,fetch=a.fetch)
    elif a.stage=="tiles":
        tiles_stage(folder,fetch=a.fetch,workers=a.workers,cache_only=a.cache_only)
    elif a.stage=="coordinates":
        positions_stage(folder,a.seed,device=a.device,fetch=a.fetch)
    elif a.stage=="solve":
        solve_stage(folder,a.seed)
    elif a.stage=="view":
        view_stage(folder,a.seed,folder/("view-"+a.seed),fetch=a.fetch)
    print("Elapsed",a.stage,round(time.monotonic()-start,3),flush=True)


if __name__=="__main__":
    main()
