"""Evaluate a reduced-strain adjustment derived from the prespecified Oxford phase field."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import json

from gaps.leaf_lock import Lift
from gaps.leaf_strain import LinearDepth,PROFILES,reduce_strain,diagnostics
from gaps.radial_chart import Shifted
from . import ox_data,ox_model,ox_positions,ox_reference,ox_patchscore,ox_replay,ox_within


def derive(plan,seed,source,profile,target):
    if target.exists():
        raise FileExistsError(target)
    lift,meta = Lift.read(source)
    if meta["channel"]!="phase":
        raise ValueError("Expected the original phase estimate")
    ox_within.verify(lift,meta,plan,seed)
    field = reduce_strain(lift,profile)
    details = dict(meta,derived=profile,source_field=ox_positions.hash_file(source))
    field.save(target,details)
    print("Derived",seed,profile,ox_positions.hash_file(target),flush=True)


def read(plan,seed,source,target):
    import numpy as np
    raw,meta = Lift.read(source)
    field,info = Lift.read(target)
    profile = info["derived"]
    if (profile not in PROFILES or meta["channel"]!="phase"
            or info!=dict(meta,derived=profile,source_field=ox_positions.hash_file(source))):
        raise ValueError("Correction source mismatch")
    ox_within.verify(raw,meta,plan,seed)
    if raw.chart!=field.chart or not np.allclose(
            field.move,reduce_strain(raw,profile).move,atol=1.e-6,rtol=0.):
        raise ValueError("Derived field mismatch")
    return field,info


def model(data,plan,seed,source,target,weights=None,threads=2):
    import torch
    ox_data.setup(data)
    torch.set_num_threads(threads)
    field,info = read(plan,seed,source,target)
    ck = ox_model.state(data if weights is None else weights,seed)
    base = ox_model.build(data,ck)
    dr = base.get_dr_per_winding().detach()
    method = Shifted(base.get_slice_to_spiral_transform(),LinearDepth(field,dr))
    return field,info,ck,method,dr


def evaluate(data,plan,seed,source,target,dest,weights=None,threads=2,sheet=None):
    import torch
    if dest.exists():
        raise FileExistsError(dest)
    y,meta,ck,method,dr = model(data,plan,seed,source,target,weights,threads)
    profile = meta["derived"]
    details = diagnostics(y,profile)
    details.update(ox_replay.probes(y,method))
    details.update(ox_within.winding_check(method,y.chart))
    print("Geometry",json.dumps(details,allow_nan=False),flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    original = ox_reference.score(data,dest/"lines",seed,ck,method,dr)
    scores = ox_reference.summarize(original)
    print("Lines and anchors",json.dumps(scores,allow_nan=False),flush=True)
    torch.set_num_threads(1)
    area = ox_patchscore.score(data,seed,dest/"patches.npz",ck,method,dr)
    report = dict(profile="inner-"+profile,seed=seed,diagnostics=details,scores=scores,patches=area)
    ox_data.store(dest/"summary.json",json.dumps(report,indent=2,allow_nan=False).encode("ascii"))
    if sheet is not None:
        torch.set_num_threads(threads)
        ox_within.save_grid(sheet,dict(meta,channel=profile),seed,target,method,dr)
    return report


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(required=True)
    a = cmds.add_parser("derive")
    b = cmds.add_parser("evaluate")
    b.add_argument("data",type=Path)
    for c in (a,b):
        c.add_argument("plan",type=Path)
        c.add_argument("seed",choices=("s1","s2"))
        c.add_argument("source",type=Path)
    a.add_argument("profile",choices=PROFILES)
    a.add_argument("target",type=Path)
    a.set_defaults(call=derive)
    b.add_argument("target",type=Path)
    b.add_argument("dest",type=Path)
    b.add_argument("--weights",type=Path)
    b.add_argument("--threads",type=int,default=2)
    b.add_argument("--sheet",type=Path)
    b.set_defaults(call=evaluate)
    args = vars(p.parse_args())
    call = args.pop("call")
    call(**args)
