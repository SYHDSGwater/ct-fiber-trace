"""Evaluate mesh displacements on the previously inspected Oxford line sample."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from gaps import leaf_lock,leaf_strain,sheet_distance as measure
from . import ox_data,ox_model,ox_positions,ox_within,ox_strain

RULES = ("phase","linear","band","intensity","relative","smooth")
VARIANTS = ("initial",)+RULES
KINDS = ("median","nearest")


def locations(base,dr,lines):
    """Fix original spiral coordinates once for every method."""
    import torch
    import sample_spiral
    targets = []
    refs = []
    zlist = []
    angles = {k:[] for k in KINDS}
    with torch.inference_mode():
        for _,points in sorted(lines,key=lambda pair:float(np.mean(pair[1][:,0]))):
            x = np.asarray(points)
            t = torch.cat([base(batch) for batch in
                           torch.tensor(x,dtype=torch.float32).split(20000)])
            theta,yx = sample_spiral.get_theta(t[:,1:])
            turn = np.unwrap(theta.numpy().astype(float))/(2.*np.pi)
            w = torch.linalg.vector_norm(yx,dim=1).numpy().astype(float)/float(dr)-turn
            center = np.rint(np.median(w))
            angles["median"].append(turn+center)
            angles["nearest"].append(turn+np.rint(w))
            targets.append(len(x))
            refs.append(x)
            zlist.append(t[:,0].numpy().astype(float))
    if len(targets)!=51 or sum(targets)!=152139 or min(targets)<200:
        raise ValueError("Unexpected scoring sample")
    q = np.vstack(refs).astype(float)
    z = np.concatenate(zlist)
    u = np.concatenate([np.concatenate(angles[k])for k in KINDS])
    idx = measure.locate(np.tile(z,len(KINDS)),u)
    return q,np.array(targets),idx


def transfers(base,dr,lattice,field,linear=False):
    """Actual vertices in the input frame. No reference values enter the inverse map."""
    import torch
    if field is None:
        warp = None
    else:
        warp = (leaf_strain.LinearDepth if linear else leaf_lock.WithinTurn)(field,dr)
    vertices = torch.from_numpy(lattice.vertices(dr))
    points = []
    with torch.inference_mode():
        for x in vertices.split(16384):
            if warp is not None:
                x = warp.apply(x,inverse=True)
            points.append(base.inv(x).cpu().numpy())
    v = np.vstack(points)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite inverse sheet coordinates")
    return v


def check_fields(seed,plan,source,method):
    path = source/("inner-"+method+"-"+seed+".npz")
    phase = source/("inner-phase-"+seed+".npz")
    if method in leaf_strain.PROFILES:
        field,_ = ox_strain.read(plan,seed,phase,path)
    else:
        field,meta = leaf_lock.Lift.read(path)
        if meta["channel"]!=method:
            raise ValueError("Wrong variable")
        ox_within.verify(field,meta,plan,seed)
    return field


def save(path,**values):
    with path.open("xb")as f:
        np.savez_compressed(f,**values)


def run(data,plan,source,seed,dest,weights=None,threads=2):
    """One process per frozen fit. Write private arrays in an isolated directory."""
    if dest.exists():
        raise FileExistsError(dest)
    start = time.monotonic()
    ox_data.setup(data)
    import s1_score as ref
    import torch
    torch.set_num_threads(threads)
    ck = ox_model.state(data if weights is None else weights,seed)
    m = ox_model.build(data,ck)
    tr = m.get_slice_to_spiral_transform()
    dr = float(m.get_dr_per_winding().detach())
    dest.mkdir(parents=True)
    ox_data.store(dest/"dataset/umbilicus.json",ox_data.read(data,"umbilicus/umbilicus.json"))
    with patch.object(ref.S,"D",str(dest.resolve())):
        lines = ref.S.load_lines(str(ox_data.lines(data)),8)
    reference,counts,sites = locations(tr,dr,lines)
    size = len(reference)
    all_ref = np.tile(reference,(len(KINDS),1))
    print(seed,"unique vertices",len(sites.lattice),"sites",size,flush=True)
    memo = {"state":ox_model.STATE[seed],"step":sites.step,"angular":sites.angular,"files":{}}
    for name in VARIANTS:
        field = check_fields(seed,plan,source,name) if name!="initial" else None
        v = transfers(tr,dr,sites,field,name in leaf_strain.PROFILES)
        if name=="phase":
            first = v
        if name=="linear":
            gap = float(np.max(np.linalg.norm(v-first,axis=1)))
            memo["phase_linear_max"] = gap
            if gap>.001:
                raise ValueError("Changed sheet center in the depth-only control")
        y,d,f = sites.measure(v,all_ref)
        if name=="initial":
            initial = y
        file = dest/(name+".npz")
        movement = np.linalg.norm(y-initial,axis=1)
        step = np.linalg.norm(np.diff(y,axis=0),axis=1)
        mismatch = np.linalg.norm(np.diff(y,axis=0)-np.diff(all_ref,axis=0),axis=1)
        # Never compare endpoints of two different reference lines.
        ends = np.cumsum(np.tile(counts,len(KINDS)))-1
        step = np.r_[step,0.]
        mismatch = np.r_[mismatch,0.]
        step[ends] = mismatch[ends] = 0.
        save(file,counts=counts,dist=d,facet=f,move=movement,edge=step,error=mismatch)
        memo["files"][file.name] = ox_positions.hash_file(file)
        print("Readout",name,len(v),round(time.monotonic()-start,1),flush=True)
    ox_data.store(dest/"complete.json",json.dumps(memo,allow_nan=False).encode("ascii"))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("data","plan","source"):
        p.add_argument(name,type=Path)
    p.add_argument("seed",choices=tuple(ox_model.STATE))
    p.add_argument("dest",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--threads",type=int,default=2)
    run(**vars(p.parse_args()))
