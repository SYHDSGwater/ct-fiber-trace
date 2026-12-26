"""Fit, evaluate or export the Oxford layer-preserving correction."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np

from gaps import leaf_fit,leaf_geometry,leaf_lock
from gaps.radial_chart import Shifted
from . import ox_data,ox_model,ox_observe,ox_patchscore,ox_plan,ox_positions,ox_reference,ox_replay


def fit(folder,target,channel="phase"):
    c,items,head = ox_observe.read(folder)
    observation_hash = ox_positions.hash_file(folder/"aligned.bin")
    settings = leaf_fit.OPTIONS[channel]
    field = leaf_fit.estimate(items,c,settings)
    meta = dict(inputs=head,channel=channel,settings=asdict(settings),source=observation_hash)
    field.save(target,meta)
    print("Fitted",channel,ox_positions.hash_file(target),json.dumps(leaf_lock.inspect(field)),flush=True)


def verify(field,meta,plan,seed):
    c,boxes,sig = ox_plan.read(plan)
    expected = leaf_fit.OPTIONS[meta["channel"]]
    header = meta["inputs"]
    if (header["state"]!=ox_model.STATE[seed] or header["seed"]!=seed or header["model"]!="v2"
            or header["plan"]!=sig or header["boxes"]!=len(boxes)
            or header["pilot"] is not None or not header["ledger"]
            or meta["settings"]!=asdict(expected) or field.chart!=c):
        raise ValueError("A verified full phase bank is required")
    report = leaf_lock.inspect(field)
    if report["inverse_slope_min"]<.39999 or report["inverse_slope_max"]>1.60001:
        raise ValueError("The shift exceeds the configured depth bound")
    return report


def model(data,plan,seed,path,weights=None,threads=3):
    ox_data.setup(data)
    import torch
    torch.set_num_threads(threads)
    field,meta = leaf_lock.Lift.read(path)
    info = verify(field,meta,plan,seed)
    ck = ox_model.state(data if weights is None else weights,seed)
    net = ox_model.build(data,ck)
    dr = net.get_dr_per_winding().detach()
    warp = leaf_lock.WithinTurn(field,dr)
    method = Shifted(net.get_slice_to_spiral_transform(),warp)
    return field,meta,info,ck,method,dr


def winding_check(method,c,n=262144):
    """Probe the same normalized sheet bins on both sides including near the polar cut."""
    import torch
    rng = np.random.default_rng(49681)
    z = rng.uniform(c.z0,c.z1,n)
    a = rng.uniform(-np.pi,np.pi,n)
    u = rng.uniform(c.u0,c.u1,n)
    r = method.warp.pitch*u
    points = torch.tensor(np.column_stack([z,r*np.sin(a),r*np.cos(a)]),dtype=torch.float32)
    def q(s):
        angle = torch.atan2(s[:,1],s[:,2])/(2.*np.pi)
        return torch.linalg.vector_norm(s[:,1:],dim=1)/method.warp.pitch-angle
    with torch.inference_mode():
        old = q(points)
        new = q(method.warp.apply(points))
        changed = old.round()!=new.round()
        edge = (.5-(old-old.round()).abs())<2.e-5
        return dict(boundary_probes=n,changed_nearest=int(changed.sum()),
                    changed_interior=int((changed&~edge).sum()),near_boundary=int(edge.sum()),
                    max_delta=float(torch.max(abs(new-old))))


def evaluate(data,plan,seed,path,dest,weights=None,threads=3,sheet=None):
    """Independent scoring using unchanged reference routines and the original locations."""
    field,meta,info,ck,method,dr = model(data,plan,seed,path,weights,threads)
    import torch
    out = Path(dest)
    out.mkdir(parents=True,exist_ok=False)
    info.update(ox_replay.probes(field,method))
    info.update(winding_check(method,field.chart))
    print("Geometry",json.dumps(info,allow_nan=False),flush=True)
    rec = ox_reference.score(data,out/"lines",seed,ck,method,dr)
    print("Lines and anchors",json.dumps(ox_reference.summarize(rec),allow_nan=False),flush=True)
    torch.set_num_threads(1)
    patch = ox_patchscore.score(data,seed,out/"patches.npz",ck,method,dr)
    report = dict(profile="inner-"+meta["channel"],seed=seed,diagnostics=info,
                  scores=ox_reference.summarize(rec),patches=patch)
    ox_data.store(out/"summary.json",json.dumps(report,indent=2,allow_nan=False).encode("ascii"))
    if sheet is not None:
        torch.set_num_threads(threads)
        save_grid(sheet,meta,seed,path,method,dr)
    return report


def save_grid(target,meta,seed,path,method,dr):
    provenance = dict(source="ox-fr20",seed=seed,state=ox_model.STATE[seed],
                      profile="inner-"+meta["channel"],pitch=float(dr),
                      correction=ox_positions.hash_file(path),plan=meta["inputs"]["plan"],
                      observations=meta["inputs"]["ledger"])
    sheet = leaf_geometry.map_sheet(method,float(dr))
    sheet.save(target,provenance)
    check,description = leaf_geometry.Sheet.load(target)
    if (provenance!=description or not all(np.array_equal(getattr(sheet,key),getattr(check,key))
                                           for key in ("before","after","turns"))):
        raise ArithmeticError("Surface round trip failed")
    print("Surface",json.dumps(leaf_geometry.properties(sheet),allow_nan=False),flush=True)


def project(data,plan,seed,path,dest,weights=None,threads=3):
    _,meta,_,_,method,dr = model(data,plan,seed,path,weights,threads)
    save_grid(dest,meta,seed,path,method,dr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(required=True)
    f = subs.add_parser("fit")
    f.add_argument("folder",type=Path)
    f.add_argument("target",type=Path)
    f.add_argument("--channel",choices=tuple(leaf_fit.OPTIONS),default="phase")
    f.set_defaults(call=fit)
    for name,fn in (("evaluate",evaluate),("project",project)):
        r = subs.add_parser(name)
        r.add_argument("data",type=Path)
        r.add_argument("plan",type=Path)
        r.add_argument("seed",choices=tuple(ox_model.STATE))
        r.add_argument("path",type=Path)
        r.add_argument("dest",type=Path)
        r.add_argument("--weights",type=Path)
        r.add_argument("--threads",type=int,default=3)
        if name=="evaluate":
            r.add_argument("--sheet",type=Path)
        r.set_defaults(call=fn)
    args = vars(p.parse_args())
    fn = args.pop("call")
    fn(**args)


if __name__=="__main__":
    main()
