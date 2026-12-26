"""Extend one verified Sheet Center strip without a second Atlas inference.

The original strip stays untouched. The added quarter turn of overlap is
required to match exactly. Use --fetch only to read missing public CT chunks.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import json
import time

import numpy as np

from delivery import ox_model,ox_plan,ox_positions,ox_sheet,ox_workflow
from gaps.leaf_geometry import Sheet
import join_windows
import pair_window


def inputs(original,cache):
    info=json.loads((original/"record.json").read_bytes())
    settings=info["settings"]
    seed=settings["seed"]
    field=original/"band.npz"
    plan=cache/"plans/strip.json"
    expected=ox_workflow.PLANS["strip"]
    if (seed not in ox_model.STATE or settings["scope"]!="strip" or settings["channel"]!="band"
            or info["state"]!=ox_model.STATE[seed] or info["plan"]!=expected
            or info["regions"]!=773 or ox_plan.read(plan)[2]!=expected):
        raise ValueError("Use a completed Oxford Band strip and its original cache")
    path=original/"sheet.npz"
    if ox_positions.hash_file(path)!=info["sheet"]:
        raise ValueError("Different sheet")
    sheet,meta=Sheet.load(path)
    _,header,src=ox_sheet.read(plan,seed,field)
    if (sheet.domain!=ox_workflow.geometry("strip")[1] or
            meta["source"]!="ox-fr20" or meta["profile"]!="inner-band" or
            meta["correction"]!=ox_positions.hash_file(src) or
            meta["observations"]!=header["inputs"]["ledger"] or
            meta["state"]!=info["state"] or meta["seed"]!=seed):
        raise ValueError("Inconsistent initial strip")
    return seed,sheet.domain,plan,field


def comparison(old,new):
    a,meta=Sheet.load(old)
    b,info=Sheet.load(new)
    if meta!=info or a.domain!=b.domain:
        raise ValueError("Different reprojected sources")
    record={}
    for key in ("before","after","turns"):
        x,y=getattr(a,key),getattr(b,key)
        diff=x.astype(float)-y.astype(float)
        d=np.abs(diff) if diff.ndim==2 else np.linalg.norm(diff,axis=-1)
        record[key]=dict(n=int(d.size),changed=int(np.count_nonzero(d)),
                         mean=float(d.mean()),maximum=float(d.max()))
    return record


def run(original,cache,dest,*,fetch=False,contacts=False,no_review=False,threads=2,reproject=False):
    if dest.exists():
        raise FileExistsError("Choose a fresh destination")
    for parent in (original,cache):
        if dest.resolve().is_relative_to(parent.resolve()):
            raise ValueError("Choose a destination outside the original run and cache")
    t=time.monotonic()
    seed,domain,plan,field=inputs(original,cache)
    second=dest/"next"
    print("Reusing strip",seed,"without new inference",flush=True)
    if contacts:
        from gaps import crossing
        if not crossing.COMPILED:
            raise RuntimeError("Install Numba for --contacts or omit this flag")
    def project(where,turn):
        return pair_window.export(cache/"data",plan,field,where,turn=turn,
                                  start=int(domain.start_z),
                                  stop=int(domain.start_z+domain.step*(domain.rows-1)),
                                  seed=seed,threads=threads,contacts=False)
    first=original/"sheet.npz"
    if reproject:
        local=dest/"reprojected"
        project(local,domain.turn)
        record=comparison(first,local/"sheet.npz")
        ox_workflow.write(dest/"reprojection.json",record)
        print("Reprojected from the same field",record,flush=True)
        first=local/"sheet.npz"
    project(second,domain.turn+1)
    target=dest/"joined"
    ct=None if no_review else cache/"ct"
    try:
        report=join_windows.run(target,[first,second/"sheet.npz"],
                                contacts=contacts,ct=ct,fetch=fetch and not no_review)
    except ValueError as error:
        if not reproject and "seam" in str(error):
            raise ValueError("Overlap differs. Keep the originals and use --reproject in a new destination.") from error
        raise
    print("Verified overlaps",report["verified_overlap_per_grid"])
    print("Elapsed",round(time.monotonic()-t,2),"seconds",flush=True)
    return target


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("original","cache","dest"):p.add_argument(k,type=Path)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--contacts",action="store_true")
    p.add_argument("--no-review",action="store_true",help="Only produce meshes and diagnostics")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--reproject",action="store_true",help="Regenerate both surfaces locally using the existing Band field")
    run(**vars(p.parse_args()))
