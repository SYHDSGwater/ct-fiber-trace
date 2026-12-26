"""Project one corrected FR20 sheet and export matching surface pairs.

Use a raw intensity directory from ox_direct or a verified correction
file from ox_within. The analysis grid uses continuous spiral coordinates.
"""
from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from gaps import leaf_geometry,leaf_lock,sheet_precision
from gaps.radial_chart import Shifted
from . import ox_data,ox_direct,ox_leaf,ox_model,ox_positions,ox_within


def attach(base,dr,field,device="cpu"):
    return Shifted(base,leaf_lock.WithinTurn(field,dr,device=device))


def read(plan,seed,correction):
    if correction.is_dir():
        field,metadata = ox_direct.verify(plan,seed,correction)
        return field,metadata,correction/"lift.npz"
    field,metadata = leaf_lock.Lift.read(correction)
    ox_within.verify(field,metadata,plan,seed)
    return field,metadata,correction


def save(target,sheet,path,meta,seed,dr):
    provenance = dict(source="ox-fr20",seed=seed,state=ox_model.STATE[seed],
                      profile="inner-"+meta["channel"],pitch=float(dr),
                      correction=ox_positions.hash_file(path),plan=meta["inputs"]["plan"],
                      observations=meta["inputs"]["ledger"],model=meta["inputs"]["model"],
                      projection="late-rounding")
    target.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(target,provenance)
    back,header = leaf_geometry.Sheet.load(target)
    if header!=provenance or sheet.domain!=back.domain:
        raise ArithmeticError("Different sheet source or geometry")
    for k in ("before","after","turns"):
        np.testing.assert_array_equal(getattr(sheet,k),getattr(back,k))
    metrics = leaf_geometry.properties(back)
    print("Mesh",json.dumps(metrics,allow_nan=False),flush=True)
    return metrics


def run(data,plan,seed,correction,target,*,weights=None,threads=2,export=None):
    import torch
    if target.exists():
        raise FileExistsError(target)
    if export is not None and export.exists():
        raise FileExistsError(export)
    ox_data.setup(data)
    torch.set_num_threads(threads)
    field,meta,path = read(plan,seed,correction)
    ck = ox_model.state(data if weights is None else weights,seed)
    model = ox_model.build(data,ck)
    dr = float(model.get_dr_per_winding().detach())
    transform = attach(model.get_slice_to_spiral_transform(),dr,field)
    print("Projecting",seed,meta["channel"],dr,flush=True)
    sheet = sheet_precision.map_sheet(transform,dr)
    result = save(target,sheet,path,meta,seed,dr)
    if export is not None:
        ox_leaf.export(target,export,level=2)
    return result


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("seed",choices=("s1","s2"))
    p.add_argument("correction",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--export",type=Path,help="Additionally create L0 tifxyz before and after")
    p.add_argument("--weights",type=Path)
    p.add_argument("--threads",type=int,default=2)
    run(**vars(p.parse_args()))
