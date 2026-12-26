"""Stream a verified Atlas band bank into a single within-turn correction."""
from __future__ import annotations
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json
import time

import numpy as np

from gaps import leaf_band,leaf_fit,leaf_lock
from . import ox_cells,ox_model,ox_plan,ox_positions


def solve(plan,positions,bank,seed,state,dest,device="cuda"):
    """Use the fixed CT origins and the inverse coordinates of the chosen fit."""
    if dest.exists():
        raise FileExistsError(dest)
    start = time.monotonic()
    chart,origins,sig = ox_plan.read(plan)
    sites = np.load(positions,mmap_mode="r",allow_pickle=False)
    if sites.dtype!=np.float32 or sites.shape!=(int(np.prod(chart.shape)),3):
        raise ValueError("Wrong input geometry")
    book = ox_positions.hash_file(bank/"complete.json")
    def progress(k,n):
        print("Band tiles",k,len(origins),n,round(time.monotonic()-start,1),flush=True)
    stream = ((origin,tile.band)for origin,tile in ox_cells.bank(plan,bank,"v2",device))
    field = leaf_band.estimate(chart,sites,stream,progress=progress)
    if book!=ox_positions.hash_file(bank/"complete.json"):
        raise ValueError("Bank changed during processing")
    inputs = dict(seed=seed,state=state,model="v2",plan=sig,pilot=None,
                  ledger=book,boxes=len(origins))
    meta = dict(inputs=inputs,source=ox_positions.hash_file(positions),channel="band",
                settings=asdict(leaf_fit.OPTIONS["band"]),sampler="streamed-band")
    dest.parent.mkdir(exist_ok=True,parents=True)
    field.save(dest,meta)
    other,header = leaf_lock.Lift.read(dest)
    if other.chart!=field.chart or header!=meta or not np.array_equal(other.move,field.move):
        raise ArithmeticError("Different serialized field")
    print("Fitted",seed,ox_positions.hash_file(dest),round(time.monotonic()-start,1),flush=True)
    return field


def run(plan,positions,seed,bank,dest,device="cuda"):
    chart,_,_ = ox_plan.read(plan)
    ox_positions.read(positions,chart,seed)
    src = positions/("positions-"+seed+".npy")
    return solve(plan,src,bank,seed,ox_model.STATE[seed],dest,device)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("positions",type=Path)
    p.add_argument("seed",choices=("s1","s2"))
    p.add_argument("bank",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda",
                   help="The device recorded when acquiring the bank. This step uses the CPU.")
    run(**vars(p.parse_args()))
