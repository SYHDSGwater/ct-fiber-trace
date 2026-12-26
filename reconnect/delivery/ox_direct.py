"""Regenerate the within-turn intensity control directly from the original CT."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from gaps import ct_layers,leaf_fit,leaf_lock
from . import ox_data,ox_model,ox_plan,ox_positions,ox_volume


def digest_move(field):
    return sha256(np.ascontiguousarray(field.move,dtype="<f4").tobytes()).hexdigest()


def run(plan,positions,seed,cache,dest,*,fetch=False,keep=192):
    """Reads a spiral node map, box geometry and CT. Evaluation inputs stay closed."""
    if dest.exists():
        raise FileExistsError(dest)
    start = time.monotonic()
    grid,origins,sig = ox_plan.read(plan)
    physical = ox_positions.read(positions,grid,seed)
    data = ox_volume.CT(cache,fetch=fetch,keep=keep)
    def progress(i,n,items):
        print("Direct CT",i,n,items,len(data.proof()),round(time.monotonic()-start,2),flush=True)
    field = ct_layers.refine(grid,physical,origins,data.box,progress=progress)
    tiles = data.proof()
    if not tiles:
        raise ArithmeticError("No CT read")
    header = dict(state=ox_model.STATE[seed],seed=seed,plan=sig,model="intensity-only",
                  boxes=len(origins),pilot=None,ledger=sha256(json.dumps(tiles,
                  sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest())
    settings = asdict(leaf_fit.OPTIONS["intensity"])
    meta = dict(inputs=header,channel="intensity",settings=settings,tiles=len(tiles),
                source=ox_positions.hash_file(positions/("positions-"+seed+".npy")))
    dest.mkdir(parents=True)
    ox_data.store(dest/"ct.json",json.dumps(tiles,sort_keys=True).encode("ascii"))
    field.save(dest/"lift.npz",meta)
    copy,info = leaf_lock.Lift.read(dest/"lift.npz")
    if info!=meta or not np.array_equal(field.move,copy.move):
        raise ArithmeticError("Failed to serialize the computed field")
    print("Layer digest",digest_move(field),"seconds",round(time.monotonic()-start,1),flush=True)


def verify(plan,seed,dest):
    grid,origins,sig = ox_plan.read(plan)
    field,meta = leaf_lock.Lift.read(dest/"lift.npz")
    tiles = json.loads((dest/"ct.json").read_bytes())
    ledger = sha256(json.dumps(tiles,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()
    expected = dict(state=ox_model.STATE[seed],seed=seed,plan=sig,model="intensity-only",
                    boxes=len(origins),pilot=None,ledger=ledger)
    if (field.chart!=grid or meta["inputs"]!=expected or meta["channel"]!="intensity"
            or meta["tiles"]!=len(tiles) or not len(tiles)
            or meta["settings"]!=asdict(leaf_fit.OPTIONS["intensity"])):
        raise ValueError("Wrong source or grid")
    return field,meta


def compare(plan,seed,dest,other):
    """Compare two completed products only after reading the direct output."""
    x,meta = verify(plan,seed,dest)
    y,prior = leaf_lock.Lift.read(other)
    if (x.chart!=y.chart or prior["channel"]!="intensity" or
            any(meta["inputs"][k]!=prior["inputs"][k]for k in ("seed","state","plan","boxes","pilot"))):
        raise ValueError("Different inputs")
    delta = abs(x.move-y.move)
    report = dict(total=int(delta.size),differing=int(np.count_nonzero(delta)),
                  maximum=float(delta.max()),mean=float(delta.mean()),equivalent=bool(np.array_equal(x.move,y.move)),
                  direct=digest_move(x),control=digest_move(y))
    print("Direct equivalence",json.dumps(report),flush=True)
    return report


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True)
    a = modes.add_parser("fit")
    b = modes.add_parser("compare")
    a.add_argument("plan",type=Path)
    a.add_argument("positions",type=Path)
    a.add_argument("seed",choices=("s1","s2"))
    a.add_argument("cache",type=Path)
    a.add_argument("dest",type=Path)
    a.add_argument("--keep",type=int,default=192)
    a.add_argument("--fetch",action="store_true")
    a.set_defaults(call=run)
    b.add_argument("plan",type=Path)
    b.add_argument("seed",choices=("s1","s2"))
    b.add_argument("dest",type=Path)
    b.add_argument("other",type=Path)
    b.set_defaults(call=compare)
    opts = vars(p.parse_args())
    action = opts.pop("call")
    action(**opts)
