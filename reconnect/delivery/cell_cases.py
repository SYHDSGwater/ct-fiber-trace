"""Choose occupied spatial cells without passing a single annotated point to inference."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from .turn_cases import SHAPE,SIDE,groups,source,partition
from .restart_store import blocks
from .p4measure import save

WIDTH = 112
CUT = 9728
EXPECTED = {"dev":(399,1743,570,3099,836,6789),"test":(641,4880,1413,1942,2225,4168)}


def box(q,part=None):
    if set(q)!={"origin"}:
        raise ValueError("Only a regular-grid origin is permitted")
    o = np.asarray(q["origin"])
    if (o.shape!=(3,) or o.dtype.kind not in "iu" or np.any(o<0) or np.any(o+SIDE>SHAPE)
            or np.any((o+SIDE//2-WIDTH//2)%WIDTH)):
        raise ValueError("CT cube outside fixed tiling")
    if part is not None:
        if (part not in EXPECTED or (part=="dev" and o[0]+SIDE>CUT) or
                (part=="test" and o[0]<CUT)):
            raise ValueError("Wrong axial slab")
    return o.astype(int)


def queries(path):
    rows = json.loads(path.read_bytes())
    if not isinstance(rows,list) or not rows:
        raise ValueError("Need a nonempty list of regions")
    keys = [tuple(box(q)) for q in rows]
    if keys!=sorted(set(keys)):
        raise ValueError("Unexpected cube order")
    return rows


def form(root,fetch=False):
    cells = {k:defaultdict(list) for k in EXPECTED}
    for tag,i,points,turns in groups(root,fetch):
        part = partition(points)
        if part is None:
            continue
        index = np.floor(points/WIDTH).astype(int)
        for b in np.unique(index,axis=0):
            keep = np.flatnonzero((index==b).all(axis=1))
            if len(keep)<2:
                continue
            o = tuple((WIDTH*b+WIDTH//2-SIDE//2).tolist())
            cells[part][o].append(dict(group=tag+"/"+i,indices=keep.tolist()))
    source(root,"umbilicus",fetch)
    return {part:[({"origin":list(o)},rows[o]) for o in sorted(rows)] for part,rows in cells.items()}


def verify(cases,part):
    chunk = set()
    counts = [0]*4
    for q,labels in cases:
        o = box(q,part)
        chunk.update(blocks(o,o+SIDE-1,128,SHAPE))
        for item in labels:
            i = int(item["group"].startswith("same_"))
            n = len(item["indices"])
            counts[i] += n
            counts[i+2] += n*(n-1)//2
    totals = (len(cases),len(chunk),*counts)
    if totals!=EXPECTED[part]:
        raise ValueError(f"Changed window selection {totals}")
    return chunk


def draw(root,dest,fetch=False):
    if dest.exists():
        raise FileExistsError(dest)
    previous = set()
    for part,cases in form(root,fetch).items():
        here = verify(cases,part)
        if previous&here:
            raise ValueError("Repeated CT chunk across slabs")
        previous.update(here)
        folder = dest/part
        folder.mkdir(parents=True)
        save(folder/"queries.json",[q for q,_ in cases])
        save(folder/"private.json",[y for _,y in cases])
        if queries(folder/"queries.json")!=[q for q,_ in cases]:
            raise ValueError("Changed inputs")
        print(part,len(cases),len(here),EXPECTED[part][2:])


if __name__=="__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for name in ("root","dest"):
        a.add_argument(name,type=Path)
    a.add_argument("--fetch",action="store_true")
    draw(**vars(a.parse_args()))
