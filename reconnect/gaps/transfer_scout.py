"""Feasibility counts only, on PHerc. 0332. No model outputs."""
from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path
import json
import numpy as np
from bench.controls import record_id, SOURCE


def files(root):
    return sorted([*(root/"cross/hub").glob("*.json"),
                   *(root/"uncued-0332/controls").glob("*.json")],
                  key=lambda p:record_id(p.name))


def cubes(root):
    tile_paths={}
    for sub in ("cross", "uncued-0332"):
        for p in (root/sub/"tiles/ox").glob("z*"):
            tile_paths[tuple(map(int,p.name[1:].split("_")))]=p
    shifts = list(product(range(2), repeat=3))
    locations = np.array([p for p in sorted(tile_paths)
                          if all(tuple(p[i]+q[i] for i in range(3)) in tile_paths for q in shifts)])
    return locations*128, tile_paths


def windows(root, margin=36, lower=40, upper=128, interior=2, *, require_unmarked=True):
    origins,_=cubes(root)
    for p in files(root):
        data=json.loads(p.read_bytes())
        assert data["coordinates"]==dict(volume_uuid=SOURCE.uuid,scale_factor=1)
        cps=data["control_points"]
        if len(cps)<4+interior or "needs_reoptimization" in data.get("tags",[]):
            continue
        x = np.asarray([v["position"] for v in cps],float)[:,::-1]/4.
        for a in range(1,len(x)-2-interior):
            at=x[a]-origins
            keep=((at>=margin)&(at<=255-margin)).all(1)
            if not np.any(keep):
                continue
            for b in range(a+interior+1,min(a+14,len(x)-1)):
                length=np.linalg.norm(x[b]-x[a])
                if not lower<=length<=upper:
                    continue
                sub=cps[a-1:b+2]
                if require_unmarked and (any(w.get("tags") for w in sub) or
                        any((w.get("segment_to_next") or {}).get("tags") for w in sub[:-1])):
                    continue
                if max(np.linalg.norm(x[a]-x[a-1]),np.linalg.norm(x[b+1]-x[b]))>80:
                    continue
                if min(np.linalg.norm(x[a]-x[a-1]),np.linalg.norm(x[b+1]-x[b]))<4:
                    continue
                outside=x[[a-1,a,b,b+1]]
                room=np.minimum(outside.min(0)-origins,origins+255-outside.max(0)).min(1)
                boundary=np.minimum(x[[a,b]].min(0)-origins,origins+255-x[[a,b]].max(0)).min(1)
                ok=(boundary>=margin)&(room>=3)
                if ok.any():
                    j=int(np.argmax(np.where(ok,boundary,-np.inf)))
                    yield record_id(p.name),a,b,length,origins[j],x[a-1:b+2]


if __name__=="__main__":
    root=Path("../local")
    for margin,lower,upper,inner in ((32,32,144,1),(36,40,128,2),(52,56,112,2),
                                     (72,48,128,2),(52,96,192,2)):
        w=list(windows(root,margin,lower,upper,inner))
        nc=Counter(k for k,*_ in w)
        cells=Counter(tuple(row[4]) for row in w)
        print(margin,lower,upper,inner,len(w),len(nc),len(cells),max(nc.values(),default=0))
