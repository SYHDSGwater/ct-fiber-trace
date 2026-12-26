"""Route an operator to an existing trajectory before proposing another one."""
from __future__ import annotations
from pathlib import Path
import numpy as np

from ctfiber.geometry import distances,interpolate
from .render import atlas
from .replicas import project
from .review import save_json,write_html
from .sources import Region,afv_fibers,vc3d_fibers


def select(fibers,anchors,family):
    positions=np.asarray(anchors,dtype=float)
    if positions.shape!=(2,3) or not np.isfinite(positions).all() or family not in ("H","V"):
        raise ValueError("Supply two valid anchor points and an explicit family H or V")
    best=None
    n=0
    for src in fibers:
        if src.family!=family:
            continue
        x=src.points
        if np.any(x.max(0)<positions.max(0)-8.) or np.any(x.min(0)>positions.min(0)+8.):
            continue
        d,s=project(positions,x)
        if d.max()>8. or abs(s[0]-s[1])<8.:
            continue
        n+=1
        cost=float(d@d)
        if best is None or cost<best[0]:
            best=(cost,src,d,s)
    if best is None:
        return None
    _,src,d,s=best
    x=src.points
    if s[1]<s[0]:
        x=x[::-1]
        s=distances(x)[-1]-s
    arc=distances(x)
    start,end=interpolate(x,arc,s)
    section=np.vstack((start,x[(arc>s[0])&(arc<s[1])],end))
    info=dict(status="inspect_existing",source=src.key,family=src.family,
              endpoint_errors=d.tolist(),candidates=n,protected=list(map(bool,src.blocked)))
    return info,section


def inspect(args,image,frame,marks):
    if not args.family:
        raise ValueError("Existing-trajectory search requires --family H or V")
    if args.reuse_afv:
        # A qualifying polyline must meet the first anchor's eight-voxel box.
        box=Region(tuple(marks[1]),(1.,0.,0.),8.,8.)
        sources=afv_fibers(args.reuse_afv,frame,args.origin,region=box,family=args.family)
    else:
        paths=[]
        for path in args.reuse_json:
            paths.extend(sorted(path.glob("*.json")) if path.is_dir() else [path])
        if not paths:
            raise ValueError("No existing trajectory files")
        sources=vc3d_fibers(paths,frame,args.origin)
    found=select(sources,marks[1:3],args.family)
    if found is None:
        return False
    info,points=found
    note=("An existing same-family trace reaches both marks. "
          "Inspect the original source before drawing a new interval. "
          "The endpoints are projections. No new connection is proposed.")
    label="Existing trajectory"
    metrics=[["Start offset",f'{info["endpoint_errors"][0]:.2f} vx'],
             ["End offset",f'{info["endpoint_errors"][1]:.2f} vx'],
             ["Candidate traces",str(info["candidates"])]]
    item=dict(label=label,id="existing",heading=label,volume=args.volume_id or "Local CT",
        note=note+" Source "+info["source"],flags=["Protected endpoint on this source"] if any(info["protected"]) else [],
        metrics=metrics,focus=10,origin=list(args.origin),baseStep=args.base_step,
        scan=atlas(image,points,dict(left=marks[:2],right=marks[2:],chord=marks[1:3])))
    dest=Path(args.dest)
    dest.mkdir(exist_ok=False,parents=True)
    save_json(dest/"existing.json",info)
    write_html(dest/"review.html",dict(title=label,items=[item],readOnly=True,summary={},
                                       notice="Existing geometry · read only · no export"))
    print("Inspect existing trajectory",info["source"],"of",info["candidates"],"qualifying trajectories")
    print((dest/"review.html").resolve())
    return True
