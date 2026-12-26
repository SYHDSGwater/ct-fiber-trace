"""Review one operator-selected interval, given two end marks and their secants.

Coordinates in this entry point are local ZYX in array voxels. A and B are
the fixed endpoints. The other two points give the incoming directions.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

from ctfiber.frames import Frame
from ctfiber.io import open_volume
from .sources import Tip,Fiber,xyz
from . import engine,review


def prepare(positions,shape,family=""):
    marks=xyz(positions)
    if marks.shape!=(4,3) or family not in ("","H","V"):
        raise ValueError("Use outer A, A, B and outer B, with optional H or V family")
    stubs=marks[[0,1,3,2]].reshape(2,2,3).copy()
    if np.any(stubs[:,1]<0.) or np.any(stubs[:,1]>np.asarray(shape)-1):
        raise ValueError("Both fixed ends must be inside the image")
    lengths=np.linalg.norm(stubs[:,0]-stubs[:,1],axis=1)
    span=float(np.linalg.norm(stubs[0,1]-stubs[1,1]))
    if not (32.<=span<=180. and np.all((lengths>=4.)&(lengths<=160.))):
        raise ValueError("Use a 32–180 voxel interval, with 4–160 voxels of exterior context")
    # As in p4measure, exterior points only define unit headings. They may
    # lie outside an image crop. Do not truncate them component by component.
    for v in stubs:
        for _ in range(4):
            if np.all(v[0]>=0.) and np.all(v[0]<=np.asarray(shape)-1):
                break
            v[0]=(v[0]+v[1])*.5
        if np.any(v[0]<0.) or np.any(v[0]>np.asarray(shape)-1):
            raise ValueError("Include more CT beyond each end")
    banks=[]
    for i,name in enumerate(("start","finish")):
        source=Fiber(name,marks[[0,1] if not i else [2,3]],family)
        banks.append([Tip(name,("last","first")[i],family,stubs[i],source)])
    return banks,stubs,int(2*np.ceil(span)+24)


def connect(image,positions,family,backend,*,network=None):
    (left,right),stubs,limit=prepare(positions,image.shape,family)
    tracks,_=engine.forecast(image,stubs,limit,backend)
    a,b=stubs[:1],stubs[1:]
    decision=engine.choose(a,b,tracks,limit)
    info=dict(known_pair=True,mass=float(decision.bounds.low[0,0]),limit=limit,
              marks_zyx=np.asarray(positions,float).tolist())
    candidates=[]
    if decision.selected[0]>=0:
        if network is None:
            network=engine.correction.load_model(engine.MODEL,backend,engine.MODEL_SHA)
        candidates=list(engine.reconstruct(image,a,b,tracks,decision,network))
    return left,right,candidates,info


def examine(args):
    if args.dest.exists():
        raise FileExistsError(args.dest)
    image=open_volume(args.volume)
    frame=Frame(args.base_step,args.volume_id)
    marks=np.array([args.before,args.start,args.end,args.after])
    if getattr(args,"reuse_afv",None) or getattr(args,"reuse_json",None):
        prepare(marks,image.shape,args.family)
        from .existing import inspect
        if inspect(args,image,frame,marks):
            return
    if args.backend!="numpy":
        import torch
        torch.set_num_threads(1)
        if int(np.prod(image.shape,dtype=object))>640**3:
            raise ValueError("Use the NumPy reader on a full volume or pass a small dense region")
        image=np.asarray(image)
        if not image.flags.writeable:
            image=image.copy()
    if getattr(args,"prefer_follower",None):
        from .directed import first
        a,b,cases,stats=first(image,marks,args.family,args.backend,args.prefer_follower)
        print("Decision route",stats["route"])
    else:
        a,b,cases,stats=connect(image,marks,args.family,args.backend)
    stamp=review.write(args.dest,image,a,b,cases,frame=frame,origin=args.origin,
        stats=stats,title="Operator-selected interval")
    print("Offered" if cases else "Abstained","· model mass",round(stats["mass"],6),"· review",stamp[:10])
    print((args.dest/"review.html").resolve())


def arguments(tasks):
    p=tasks.add_parser("anchors",help="Review one interval with four explicit local ZYX positions")
    p.add_argument("volume",type=Path)
    p.add_argument("dest",type=Path)
    for name in ("before","start","end","after"):
        p.add_argument("--"+name,metavar=("Z","Y","X"),nargs=3,type=float,required=True)
    p.add_argument("--family",choices=("H","V"),default="")
    p.add_argument("--prefer-follower",type=Path,help="Verified local follower installation for a first pass")
    reuse=p.add_mutually_exclusive_group()
    reuse.add_argument("--reuse-afv",type=Path,help="Inspect an existing trajectory first")
    reuse.add_argument("--reuse-json",type=Path,nargs="+",help="Inspect existing source files first")
    p.add_argument("--origin",nargs=3,type=float,default=[0,0,0])
    p.add_argument("--volume-id")
    p.add_argument("--base-step",type=float,default=1.)
    p.add_argument("--backend",choices=("cpu","cuda","numpy"),default="numpy")
