"""Check Paris 4 coordinate registration and quantify measurement availability.

Coordinates for this diagnostic are native XYZ, distances reported on level 2.
Analyze only the already-used 80 files while setting geometry conventions.
"""
from __future__ import annotations

import collections
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from scipy.spatial import cKDTree

from .paris import OUT,AFV,SCOPE
from ctfiber.frames import Frame
from gaps.sources import _check_afv, _flags, canonical

VOLUME_ID="20260411134726"


def manual_names(folder=OUT/"manual"):
    return sorted(folder.glob("*.json"),
                  key=lambda p:hashlib.sha256(("v1/controls/"+p.name).encode()).digest())


def controlled(p):
    doc=json.loads(p.read_text(encoding="utf-8-sig"))
    controls=doc["control_points"]
    cls=doc.get("hv_classification") or {}
    label=canonical(cls.get("manual_tag")) or canonical(cls.get("automatic_tag"))
    space=doc.get("vc_open_data_coordinate_space")
    if space not in (None,SCOPE,SCOPE+"@L0"):
        raise ValueError("Unexpected coordinate space")
    if (doc.get("vc_open_data_source_coordinate_level",0)!=0 or
        doc.get("vc_open_data_source_coordinate_scale_factor",1)!=1):
        raise ValueError("Unexpected scale")
    cp=np.array([c["position"] for c in controls],float).reshape(-1,3)
    return doc,cp,label,space


def reader():
    db=sqlite3.connect(AFV.absolute().as_uri()+"?immutable=1&mode=ro",uri=True)
    db.execute("pragma trusted_schema=OFF")
    db.execute("pragma query_only=ON")
    db.execute("pragma temp_store=MEMORY")
    _check_afv(db,Frame(base_step=4.,volume_id=VOLUME_ID))
    return db


def nearby(db,q,radius):
    query="""select b.fiber_id,b.first_segment,b.points,f.family,f.point_count
             from block_bounds r cross join blocks b on r.id=b.id
             cross join fibers f on f.id=b.fiber_id
             where r.min_x<=? and r.max_x>=? and r.min_y<=? and r.max_y>=?
               and r.min_z<=? and r.max_z>=?"""
    params=[float(u) for x in q for u in (x+radius,x-radius)]
    for key,first,raw,kind,n in db.execute(query,params):
        yield key,first,np.frombuffer(raw,dtype="<f8").reshape(-1,3),kind,n


def project(point,path):
    a=path[:-1]
    u=path[1:]-a
    t=np.clip(np.einsum("ij,ij->i",point-a,u)/np.maximum((u*u).sum(1),1e-12),0.,1.)
    d=np.linalg.norm(a+t[:,None]*u-point,axis=1)
    i=int(np.argmin(d))
    return float(d[i]),i+float(t[i])


def scout():
    t=time.monotonic()
    names=manual_names()
    print("names",len(names),hashlib.sha256("\n".join(p.name for p in names[:80]).encode()).hexdigest(),flush=True)
    with closing(reader()) as db:
        print("block",db.execute("select id,first_segment,length(points) from blocks limit 2").fetchall())
        print("frame",db.execute("select value from metadata where key='frame'").fetchone())
        info=collections.Counter()
        rows=[]
        for p in names[:80]:
            doc,cp,tag,space=controlled(p)
            info[bool(space),tag]+=1
            for q in cp[::max(1,len(cp)//12)]:
                kinds=[]
                for k,s,path,family,n in nearby(db,q,48.):
                    d,_=project(q,path)
                    kinds.append((d/4.,family==tag,k))
                ds=[v[0] for v in kinds if v[1]]
                rows.append([int(bool(space)),min(ds,default=12.),min([v[0] for v in kinds],default=12.),
                             sum(d<=3 and ok for d,ok,_ in kinds),q[2]/4])
        print("docs",info)
        data=np.asarray(rows)
        for i in [1.,0.]:
            a=data[data[:,0]==i]
            if len(a):
                print("frame_supplied",bool(i),"n",len(a),"same Q10/50/90",
                      np.round(np.quantile(a[:,1],[.1,.5,.9]),2),"any",
                      np.round(np.quantile(a[:,2],[.1,.5,.9]),2),
                      "within 3",sum(a[:,1]<=3),"many",sum(a[:,3]>1))
        print("elapsed",round(time.monotonic()-t,2))


if __name__=="__main__":
    scout()
