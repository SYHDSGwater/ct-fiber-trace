"""Local spatial queries on a closed, read-only Automated Fiber Volume.

A search of a native R-tree block is followed by an exact polyline projection.
No sampled-vertex nearest-neighbor approximation is used for the distance.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import json
import numpy as np

from ctfiber.geometry import distances,interpolate
from gaps.sources import Fiber,_blocks,_protected
from gaps.oxmeasure import project
from .registration import reader


def region_ids(db,lo,hi,vertical,*,tips=False):
    query="""SELECT b.fiber_id
        FROM block_bounds r CROSS JOIN blocks b ON r.id=b.id
        CROSS JOIN fibers f ON f.id=b.fiber_id
        WHERE r.min_x<=? AND r.max_x>=? AND r.min_y<=? AND r.max_y>=?
          AND r.min_z<=? AND r.max_z>=? AND f.family=?"""
    if tips:
        query+=" AND (b.first_segment=0 OR b.first_segment+length(b.points)/24=f.point_count)"
    params=[float(v*4.) for j in (2,1,0) for v in (hi[j],lo[j])]
    params.append("V" if vertical else "H")
    return {k for k, in db.execute(query,params)}


class Search:
    def __init__(self,db):
        self.db=db
        # Avoid a repeated full scan if a future release changes the schema.
        plan=list(db.execute("EXPLAIN QUERY PLAN SELECT first_segment,points FROM blocks "
                             "WHERE fiber_id=? ORDER BY first_segment",(1,)))
        if not any("SEARCH" in row[3] for row in plan):
            raise RuntimeError("Expected indexed lookup of AFV blocks by fiber id")
        self.line=lru_cache(1024)(self._line)

    def _line(self,k):
        value=self.db.execute("SELECT family,point_count,annotation FROM fibers WHERE id=?",(int(k),)).fetchone()
        if value is None:
            raise ValueError("Missing referenced fiber")
        family,size,raw=value
        meta=json.loads(raw or "{}")
        if family not in ("H","V") or not isinstance(meta,dict):
            raise ValueError("Invalid AFV metadata")
        pts=_blocks(self.db,int(k),size)[:,::-1]/4.
        return Fiber(str(k),pts,family,_protected(meta,[])),meta

    def near(self,p,r,vertical,*,tips=False):
        q=np.asarray(p,float)
        return region_ids(self.db,q-r,q+r,vertical,tips=tips)

    def crossing(self,marks,r,vertical):
        # Necessarily intersects boxes about both endpoints of this sequence.
        a=self.near(marks[0],r,vertical)
        if a:
            a&=self.near(marks[-1],r,vertical)
        for k in sorted(a):
            yield k,self.line(k)[0].points

    def spans(self,marks,vertical,tolerance=8.):
        """After-the-fact coverage only. The result can never feed a proposal."""
        best=None
        for k,path in self.crossing(marks,tolerance,vertical):
            d,s=project(marks,path)
            peak=float(d.max())
            if (peak<=tolerance and (np.all(np.diff(s)>=-1.) or np.all(np.diff(s)<=1.)) and
                    (best is None or peak<best["peak"])):
                best=dict(id=k,peak=peak)
        return best

    def anchor_baseline(self,anchors,vertical):
        """Use only the two anchors. Preserve the incumbent's original geometry."""
        candidates=[]
        for k,path in self.crossing(anchors,8.,vertical):
            err,s=project(anchors,path)
            if max(err)<=8. and abs(s[0]-s[1])>=8.:
                candidates.append((float(err@err),k,s,err,path))
        if not candidates:
            return None
        _,k,s,d,path=min(candidates,key=lambda v:v[:2])
        if s[0]>s[1]:
            path=path[::-1]
            s=distances(path)[-1]-s
        arc=distances(path)
        p,q=interpolate(path,arc,s)
        segment=np.vstack((p,path[(arc>s[0])&(arc<s[1])],q))
        return dict(id=k,candidates=len(candidates),endpoint_errors=d.tolist(),points=segment.tolist())


@contextmanager
def opened():
    db=reader()
    try:
        db.execute("pragma cache_size=-61440")
        engine=Search(db)
        try:
            yield engine
        finally:
            engine.line.cache_clear()
    finally:
        db.close()
