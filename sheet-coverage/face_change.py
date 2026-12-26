"""Find steep changes of face normals and pre-existing intersections.

Flagged cells are for inspection. An angle of 90 degrees between two
normals is not in itself proof that the surface folded over.
"""
from __future__ import annotations

from argparse import ArgumentParser
from html import escape
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from gaps import leaf_geometry, leaf_frames, leaf_contacts
from delivery import ox_inspect, ox_volume, ox_leaf, ox_positions


def vectors(v):
    x=np.asarray(v,dtype=np.float64)
    d=x[:-1,:-1]
    p=x[1:,1:]-d
    return np.stack([np.cross(x[:-1,1:]-d,p),np.cross(p,x[1:,:-1]-d)])


def cosine(a,b):
    if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3:
        raise ValueError("Inconsistent grids")
    n,m=vectors(a),vectors(b)
    length=np.linalg.norm(n,axis=-1)*np.linalg.norm(m,axis=-1)
    if np.any(length<=1.e-14) or not np.isfinite(length).all():
        raise ArithmeticError("Inspect degenerate faces separately")
    return np.clip(np.sum(n*m,axis=-1)/length,-1.,1.)


def face_position(index,shape):
    h,w=(n-1 for n in shape)
    if not 0<=index<2*h*w:
        raise IndexError(index)
    k,cell=divmod(int(index),h*w)
    i,j=divmod(cell,w)
    return k,i,j


def locate(sheet):
    a,b=sheet.check().before,sheet.after
    shape=sheet.turns.shape
    dot=cosine(a,b)
    x,y=[leaf_contacts.inspect(v,sheet.domain.step)for v in (a,b)]
    flags=(dot<=0.).any(axis=0)
    entries=[]
    masks=np.zeros_like(flags)
    for state,group in (("inherited",x.cross&y.cross),("added",y.cross-x.cross),("removed",x.cross-y.cross)):
        for f,g in sorted(group):
            first=face_position(f,shape)
            second=face_position(g,shape)
            masks[first[1:]]=masks[second[1:]]=True
            entries.append(dict(kind=state,a=list(first),b=list(second)))
    cut,n=label(flags|masks,np.ones((3,3),int))
    spots=[]
    for group in range(1,n+1):
        ix=np.argwhere(cut==group)
        i,j=ix.min(axis=0).tolist()
        h,w=ix.max(axis=0).tolist()
        r=cut==group
        hit=bool(np.any(masks&r))
        steep=bool(np.any(flags&r))
        sel=np.where(r[None,:,:],dot,np.inf)
        k,row,col=np.unravel_index(int(np.argmin(sel)),dot.shape)
        if hit and not steep:row,col=map(int,np.argwhere(masks&r)[0])
        title="Intersection" if hit else "Normal change"
        if hit and steep:title="Intersection and normal change"
        spots.append(dict(title=title,anchor=[int(row),int(col)],box=[i,j,h+1,w+1],
                          normal_flags=int(((dot<=0.)&r[None]).sum()),
                          angle=float(np.degrees(np.arccos(sel.min())))))
    return dict(groups=spots,pairs=entries,opposed=int((dot<=0.).sum()),
                max_angle=float(np.degrees(np.arccos(dot.min()))),
                inherited=len(x.cross&y.cross),new=len(y.cross-x.cross),removed=len(x.cross-y.cross))


def inspect(src,dest,*,ct=None,fetch=False):
    if dest.exists():
        raise FileExistsError(dest)
    if fetch and ct is None:
        raise ValueError("Supply a CT cache")
    sheet,meta=leaf_geometry.Sheet.load(src)
    if meta.get("source")!="ox-fr20" or meta.get("profile")!="inner-band":
        raise ValueError("Expected PHerc0332 FR20 Band grids")
    info=locate(sheet)
    info["source"]=ox_positions.hash_file(src)
    dest.mkdir(parents=True)
    ox_leaf.record(dest/"locations.json",info)
    print("Geometry", {k:v for k,v in info.items()if k not in ("pairs","groups","source")},flush=True)
    print("Neighborhoods",len(info["groups"]),flush=True)
    if ct is None:return info
    volume=ox_volume.CT(ct,fetch=fetch,keep=96)
    cuts=(leaf_frames.Cuts(sheet.before),leaf_frames.Cuts(sheet.after))
    cards=[]
    for j,item in enumerate(info["groups"],1):
        row,col=at=tuple(item["anchor"])
        cards.append(f'<article><small>Group {j} / grid cell {row}, {col}</small>'
                     f'<h2>{escape(item["title"])} · {item["normal_flags"]} flagged normals</h2>'
                     f'<div class="row-three">{ox_inspect.strip(sheet,volume,at)}</div>'
                     f'<div class="row-three axial">{ox_inspect.axial(sheet,volume,at,cuts)}</div></article>')
    source=Path(ox_inspect.__file__).with_name("ox_inspect.html").read_text("utf8")
    prefix=source.split('<main id="top">',1)[0]
    tools='<div class="tools">'+source.split('<div class="tools">',1)[1].split('</div>',1)[0]+'</div>'
    intro=('<main id="top"><small>CT FIBER TRACE / LOCAL REVIEW</small>'
           '<h1>Check flagged triangles</h1>'
           '<p>Each group contains adjacent grid cells with an intersection or a change in face normal of at least 90 degrees. '
           'The ring marks a corner of one flagged cell. Each row of three slices shares the same XY window. '
           'The two surfaces may intersect a plane away from the marked point.</p>'
           '<p>Keep these images private. Review the full list in locations.json before using either surface.</p>')
    out=prefix+intro+tools+("".join(cards) if cards else "<p>No flagged cells.</p>")+"</main></html>"
    if "%%"in out:raise ValueError("Incomplete page")
    ox_leaf.put(dest/"triangles.html",out.encode("utf8"))
    ox_leaf.record(dest/"source.json",volume.proof())
    return info


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--ct",type=Path)
    p.add_argument("--fetch",action="store_true")
    inspect(**vars(p.parse_args()))
