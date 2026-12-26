"""Inspect deliberately difficult CT regions in the generated sheet pair.

A weak signal or a crossing of a dark area is a reason to inspect the
region. This tool keeps the stored grids and the fitting scores unchanged.
"""
from __future__ import annotations

from argparse import ArgumentParser
from html import escape
import json
from pathlib import Path

import numpy as np

from gaps import leaf_frames,leaf_geometry,leaf_support,surface_views as vis
from . import ox_data,ox_leaf,ox_positions,ox_volume

SIZE = 176
LEVELS = (16.,196.)


def path_data(edges):
    lines = np.asarray(edges,dtype=float).reshape(-1,4)
    if not np.isfinite(lines).all():
        raise ValueError("Invalid CT cross section")
    return "".join(f"M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}"for x,y,u,v in lines)


def frame(image,title,paths=(),markers=()):
    if image.ndim!=2 or image.dtype!=np.uint8:
        raise ValueError("Need a byte image")
    h,w = image.shape
    items = [f'<figure><figcaption>{escape(title)}</figcaption><div class="panel">',
             f'<img src="{vis.png(image)}" alt="{escape(title)}">',
             f'<svg viewBox="0 0 {w} {h}" aria-hidden="true">']
    for css,edges in paths:
        items.append(f'<path class="{css}" d="{path_data(edges)}"/>')
    for css,(x,y) in markers:
        items.append(f'<circle class="{css}" cx="{x:.2f}" cy="{y:.2f}" r="6"/>')
    return "".join(items)+"</svg></div></figure>"


def strip(sheet,volume,at):
    """Shift a crop inwards near the boundary while leaving the marker on its vertex."""
    i,j = at
    h,w = sheet.domain.shape
    a,b = min(48,h),min(64,w)
    top,left = max(0,min(i-a//2,h-a)),max(0,min(j-b//2,w-b))
    cut = np.s_[top:top+a,left:left+b]
    tex = leaf_frames.raster((a,b),4)
    xy = ((j-left)*4+.5,(i-top)*4+.5)
    panels = []
    for xyz,title,k in ((sheet.before,"Initial surface","a"),(sheet.after,"Adjusted surface","b")):
        vals = volume.sample(tex.positions(xyz[cut])).reshape(tex.shape)
        panels.append(frame(vis.stretch(vals,LEVELS),title,markers=[(k,xy)]))
    return "".join(panels)


def axial(sheet,volume,at,cuts):
    orig,after = sheet.before[at],sheet.after[at]
    center = int(np.rint(orig[0]))
    origin = np.clip(np.rint(orig[1:]).astype(int)-SIZE//2,0,np.asarray(volume.shape[1:])-SIZE)
    if center-4<0 or center+4>=volume.shape[0] or (origin<0).any():
        raise ValueError("Unsupported axial extent")
    panels = []
    for z in (center-4,center,center+4):
        values = volume.box(np.r_[z,origin],np.r_[z,origin+SIZE-1])[0]
        segments = [(k,cut.lines(z,origin,SIZE))for k,cut in zip("ab",cuts)]
        markers = [(k,(p[1:]-origin)[::-1]+.5) for k,p in zip("ab",(orig,after))]
        panels.append(frame(vis.stretch(values,LEVELS),f"CT slice {z}",segments,markers))
    return "".join(panels)


def site(sheet,volume,profile,title,at,cuts,number):
    row,col = at
    angle = sheet.domain.spiral(row,col)[1]
    dist = np.linalg.norm(sheet.after[at].astype(float)-sheet.before[at])
    values = profile[at]
    stops = "".join(f'<li class="{"weak" if v<leaf_support.THRESHOLD else "solid"}">'
                    f'<span style="height:{min(100.,100.*v/196.):.2f}%"></span>'
                    f'<b>{v:.0f}</b></li>' for v in values)
    return (f'<article id="case-{number}"><header><div><small>CHECK {number:02d}</small>'
            f'<h2>{escape(title)}</h2></div><p>Turn {angle:.3f} · Grid {row}, {col} · '
            f'Movement {dist:.1f} voxels</p></header>'
            f'<div class="row-three textures">{strip(sheet,volume,at)}'
            '<aside><h3>CT mean along the displacement</h3>'
            f'<ol>{stops}</ol><div class="ends"><span>A</span><span>B</span></div>'
            '<p>Each bar is a local 3³ mean. Coral marks samples below 48 on the byte scale.</p>'
            f'</aside></div><div class="row-three axial">{axial(sheet,volume,at,cuts)}</div>'
            '<a href="#top">Return to overview ↑</a></article>')


def page(sheet,volume,profile,caption):
    summary,sites = leaf_support.summarize(profile,np.linalg.norm(sheet.before-sheet.after,axis=-1))
    cuts = (leaf_frames.Cuts(sheet.before),leaf_frames.Cuts(sheet.after))
    groups = "".join(site(sheet,volume,profile,k,at,cuts,j)
                     for j,(k,at)in enumerate(sites,1))
    menu = "".join(f'<a href="#case-{j}">{escape(k)}</a>'for j,(k,_)in enumerate(sites,1))
    fields = (("Weak before","before"),("Weak after","after"),("Became weak","became_dark"),
              ("Became brighter","became_bright"),("Interior dip","interior_dip"))
    metrics = "".join(f'<div><span>{label}</span><strong>{summary[key]:,}</strong>'
                      f'<small>{summary[key]/summary["vertices"]:.3%}</small></div>'for label,key in fields)
    text = Path(__file__).with_name("ox_inspect.html").read_text(encoding="utf8")
    for key,val in (("HEAD",escape(caption)),("COUNT",f'{summary["vertices"]:,}'),
                    ("METRICS",metrics),("MENU",menu),("CARDS",groups)):
        text = text.replace("%%"+key+"%%",val)
    return text,summary


def run(sheet,cache,dest,*,fetch=False,keep=192):
    if dest.exists():
        raise FileExistsError(dest)
    loaded,meta = leaf_geometry.Sheet.load(sheet)
    if meta["source"]!="ox-fr20":
        raise ValueError("This review expects an FR20 mesh")
    volume = ox_volume.CT(cache,fetch=fetch,keep=keep)
    def report(i,h):
        if i%90==0 or i==h:
            print("Measured rows",i,h,flush=True)
    raw = leaf_support.measure(loaded,volume,report)
    caption = f'Oxford FR20 · {meta["seed"].upper()} · {meta["profile"]}'
    html,summary = page(loaded,volume,raw,caption)
    dest.mkdir(parents=True)
    ox_data.store(dest/"warnings.html",html.encode("utf8"))
    ox_leaf.record(dest/"summary.json",summary)
    ox_leaf.record(dest/"provenance.json",dict(source=ox_positions.hash_file(sheet),tiles=volume.proof()))
    print("CT support",json.dumps(summary,allow_nan=False),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("sheet","cache","dest"):
        p.add_argument(k,type=Path)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--keep",type=int,default=192)
    run(**vars(p.parse_args()))
