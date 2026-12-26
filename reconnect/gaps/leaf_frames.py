"""Synchronized textures and exact mesh cuts for a continuous winding."""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import surface_views as sv
from .leaf_geometry import properties


def regular(h,w,tile):
    """Tile the quads without overlap, including shared vertices in both tiles."""
    for i in range(0,h-1,tile[0]):
        for j in range(0,w-1,tile[1]):
            yield slice(i,min(h,i+tile[0]+1)),slice(j,min(w,j+tile[1]+1))


@lru_cache(maxsize=20)
def raster(shape,step):
    return sv.Texture(np.ones(shape,bool),step)


def overview(grid,volume,scale=2,tile=(24,48)):
    """Sample at full resolution by tiled barycentric interpolation."""
    h,w = grid.shape[:2]
    out = np.empty(((h-1)*scale+1,(w-1)*scale+1),np.float32)
    for a,b in regular(h,w,tile):
        section = grid[a,b]
        r = raster(section.shape[:2],scale)
        c,d = r.shape
        i,j = a.start*scale,b.start*scale
        out[i:i+c,j:j+d] = volume.sample(r.positions(section)).reshape(c,d)
    if not np.isfinite(out).all():
        raise ValueError("Unavailable CT intensity")
    return out


class Cuts:
    """Cull tiles in 3D, then intersect every remaining triangle with the XY plane."""
    def __init__(self,grid,tile=(16,16)):
        self.grid = grid
        self.tiles = list(regular(*grid.shape[:2],tile))
        h,w = grid.shape[:2]
        self.offset = np.arange(h*w).reshape(h,w)
        self.lo = np.array([grid[k].min((0,1)) for k in self.tiles])
        self.hi = np.array([grid[k].max((0,1)) for k in self.tiles])

    def lines(self,z,origin,width):
        origin = np.asarray(origin)
        lo = np.r_[z,origin-.5]
        hi = np.r_[z,origin+width-.5]
        inside = (self.lo<=hi).all(1)&(self.hi>=lo).all(1)
        faces = []
        for t in np.flatnonzero(inside):
            oid = self.offset[self.tiles[t]]
            faces.append(oid.ravel()[face_index(oid.shape)])
        if not faces:
            return np.empty((0,2,2),float)
        cuts = sv.cross_section(self.grid,np.concatenate(faces),z)
        lines = cuts-origin[::-1]+.5
        use = (lines.max(1)>=0.).all(1)&(lines.min(1)<=width).all(1)
        return lines[use]


@lru_cache(maxsize=16)
def face_index(shape):
    return sv.faces(np.ones(shape,bool))


def shade(turns):
    """Negative is blue, positive is orange. Saturate at half a turn."""
    knots = [-.5,-.25,0.,.25,.5]
    rgb = [[85,185,255],[57,113,178],[23,34,47],[177,84,48],[255,188,89]]
    return np.stack([np.interp(turns,knots,v) for v in np.asarray(rgb).T],-1).round().astype(np.uint8)


def norm(v):
    length = np.linalg.norm(v,axis=-1,keepdims=True)
    if not np.isfinite(length).all() or length.min()<1.e-8:
        raise ValueError("Cannot compute texture offset on a collapsed normal")
    return v/length


def stencil(sheet,rows,cols,half):
    h,w = sheet.domain.shape
    a,b = half
    if not (type(rows) is type(cols) is int and 1<=rows<=h-2*a and 1<=cols<=w-2*b
            and 3<=a<=80 and 3<=b<=100 and rows*cols<=240):
        raise ValueError("Bad sample layout")
    def sites(n,trials,k):
        if trials==1:
            return np.array([n//2])
        return np.rint(np.linspace(k,n-1-k,trials)).astype(int)
    return [(int(i),int(j)) for i in sites(h,rows,a) for j in sites(w,cols,b)]


def close_up(sheet,volume,i,j,half,cuts,limits,*,width=256,scale=4,depth=(-3,0,3),
             planes=(-8,-4,0,4,8)):
    """Common baseline normals. Section coordinates use pixel centers at k+0.5."""
    a,b = half
    s = np.s_[i-a:i+a+1,j-b:j+b+1]
    p,q = sheet.before[s],sheet.after[s]
    r = raster(p.shape[:2],scale)
    u,v = np.gradient(p.astype(float),axis=(0,1))
    n = norm(r.positions(norm(np.cross(u,v))))
    def image(pts,shape):
        return sv.png(sv.stretch(volume.sample(pts).reshape(shape),limits))
    frames = []
    for grid in (p,q):
        loc = r.positions(grid)
        frames.append([image(loc+d*n,r.shape) for d in depth])
    start,finish = p[a,b],q[a,b]
    z0 = int(round(float(start[0])))
    if min(volume.shape[1:])<width or z0+min(planes)<0 or z0+max(planes)>=volume.shape[0]:
        raise ValueError("The CT ends inside this inspection window")
    origin = np.clip(np.rint(start[1:]).astype(int)-width//2,0,np.asarray(volume.shape[1:])-width)
    base = np.indices((width,width)).reshape(2,-1).T+origin
    slices = []
    for z in [z0+k for k in planes]:
        pts = np.column_stack([np.full(len(base),z),base])
        lines = [sv.quantized(c.lines(z,origin,width),3) for c in cuts]
        slices.append(dict(z=z,image=image(pts,(width,width)),lines=lines))
    projected = (np.stack([start,finish])[:,1:]-origin)[:,::-1]+.5
    return dict(index=[i,j],turn=sheet.domain.spiral(i,j)[1],
                centers=sv.quantized(np.stack([start,finish]).astype(float),4),shifts=float(sheet.turns[i,j]),
                displacement=float(np.linalg.norm(finish-start)),peak=float(abs(sheet.turns[s]).max()),
                projected=sv.quantized(projected,3),origin=origin.tolist(),xy=slices,frames=frames)


def compose(sheet,volume,title,*,rows=7,cols=15,half=(24,32),width=256,
            step=2,scale=4,depth=(-3,0,3),planes=(-8,-4,0,4,8),report=None):
    info = properties(sheet)
    samples = stencil(sheet,rows,cols,half)
    if not (64<=width<=480 and 1<=step<=4 and 1<=scale<=6 and 0 in depth and 0 in planes
            and all(type(k) is int and abs(k)<=32 for k in (*depth,*planes))):
        raise ValueError("Invalid review size or offset")
    if report:
        report("Overview",info["vertices"])
    a = overview(sheet.before,volume,step)
    b = overview(sheet.after,volume,step)
    limits = np.percentile(a,[.25,99.75])
    if limits[1]-limits[0]<8.:
        limits = np.array([0.,255.])
    maps = [sv.png(sv.stretch(image,limits)) for image in (a,b)]
    maps.append(sv.png(shade(sheet.turns)))
    cuts = [Cuts(grid) for grid in (sheet.before,sheet.after)]
    sites = []
    for i,j in samples:
        sites.append(close_up(sheet,volume,i,j,half,cuts,limits,width=width,scale=scale,
                              depth=depth,planes=planes))
        if report and (len(sites)%10==0 or len(sites)==len(samples)):
            report("Views",len(sites),len(samples))
    return dict(summary=info,title=title,sites=sites,maps=maps,width=width,
                shape=sheet.domain.shape,layout=[rows,cols],half=half,
                scale=scale,depth=depth,planes=planes,limits=sv.quantized(limits),
                range=[sheet.domain.spiral(0,0)[1],sheet.domain.spiral(0,sheet.domain.columns-1)[1]])


def page(payload):
    template = Path(__file__).with_name("leaf_view.html").read_text(encoding="utf8")
    if template.count("__DATA__")!=1:
        raise ValueError("Expected the review template")
    raw = json.dumps(payload,separators=(",",":"),allow_nan=False,ensure_ascii=True)
    return template.replace("__DATA__",raw.replace("<",r"\u003c").replace(">",r"\u003e"))
