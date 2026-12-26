"""Read-only CT sampling for the standalone review page. Distances are array voxels."""
from __future__ import annotations

import base64
import struct
import zlib
import numpy as np
from scipy.ndimage import map_coordinates
from ctfiber.geometry import axes,resample


def grayscale(a):
    """Encode an 8-bit array as an inline lossless PNG, without graphics dependencies."""
    x=np.ascontiguousarray(a,dtype="u1")
    height,width=x.shape
    def chunk(t,data):
        return struct.pack(">I",len(data))+t+data+struct.pack(">I",zlib.crc32(t+data))
    head=struct.pack(">IIBBBBB",width,height,8,0,0,0,0)
    rows=np.pad(x,((0,0),(1,0))).tobytes()
    image=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",head)+chunk(b"IDAT",zlib.compress(rows,6))+chunk(b"IEND",b"")
    return "data:image/png;base64,"+base64.b64encode(image).decode("ascii")


def samples(volume,positions):
    """Sample only a bounded local window. Do not materialize whole Zarr arrays."""
    shape=positions.shape
    x=positions.reshape(-1,3)
    limit=np.array(volume.shape)
    lo=np.clip(np.floor(x.min(0)).astype(int)-1,0,limit-1)
    hi=np.clip(np.ceil(x.max(0)).astype(int)+2,lo+1,limit)
    block=np.asarray(volume[tuple(slice(i,j) for i,j in zip(lo,hi))])
    return map_coordinates(block,(x-lo).T,order=1,mode="constant",cval=np.nan,
                           output=np.float32).reshape(shape[:-1])


def display(values,limits):
    lo,hi=limits
    pixels=(values-lo)*255./max(hi-lo,1.e-6)
    return grayscale(np.clip(np.nan_to_num(pixels),0.,255.).astype("u1"))


def atlas(image,line,overlays,radius=21,nframes=21):
    """Two longitudinal ribbons plus a sweep of chord-normal cross sections.

    For each longitudinal sample the slice follows the candidate at that
    sample in the omitted dimension. The plotted lines are projections.
    """
    p,q=line[[0,-1]]
    d=np.linalg.norm(q-p)
    if not np.isfinite(d) or d<1. or d>384.01:
        raise ValueError("Out-of-range visualization")
    basis=axes(q-p)
    curves={"line":np.asarray(line),**overlays}
    local={name:(np.asarray(pts)-p)@basis.T for name,pts in curves.items()}
    path=local["line"]
    length=len(path)
    buffer=min(18.,d*.28)
    low,high=-buffer,d+buffer
    radius=float(np.clip(max(radius,np.abs(path[:,1:]).max()+6),12.,54.))
    cols=max(151,int(round((high-low)*1.65))+1)
    rows=int(np.ceil(2*radius*1.65)) | 1
    along=np.linspace(low,high,cols)
    across=np.linspace(-radius,radius,rows)
    # Use the earliest arrival at each axial location on a folded guide.
    ix=np.flatnonzero(np.r_[True,np.diff(np.maximum.accumulate(path[:,0]))>1e-7])
    def lift(v):
        return p+v@basis
    strips=[]
    for k in (1,2):
        f=np.empty((rows,cols,3))
        f[...,0]=along
        f[...,k]=across[:,None]
        f[...,3-k]=np.interp(along,path[ix,0],path[ix,3-k])
        strips.append(samples(image,lift(f)))
    r=57
    cut=np.linspace(-radius,radius,r)
    depth=np.linspace(0,d,nframes)
    f=np.stack(np.meshgrid(depth,cut,cut,indexing="ij"),-1)[...,[0,2,1]]
    cross=samples(image,lift(f))
    all_values=np.concatenate([a.ravel() for a in (*strips,cross)])
    good=all_values[np.isfinite(all_values)]
    lim=np.percentile(good,[1.,99.]) if good.size else [0.,255.]
    return dict(span=float(d),radius=radius,limits=list(map(float,lim)),start=float(low),end=float(high),
            strips=[display(x,lim) for x in strips],
            tiles=display(cross.reshape(nframes*r,r),lim),count=nframes,edge=r,
            traces={k:np.round(v,4).tolist() for k,v in local.items()},
            clipped=bool(good.size<len(all_values)),origin=p.tolist(),basis=basis.tolist())
