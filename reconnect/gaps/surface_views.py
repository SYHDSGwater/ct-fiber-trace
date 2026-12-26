"""Render a paired surface study from measured CT, locally in memory.

Each texture samples the appropriate triangle of the original grid
parametrization. Every XY contour intersects that same triangulation.
A fixed CT window is shared by both methods and all depth samples.
"""
from __future__ import annotations

import base64
from io import BytesIO
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from ctfiber.geometry import unit

OFFSETS = tuple(range(-8,9,2))


def faces(valid):
    """Flat vertex indices, fixed upper-left to lower-right diagonal."""
    v = np.asarray(valid,bool)
    i = np.arange(v.size).reshape(v.shape)
    a = i[:-1,:-1].reshape(-1)
    b,d = a+1,a+v.shape[1]
    c = d+1
    t = np.vstack((np.column_stack((a,b,c)),np.column_stack((a,c,d))))
    return t[v.ravel()[t].all(1)]


def cross_section(points,triangles,z):
    """Intersect a horizontal plane with the surface and return XY line segments."""
    x = points.reshape(-1,3)[triangles]
    below = x[...,0]<=z
    use = below.any(1)&~below.all(1)
    p,k = x[use],below[use]
    if not len(p):
        return np.empty((0,2,2),float)
    q = np.roll(p,-1,axis=1)
    valid = k!=np.roll(k,-1,axis=1)
    a,b = p[valid],q[valid]
    t = ((float(z)-a[:,0])/(b[:,0]-a[:,0]))[:,None]
    pairs = (a+t*(b-a))[:,1:][:,::-1].reshape(-1,2,2)
    return pairs[np.linalg.norm(pairs[:,1]-pairs[:,0],axis=-1)>1.e-8]


class Texture:
    """Barycentric interpolation at pixel centers in stored-grid units."""
    def __init__(self,valid,step):
        if type(step) is not int or step<1:
            raise ValueError("Invalid sampling step")
        h,w = valid.shape
        self.shape = ((h-1)*step+1,(w-1)*step+1)
        i,j = np.indices(self.shape,dtype=int)
        base = np.minimum(i//step,h-2)
        left = np.minimum(j//step,w-2)
        a = base*w+left
        x = j/step-left
        y = i/step-base
        tri = np.stack([a,np.where(x>=y,a+1,a+w),a+w+1],axis=-1)
        weight = np.stack([1.-np.maximum(x,y),abs(x-y),np.minimum(x,y)],axis=-1)
        self.mask = np.all(valid.ravel()[tri],axis=-1)
        self.index = tri[self.mask]
        self.weight = weight[self.mask]

    def positions(self,grid):
        return np.einsum("ni,nij->nj",self.weight,grid.reshape(-1,3)[self.index])

    def read(self,vol,where,limits):
        if (where<0.).any() or (where>np.array(vol.shape)-1).any():
            raise ValueError("Texture outside available CT")
        values = map_coordinates(vol,where.T,order=1,mode="nearest",output=np.float32,prefilter=False)
        out = np.zeros(self.shape,np.uint8)
        out[self.mask] = stretch(values,limits)
        return out


def stretch(arr,limits):
    lo,hi = limits
    return np.clip(1.+np.rint((arr.astype(np.float32)-lo)*(254./max(1.,hi-lo))),1,255).astype(np.uint8)


def png(image):
    buffer = BytesIO()
    Image.fromarray(np.ascontiguousarray(image)).save(buffer,format="PNG",compress_level=4)
    return "data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode("ascii")


def envelope(before,after,valid,shape):
    """A bounded local viewport. Refuse missing context or an oversized request."""
    all_points = np.vstack((before[valid],after[valid]))
    if not len(all_points):
        raise ValueError("Cannot inspect an empty prediction")
    low = np.floor(all_points.min(0)).astype(int)
    high = np.ceil(all_points.max(0)).astype(int)
    if (low<0).any() or (high>=np.array(shape)).any():
        raise ValueError("Grid outside the CT")
    dims = high-low+1
    extra = np.maximum([12,24,24],np.ceil((np.array([68,168,168])-dims)/2).astype(int))
    a = np.maximum(0,low-extra)
    b = np.minimum(shape,high+extra+1)
    if np.prod(b-a,dtype=float)>640.**3:
        raise ValueError("Choose a smaller part of this surface for review")
    return a,b


def quantized(x,k=2):
    return x.round(k).tolist()


def render(volume,before,after,axis,valid,core,seed,*,step=4,sections=21,offsets=OFFSETS):
    """Return serializable image and curve data, with no external dependencies."""
    v = np.asarray(valid)
    p,q,n = [np.asarray(x,dtype=float) for x in (before,after,axis)]
    if (v.ndim!=2 or min(v.shape)<2 or max(v.shape)>257 or v.dtype!=np.bool_
            or p.shape!=v.shape+(3,) or q.shape!=p.shape or n.shape!=p.shape
            or core.shape!=v.shape or (core&~v).any() or not 2<=sections<=65 or not 1<=step<=6
            or not offsets or max(abs(x) for x in offsets)>8 or 0 not in offsets):
        raise ValueError("Expected a bounded regular surface")
    tri = faces(v)
    if not len(tri) or any(not np.isfinite(a[v]).all() for a in (p,q,n)):
        raise ValueError("No complete triangles or bad coordinates")
    lo,hi = envelope(p,q,v,volume.shape)
    image = np.asarray(volume[tuple(slice(a,b) for a,b in zip(lo,hi))])
    if image.shape!=tuple(hi-lo) or image.dtype!=np.uint8:
        raise ValueError("Missing local CT")
    raster = Texture(v,step)
    origin = np.asarray(seed,float)
    # One common display window from original on-surface intensities and a
    # coarse sample of the surrounding CT. It never depends on method ranking.
    pts = raster.positions(p)-lo
    ref = map_coordinates(image,pts.T,order=1,prefilter=False)
    vals = np.concatenate((ref.ravel(),image[::7,::7,::7].reshape(-1)))
    limits = np.percentile(vals,[1.,99.])
    if limits[1]<=limits[0]:
        limits = np.array([0.,255.])
    tex = []
    direction = unit(raster.positions(n))
    for mesh in (p,q):
        at = raster.positions(mesh)-lo
        tex.append([png(raster.read(image,at+direction*d,limits)) for d in offsets])
    z0 = int(np.ceil(min(p[v,0].min(),q[v,0].min())))
    z1 = int(np.floor(max(p[v,0].max(),q[v,0].max())))
    seed_z = int(np.rint(origin[0]))
    planes = np.unique(np.r_[np.rint(np.linspace(z0,z1,sections)),seed_z].astype(int))
    xy = []
    for z in planes:
        if not lo[0]<=z<hi[0]:
            continue
        cuts = []
        for mesh in (p,q):
            lines = cross_section(mesh,tri,z)-lo[1:][::-1]+.5
            cuts.append(quantized(lines))
        xy.append(dict(z=int(z),image=png(stretch(image[z-lo[0]],limits)),lines=cuts))
    if not xy:
        raise ValueError("No axial views")
    def relative(a):
        return quantized(np.where(v[...,None],a-lo,0.).reshape(-1,3),3)
    return dict(shape=list(v.shape),step=step,window=quantized(limits),
                bounds=(hi-lo).tolist(),origin=lo.tolist(),seed=origin.tolist(),
                frames=tex,offsets=list(offsets),xy=xy,grid=[relative(p),relative(q)],
                valid=v.ravel().astype(int).tolist(),core=core.ravel().astype(int).tolist())
