"""Resample CT around a candidate connection in a moving normal frame.

A forecast is used as a spatial guide to the image, not as a hard constraint
on the middle of the output. Only the two observed endpoints remain fixed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.special import expit, logsumexp, softmax

from ctfiber.geometry import distances, interpolate, unit, resample, axes

SIZE = 24
PLANES = 40
MARGIN = 4
DEPTH = PLANES + 2*MARGIN
PITCH = 1.15
GRID = np.arange(SIZE,dtype=np.float32) - (SIZE-1) / 2
PATCH = np.stack(np.meshgrid(GRID, GRID, indexing="ij"), -1).reshape(-1, 2)
OUTPUT = slice(MARGIN, MARGIN+PLANES)


@dataclass
class Chart:
    center: np.ndarray
    axes: np.ndarray


def smooth_guide(guide, sigma):
    """Odd-reflect at anchors before smoothing. Preserve both end positions."""
    q = np.asarray(guide, float)
    if q.ndim != 2 or q.shape[1] != 3 or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("Expected a finite 3D guide")
    span = distances(q)[-1]
    if not 2 <= span <= 760 or not 0 <= sigma <= 64:
        raise ValueError("Guide length or smoothing out of range")
    n = max(41, int(round(span/2))+1)
    base = resample(q,n)
    if sigma > 0:
        std = sigma*(n-1)/span
        size = max(2,int(np.ceil(4*std))+1)
        extended = np.pad(base,((size,size),(0,0)),mode="reflect",reflect_type="odd")
        base = gaussian_filter1d(extended, std, axis=0)[size:size+n].copy()
    base[[0,-1]]=q[[0,-1]]
    return base


def chart(guide, sigma=6.):
    """Use a parallel transported frame with explicit reversal augmentation."""
    q = resample(smooth_guide(guide,sigma),PLANES)
    z = np.pad(q, ((MARGIN, MARGIN), (0,0)), mode="reflect", reflect_type="odd")
    h = unit(np.gradient(z,axis=0))
    if (np.linalg.norm(h,axis=1)<.999).any():
        raise ValueError("Singular chart")
    first = axes(h[0])[1:]
    # Rotation taking each unit tangent to the next on the shortest arc.
    a,b = h[:-1],h[1:]
    cos = (a*b).sum(1)
    if (cos < -.94).any():
        raise ValueError("Singular chart")
    v = np.cross(a,b)
    K = np.cross(v[:,None,:],np.eye(3)).transpose(0,2,1)
    R = np.eye(3)+K+(K@K)/(1.+cos[:,None,None])
    basis = [first]
    for r in R:
        basis.append(basis[-1] @ r.T)
    return Chart(z,np.stack(basis))


def orient(c, angle=0., mirror=False, backwards=False, zoom=1.):
    cs, sn = np.cos(angle), np.sin(angle)
    rot = np.array([[cs,sn],[-sn,cs]])
    if mirror:
        rot[0]*=-1
    basis = (rot @ c.axes) * (PITCH*zoom)
    if backwards:
        return Chart(c.center[::-1],basis[::-1])
    return Chart(c.center,basis)


def sample(volume,c):
    basis = c.axes.astype(np.float32)
    xyz = (PATCH @ basis) + c.center[:,None].astype(np.float32)
    if isinstance(volume,np.ndarray):
        block = volume
    else:
        dims = np.array(volume.shape)
        lo = np.clip(np.floor(xyz.min((0,1))).astype(int)-1,0,dims-1)
        hi = np.clip(np.ceil(xyz.max((0,1))).astype(int)+2,lo+1,dims)
        block = np.asarray(volume[tuple(slice(a,b) for a,b in zip(lo,hi))])
        xyz -= lo.astype(np.float32)
    ct = map_coordinates(block, np.moveaxis(xyz,-1,0), order=1, mode="nearest",
                         output=np.float32).reshape(DEPTH,SIZE,SIZE)
    if not np.isfinite(ct).all():
        raise ValueError("Invalid CT")
    sd = ct.std()
    if sd <= 1.e-5:
        raise ValueError("No CT contrast in the guide")
    ct -= ct.mean()
    ct /= sd
    return np.clip(ct,-3.,3.,out=ct)


def targets(c, path):
    """Intersect an ordered training line with planes near its arc fractions."""
    q = c.center[OUTPUT]
    h = unit(np.gradient(c.center,axis=0))[OUTPUT]
    # A densified path keeps the arc-fraction choice fair when vertices cluster.
    samples = resample(path,157)
    rel = samples[None]-q[:,None]
    d = np.einsum("ijk,ik->ij",rel,h)
    bracket = (d[:,:-1]<=0)&(d[:,1:]>=0)
    offset = np.abs(np.arange(156)[None]+.5 - np.arange(PLANES)[:,None]*4)
    row = np.arange(PLANES)
    lo = np.argmin(np.where(bracket,offset,np.inf),axis=1)
    frac = np.clip(-d[row,lo]/np.maximum(d[row,lo+1]-d[row,lo],1.e-9),0.,1.)
    delta = rel[row,lo]+frac[:,None]*(samples[lo+1]-samples[lo])
    # Ignore planes for which even the nearest intersection is far out of order.
    valid = bracket.any(1) & (offset[row,lo] < 36)
    delta[~valid] = 0.
    valid[[0,-1]] = True
    delta[[0,-1]] = 0.
    mat = c.axes[OUTPUT]
    label = np.einsum("ijk,ik->ij",mat,delta)/(mat[:,0]**2).sum(1)[:,None]
    return label.astype(np.float32), valid


VIEWS = ((0.,False,False),(np.pi/4,True,True),
         (-np.pi/2,True,False),(np.pi*.75,False,True))


@dataclass
class Refined:
    points: np.ndarray
    variation: np.ndarray
    spread: np.ndarray
    lost: np.ndarray
    offset: np.ndarray


def infer(volume, guide, model, views=4, temperature=.8, sigma=6.):
    """Integrate the observed CT evidence over rotations and both directions."""
    if views not in (1,2,4):
        raise ValueError("Expected 1, 2 or 4 views")
    backwards = tuple(guide[0])>tuple(guide[-1])
    c = chart(guide[::-1] if backwards else guide,sigma)
    orientations = [orient(c,*r) for r in VIEWS[:views]]
    logits = model(np.stack([sample(volume,m) for m in orientations]))
    return decode(c, orientations, backwards, volume.shape, logits, model.plane, temperature)


def decode(c, orientations, backwards, shape, logits, plane, temperature=.8):
    """Convert patch logits into an endpoint-constrained path and disagreement signals."""
    views=len(orientations)
    if not np.isfinite(logits).all() or not 0.05 <= temperature <= 4.:
        raise ValueError("Invalid correction output or temperature")
    prob = softmax(logits/temperature,axis=-1)
    confidence = expit(-logsumexp(logits,axis=-1))
    mean = prob @ plane
    var = (prob @ (plane**2).sum(-1) - (mean**2).sum(-1))
    displacement = np.einsum("bdi,bdij->bdj",mean,np.stack([a.axes[OUTPUT] for a in orientations]))
    for i,(_,_,rev) in enumerate(VIEWS[:views]):
        if rev:
            var[i] = var[i,::-1].copy()
            displacement[i] = displacement[i,::-1].copy()
            confidence[i] = confidence[i,::-1].copy()
    change = displacement.mean(0)
    deviation = np.sqrt(displacement.var(0).sum(1))
    sigma_est = np.sqrt(np.maximum(var,0.)).mean(0)*PITCH
    pos = np.clip(c.center[OUTPUT] + change,0,np.array(shape)-1.)
    pos[[0,-1]] = c.center[OUTPUT][[0,-1]]
    results = [pos,deviation,sigma_est,confidence.mean(0),np.linalg.norm(change,axis=1)]
    if backwards:
        results=[q[::-1].copy() for q in results]
    return Refined(*results)
