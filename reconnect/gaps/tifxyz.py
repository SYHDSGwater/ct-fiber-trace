"""Import and export stored tifxyz grids with explicit coordinate units.

All internal coordinates are ZYX at the chosen CT level. On disk, XYZ
images contain float32 coordinates, with -1 at every missing vertex.
Nothing here modifies an existing segmentation.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import re
import uuid

import numpy as np


@dataclass
class Surface:
    points: np.ndarray
    valid: np.ndarray
    spacing: float
    name: str
    metadata: dict


def multiplier(level):
    if type(level) is not int or not 0<=level<=8:
        raise ValueError("Expected a CT level from zero to eight")
    return float(2**level)


def load(folder,*,level=0):
    """Read a grid. Level is the downsampling exponent from stored coordinates to CT."""
    import tifffile
    factor = multiplier(level)
    base = Path(folder)
    meta = json.loads((base/"meta.json").read_bytes())
    scale = np.asarray(meta["scale"],float)
    if (meta.get("format","tifxyz")!="tifxyz" or scale.shape!=(2,)
            or not np.isfinite(scale).all() or (scale<=0.).any()
            or not np.isclose(scale[0],scale[1],rtol=1.e-6,atol=0.)):
        raise ValueError("Need equal row and column sampling in a tifxyz surface")
    xyz = np.stack([tifffile.imread(base/(k+".tif")) for k in "xyz"],axis=-1)
    if xyz.ndim!=3 or xyz.shape[-1]!=3 or xyz.dtype.kind!="f":
        raise ValueError("Expected three 2-D floating-point images")
    valid = np.isfinite(xyz).all(-1)&(xyz>=0.).all(-1)
    mask = base/"mask.tif"
    if mask.is_file():
        v = tifffile.imread(mask)
        if v.shape!=valid.shape:
            raise ValueError("Expected a stored-grid mask")
        valid &= v>0
    p = xyz[...,::-1].astype(float)/factor
    p[~valid] = -1.
    return Surface(p,valid,1./(factor*scale[0]),str(meta.get("uuid",base.name)),meta)


def store(folder,points,valid,spacing,*,level=0,volume=None,name=None):
    """Write a new unreviewed surface. Multiply coordinates and spacing by 2**level."""
    import tifffile
    factor = multiplier(level)
    path = Path(folder)
    if path.exists():
        raise FileExistsError(path)
    p,v = np.asarray(points,float),np.asarray(valid)
    if (p.ndim!=3 or p.shape[2]!=3 or p.shape[:2]!=v.shape or v.dtype!=np.bool_
            or not v.any() or not np.isfinite(p[v]).all() or np.any(p[v]<0.)
            or not np.isfinite(spacing) or spacing<=0.):
        raise ValueError("Invalid tifxyz support or positions")
    if volume is not None and (not isinstance(volume,str) or not 0<len(volume)<512):
        raise ValueError("Expected a volume UUID")
    ident = name or str(uuid.uuid4())
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}",ident) or ident in (".",".."):
        raise ValueError("Unexpected surface name")
    xyz = np.full_like(p,-1.,dtype=np.float32)
    xyz[v] = (p[v,::-1]*factor).astype(np.float32)
    if not np.isfinite(xyz).all():
        raise ValueError("Coordinates are too large")
    scale = 1./(float(spacing)*factor)
    metadata = dict(type="seg",format="tifxyz",uuid=ident,name=ident,scale=[scale,scale],
                    bbox=[xyz[v].min(0).tolist(),xyz[v].max(0).tolist()],
                    ct_fiber_trace=dict(status="unreviewed",ct_to_stored=factor))
    if volume is not None:
        metadata["ct_fiber_trace"]["volume"] = volume
    path.mkdir(parents=True)
    for k,image in zip(("x","y","z","mask"),(*np.moveaxis(xyz,-1,0),v.astype(np.uint8)*255),strict=True):
        with (path/(k+".tif")).open("xb") as f:
            tifffile.imwrite(f,np.ascontiguousarray(image),photometric="minisblack",
                             metadata=None,compression=None)
    with (path/"meta.json").open("x",encoding="utf8") as file:
        json.dump(metadata,file,indent=2,allow_nan=False)
        file.write("\n")
    copy = load(path,level=level)
    if (not np.array_equal(copy.valid,v) or
            not np.array_equal(copy.points[v],xyz[v,::-1].astype(float)/factor)
            or not np.isclose(copy.spacing,spacing)):
        raise ValueError("Inconsistent tifxyz round trip")
    return metadata
