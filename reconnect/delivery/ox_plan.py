"""Choose CT box origins from a fitted cylinder, without any target traces."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from gaps.radial_chart import Cylinder
from . import ox_data,ox_model

STRIDE = 112
SIDE = 192
SHAPE = (8398,3941,3941)


def select(points,step=STRIDE,shape=SHAPE):
    positions = np.asarray(points,dtype=np.float64)
    if positions.ndim!=2 or positions.shape[1]!=3 or not np.isfinite(positions).all():
        raise ValueError("Expected physical probes in scan ZYX")
    origins = np.floor((positions-SIDE/2)/step+.5).astype(np.int64)*step
    valid = ((origins>=0)&(origins+SIDE<=np.array(shape))).all(1)
    if not valid.all():
        raise ValueError("Selected boxes run off the scan")
    return np.unique(origins,axis=0)


def request(grid,base,dr,seed="s1"):
    import torch
    probes = np.meshgrid(*[np.arange(0,n,4) for n in grid.shape],indexing="ij")
    ids = np.ravel_multi_index(tuple(probes),grid.shape).ravel()
    coordinates = torch.from_numpy(grid.at(ids,float(dr)))
    with torch.inference_mode():
        xyz = torch.cat([base.inv(batch).cpu() for batch in coordinates.split(16384)]).numpy()
    chosen = select(xyz)
    return dict(chart=asdict(grid),source=ox_model.STATE[seed],stride=STRIDE,side=SIDE,
                shape=list(SHAPE),probes=len(ids),origins=chosen.tolist())


def write(path,doc):
    data = json.dumps(doc,separators=(",",":"),sort_keys=True,allow_nan=False).encode("ascii")
    ox_data.store(Path(path),data)
    return sha256(data).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    r = json.loads(raw)
    grid = Cylinder(**r["chart"])
    if (r["source"]!=ox_model.STATE["s1"] or r["stride"]!=STRIDE or r["side"]!=SIDE
            or tuple(r["shape"])!=SHAPE or r["probes"]!=int(np.prod([(n+3)//4 for n in grid.shape]))):
        raise ValueError("Different chart sampling plan")
    a = np.asarray(r["origins"])
    if (a.ndim!=2 or a.shape[1]!=3 or not 0<len(a)<=25000 or a.dtype.kind not in "iu"
            or (a<0).any() or (a+SIDE>np.array(SHAPE)).any() or (a%STRIDE).any()
            or not np.array_equal(a,np.unique(a,axis=0))):
        raise ValueError("Unexpected CT box coordinates")
    return grid,a,sha256(raw).hexdigest()


def run(data,dest,weights=None,threads=3):
    ox_data.setup(data)
    import torch
    torch.set_num_threads(threads)
    ck = ox_model.state(data if weights is None else weights,"s1")
    model = ox_model.build(data,ck)
    proposal = request(Cylinder(),model.get_slice_to_spiral_transform(),
                       model.get_dr_per_winding().detach())
    print("CT boxes",len(proposal["origins"]),proposal["probes"],write(dest,proposal))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--threads",type=int,default=3)
    run(**vars(p.parse_args()))
