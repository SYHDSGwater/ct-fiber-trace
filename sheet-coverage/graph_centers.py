"""Private matched distances on the 597 supplied held graph patches.

Run from the pinned Sheet Center release or put that directory on PYTHONPATH.
The output file contains individual observations. Do not redistribute it.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from gaps import leaf_lock, sheet_distance, sheet_precision
from delivery import ox_data, ox_distance, ox_model, ox_patchscore
from delivery import ox_plan, ox_precise, ox_positions

BASELINE = {"s1": 0.7494031359559503, "s2": 0.7535017218840591}
FIELD = {
    "s1": "ce3e5ce10cbb2cc98c7456146ff97a1328da1404c03a171b06625f4685344053",
    "s2": "1129ca57419a407904cbda51cd005ef9f2f2f6905ceecf409ce02e7705678082",
}
AREA = 167374800.


class InitialCoordinates:
    """Record the initial evaluator's forward transforms exactly as run."""
    def __init__(self, tr):
        self.base = tr
        self.inputs = []
        self.mapped = []

    def __call__(self, points):
        values = self.base(points)
        self.inputs.append(points.detach().cpu().numpy().copy())
        self.mapped.append(values.detach().cpu().numpy().copy())
        return values

    def inv(self, points):
        return self.base.inv(points)


def centers(vertices, mask, winding, z0, z1):
    v = np.asarray(vertices, np.float32)
    m = np.asarray(mask)
    t = np.asarray(winding)
    if (v.ndim != 3 or v.shape[-1] != 3 or m.dtype != bool or
            t.dtype.kind != "i" or m.shape != t.shape or
            m.shape != (v.shape[0]-1,v.shape[1]-1) or
            np.any(t < -1) or z0 >= z1 or not m.any()):
        raise ValueError("Inconsistent patch arrays")
    corners = (v[:-1,:-1], v[1:,:-1], v[:-1,1:], v[1:,1:])
    ctr = sum(corners[1:], corners[0]) * np.float32(.25)
    h = np.stack([x[...,0] for x in corners])
    valid = m & (h.max(0) >= z0) & (h.min(0) < z1)
    if np.any((t != -1) & ~valid) or not np.isfinite(ctr[valid]).all():
        raise ValueError("Invalid center or outside target")
    return ctr[valid], t[valid].copy()


def assign(data, ck, tr, dr, seed):
    import torch
    import satisfaction_metrics as score
    import sample_spiral
    patches, ids, areas = ox_patchscore.read(data,ck)
    if len(ids) != 597 or abs(areas.sum() - AREA) > .1:
        raise ValueError("Unexpected patch sample")
    log = InitialCoordinates(tr)
    with torch.inference_mode():
        result = score.get_patch_satisfied_areas(
            log, dr, patches, ck["z_begin"], ck["z_end"])
    original = float(result[1].double().sum().item() / areas.sum())
    if not np.isfinite(original) or abs(original - BASELINE[seed]) > .0001:
        raise ArithmeticError("Baseline patch check failed")
    print("Verified original fraction", original, flush=True)
    observations = []
    weights = []
    indices = []
    targets = []
    for i, (case, target) in enumerate(zip(patches, result[5], strict=True)):
        valid = case.valid_quad_mask.cpu().numpy()
        q, w = centers(case.zyxs.cpu().numpy(), valid, target.cpu().numpy(),
                       ck["z_begin"], ck["z_end"])
        observations.append(q)
        targets.append(w)
        weights.append(np.full(len(w), areas[i]/valid.sum(), dtype=float))
        indices.append(np.full(len(w), i, np.int32))
    ref = np.vstack(observations)
    np.testing.assert_array_equal(ref, np.vstack(log.inputs))
    weights = np.concatenate(weights)
    tag = np.concatenate(indices)
    targets = np.concatenate(targets)
    mapped = np.vstack(log.mapped)
    if (ref.shape != mapped.shape or not np.isfinite(mapped).all() or
            abs(weights.sum()-result[2].double().sum().item()) > .1 or
            np.any(weights <= 0)):
        raise ValueError("Bad weights or ordered list of centers")
    theta,_ = sample_spiral.get_theta(torch.from_numpy(mapped[:,1:]))
    z = mapped[:,0].astype(float)
    u = targets + theta.numpy().astype(float)/(2.*np.pi)
    selected = targets >= 0
    if not np.all(u[selected] > 0) or not selected.any():
        raise ArithmeticError("Nonpositive or empty target set")
    return ref,weights,tag,z,u,selected,original


def measure(tr, dr, field, reference, z, u, chunk=40000):
    if chunk <= 0 or len(reference) != len(z) or z.shape != u.shape:
        raise ValueError("Bad projection input")
    values = np.empty((2,2,len(z)), dtype=float)
    for a in range(0,len(z),chunk):
        b = min(len(z),a+chunk)
        ix = sheet_distance.locate(z[a:b],u[a:b])
        lattice = sheet_precision.vertices(ix,float(dr))
        for m, correction in enumerate((None,field)):
            vertices = ox_precise.project(tr,lattice,correction)
            _,distance,facet = ix.measure(vertices,reference[a:b])
            values[m,0,a:b] = distance
            values[m,1,a:b] = facet
        print("Measured",b,len(z),flush=True)
    return values


def run(data,plan,source,seed,dest,threads=2):
    import torch
    if dest.exists():
        raise FileExistsError(dest)
    begin = time.monotonic()
    ox_data.setup(data)
    torch.set_num_threads(threads)
    path = source / ("inner-band-"+seed+".npz")
    actual = ox_positions.hash_file(path)
    if actual != FIELD[seed]:
        raise ValueError("Correction changed after the release")
    correction = ox_distance.check_fields(seed,plan,source,"band")
    chart,_,signature = ox_plan.read(plan)
    ck = ox_model.state(data,seed)
    net = ox_model.build(data,ck)
    tr = net.get_slice_to_spiral_transform()
    dr = net.get_dr_per_winding().detach()
    print("Loaded",seed,"after",round(time.monotonic()-begin,2),flush=True)
    ref,w,tag,z,u,chosen,score = assign(data,ck,tr,dr,seed)
    print("Center counts",len(z),chosen.sum(),round(time.monotonic()-begin,2),flush=True)
    support = chosen & (z > chart.z0) & (z < chart.z1) & (u > chart.u0) & (u < chart.u1)
    values = np.full((2,2,len(z)),np.nan,dtype=np.float64)
    values[:,:,chosen] = measure(tr,dr,leaf_lock.WithinTurn(correction,dr),
                                  ref[chosen].astype(float),z[chosen],u[chosen])
    if (not np.isfinite(values[:,:,chosen]).all() or
            (values[:,:,chosen] < 0).any()):
        raise ArithmeticError("Bad distances")
    doc = dict(seed=seed, state=ox_model.STATE[seed], plan=signature, correction=actual,
               baseline=score, sample=hashlib.sha256(ref.tobytes()).hexdigest())
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("xb") as out:
        np.savez_compressed(out, meta=json.dumps(doc,allow_nan=False,sort_keys=True),
                            heights=ref[:,0], tag=tag, area=w, eligible=chosen,
                            support=support, distance=values)
    print("Finished",seed,ox_positions.hash_file(dest),round(time.monotonic()-begin,2),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","plan","source","dest"):
        p.add_argument(name,type=Path)
    p.add_argument("seed",choices=tuple(BASELINE))
    p.add_argument("--threads",type=int,default=2)
    a = p.parse_args()
    run(a.data,a.plan,a.source,a.seed,a.dest,a.threads)
