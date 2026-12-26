"""Rescore the 597 PHerc0332 patches directly from their original XYZ grids."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np

from . import ox_data,ox_graph,ox_model


def read(data,ck,limit=None):
    from spiral_helpers import erode_patch_valid_region
    from tifxyz import load_tifxyz
    areas = ox_graph.catalog(data)
    keys = sorted(areas)[:limit]
    cases = []
    for key in keys:
        item = load_tifxyz(ox_data.location(data,ox_graph.PREFIX+key))
        e = item.erosion_cells(ck["cfg"]["patch_erode_patches"])
        if e>0 and not erode_patch_valid_region(item,e):
            raise ArithmeticError("Empty patch after erosion")
        if abs(float(item.area)-areas[key])>0.1:
            raise ArithmeticError("Different frozen area after erosion")
        cases.append(item)
    return cases,keys,np.array([areas[key] for key in keys],np.float64)


def score(data,seed,dest,ck,transform,dr,baseline=False,limit=None):
    import torch
    import satisfaction_metrics as engine
    start = time.monotonic()
    cases,keys,areas = read(data,ck,limit)
    print("Decoded",len(cases),int(areas.sum()),"in",round(time.monotonic()-start,2),flush=True)
    with torch.inference_mode():
        r = engine.get_patch_satisfied_areas(transform,dr,cases,ck["z_begin"],ck["z_end"])
    observed = r[1].detach().cpu().numpy().astype(np.float64)
    if (observed.shape!=areas.shape or np.any(~np.isfinite(observed)) or
            np.any(observed<0) or np.any(observed>areas+0.1)):
        raise ArithmeticError("Impossible patch satisfaction")
    result = dict(patches=len(keys),full_area=float(areas.sum()),satisfied_area=float(observed.sum()),
                  fraction=float(observed.sum()/areas.sum()))
    if baseline:
        target = json.loads(ox_data.read(data,"fr20/results/"+seed+"/scores_trim.json"))
        values = target["held_patches"]["patches"]
        expected = np.array([values[k]["satisfied_area"] for k in keys])
        result["different"] = int(np.count_nonzero(expected!=observed))
        result["max_area_difference"] = float(abs(observed-expected).max())
        result["published_fraction"] = float(expected.sum()/areas.sum())
    print("Geometry",json.dumps(result,allow_nan=False),round(time.monotonic()-start,2),flush=True)
    if dest is not None:
        with Path(dest).open("xb") as f:
            np.savez_compressed(f,measured=observed,areas=areas,summary=json.dumps(result),
                                seed=seed,initial_state=ox_model.STATE[seed])
    return result


def run(data,seed,dest,weights=None,threads=2):
    ox_data.setup(data)
    import torch
    torch.set_num_threads(threads)
    count,digest = ox_graph.check(data)
    print("Coordinate set",count,digest,flush=True)
    ck = ox_model.state(data if weights is None else weights,seed)
    m = ox_model.build(data,ck)
    return score(data,seed,dest,ck,m.get_slice_to_spiral_transform(),
                 m.get_dr_per_winding().detach(),baseline=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("seed",choices=tuple(ox_model.STATE))
    p.add_argument("dest",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--threads",type=int,default=2)
    run(**vars(p.parse_args()))
