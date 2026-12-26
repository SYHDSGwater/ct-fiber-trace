"""Measure the fixed single-tip rules without any manual controls or identities.

Use after guarded_ct. This process receives histories, the model rollouts and
published Lasagna data. The sparse reference files are needed only for scoring.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from ctfiber.geometry import distances,unit
from gaps.continuation import LENGTH,extend,restart_walk,ridge_walk,stopped
from gaps.strand import axis_walk
from .p4measure import save
from .restart_store import Archive,parse_inputs

FIELD = ("axis","ridge","resumed")
POLICIES = ("ray","directed","ungated","ct") + FIELD + (
    "agreement","no_blend","no_buffer","narrow","wide","same_length",
    "plus24","plus48","plus96","ct_agreement")


def tag(q):
    return sha256(json.dumps(q,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def field_forecasts(data,arm,directed):
    axial,status_a = axis_walk(data,arm)
    base,status_b = ridge_walk(data,arm)
    if distances(directed)[-1]<1.e-6:
        after,status_c = base.copy(),status_b
    else:
        after,status_c = restart_walk(data,arm,directed)
    return dict(axis=axial,ridge=base,resumed=after),dict(axis=status_a,ridge=status_b,resumed=status_c)


def partial(first, reason, second, add):
    """Retain the first pass, clip the second by added arc. Never extrapolate a stopped ray."""
    start = distances(first)[-1]
    s = distances(second)
    if reason!="confidence" or add<=.001 or s[-1]<=start+.001:
        return first.copy()
    remaining = second[s>start+.001]
    return stopped(np.vstack((first,remaining)),min(start+add,LENGTH))


def policies(q,doc,field):
    if tag(q)!=doc["key"]:
        raise ValueError("Mismatched CT forecast")
    arm = np.array(q["arm"])
    p = arm[-1]
    ray = np.stack((p,p+LENGTH*unit(p-arm[3])))
    x,y,z = (np.asarray(doc[m]["path"],float) for m in ("directed","ungated","ct"))
    reason = doc["directed"]["reason"]
    first = distances(x)[-1]
    resumed = np.asarray(field["resumed"])
    if not np.allclose(resumed[:len(x)],x,atol=.001,rtol=0.):
        raise ValueError("Restart omitted part of the first pass")
    curves = dict(ray=ray,directed=x,ungated=y,ct=z,**field)
    answer = extend(x,reason,y,resumed)
    curves["agreement"] = answer.points
    for name, options in (("no_blend",dict(blend=0.)),("no_buffer",dict(buffer=0.)),
                          ("narrow",dict(threshold=4.)),("wide",dict(threshold=8.))):
        curves[name] = extend(x,reason,y,resumed,**options).points
    curves["same_length"] = partial(x,reason,y,answer.added)
    for k in (24,48,96):
        curves["plus"+str(k)] = partial(x,reason,y,k)
    curves["ct_agreement"] = extend(x,reason,y,z).points
    if set(curves)!=set(POLICIES):
        raise ValueError("Missing rule")
    for key,line in curves.items():
        path = np.asarray(line,float)
        if (path.shape!=(len(path),3) or not len(path) or not np.isfinite(path).all()
                or np.linalg.norm(path[0]-p)>.001 or distances(path)[-1]>LENGTH+.01):
            raise ValueError("Invalid restart line "+key)
        if key in POLICIES[7:] or key=="resumed":
            if (distances(path)[-1]+.001<first or not np.allclose(path[:len(x)],x,atol=.001,rtol=0.)):
                raise ValueError("Lost accepted geometry")
    return curves,answer


def load_initial(path):
    doc = json.loads((path/"complete.json").read_bytes())
    if set(doc["outputs"])!={f"{n:04d}.json" for n in range(len(doc["outputs"]))}:
        raise ValueError("Missing prediction")
    return doc


def checked(directory, manifest, n):
    key = f"{n:04d}.json"
    p = (directory/key).read_bytes()
    if sha256(p).hexdigest()!=manifest["outputs"][key]:
        raise ValueError("Changed prediction")
    return json.loads(p)


def run(a):
    cache = Archive(a.cache,a.site,"field",a.fetch)
    cases = parse_inputs(a.queries,cache.shape)
    spec = load_initial(a.ct)
    if spec["queries"]!=sha256(a.queries.read_bytes()).hexdigest() or len(cases)!=len(spec["outputs"]):
        raise ValueError("Wrong query list")
    target = a.output
    target.mkdir(exist_ok=True,parents=True)
    start = time.monotonic()
    tiles = {}
    for i,q in enumerate(cases):
        doc = checked(a.ct,spec,i)
        if "expansions" not in doc or doc["key"]!=tag(q):
            raise ValueError("Use guarded CT forecasts")
        key = f"{i:04d}.json"
        path = target/key
        if path.exists():
            result = json.loads(path.read_bytes())
            if result["key"]!=tag(q) or result["initial"]!=spec["outputs"][key]:
                raise ValueError("Stale field forecast")
        else:
            cache.hashes.clear()
            cache.cached.cache_clear()
            field,status = field_forecasts(cache,np.asarray(q["arm"]),np.asarray(doc["directed"]["path"]))
            curves,decision = policies(q,doc,field)
            result = dict(key=tag(q),initial=spec["outputs"][key],tiles=cache.hashes,
                          field={k:v.tolist() for k,v in field.items()},status=status,
                          proposal=decision.points.tolist(),action=decision.status,
                          added=decision.added,peak=decision.peak_discrepancy)
            save(path,result)
        if any(tiles.setdefault(k,v)!=v for k,v in result["tiles"].items()):
            raise IOError("Field changed across queries")
        if i%10==0 or i+1==len(cases):
            print("Fixed",i+1,"of",len(cases),round(time.monotonic()-start,2),"s",flush=True)
    outputs = {p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(target.glob("[0-9]*.json"))}
    if len(outputs)!=len(cases):
        raise ValueError("Unexpected output count")
    final = target/"complete.json"
    expected = dict(queries=spec["queries"],tiles=tiles,outputs=outputs)
    if not final.exists():
        save(final,expected)
    if load_initial(target)!=expected:
        raise ValueError("Changed results")
    print("Complete",len(cases),sha256(final.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site",choices=["paris","ox"])
    p.add_argument("queries",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("ct",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--fetch",action="store_true")
    run(p.parse_args())
