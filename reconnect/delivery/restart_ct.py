"""Blind single-end forecasts using frozen models, with and without early stops."""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import time

import numpy as np
from ctfiber.geometry import distances,interpolate
from gaps.batched import Dense
from gaps.directed import checked_loading,MANIFEST
from .current import Follower
from .p4follower import prepare
from .p4measure import save
from .restart_store import Archive,parse_inputs

BUDGET = 224


def endpoint_hash(row):
    return sha256(json.dumps(row,sort_keys=True,separators=(",",":"),
                             allow_nan=False).encode()).hexdigest()


def cropped(line,budget=BUDGET):
    p = np.asarray(line,float)
    if not len(p) or p.shape!=(len(p),3) or not np.isfinite(p).all():
        raise ValueError("Invalid forecast")
    s = distances(p)
    if s[-1]<=budget:
        return p
    return np.vstack((p[s<budget],interpolate(p,s,float(budget))))


def predict(image,origin,q,network,device):
    stub = np.asarray(q["arm"])[[3,-1]]-origin
    result = {"key":endpoint_hash(q),"origin":origin.tolist(),"shape":list(image.shape)}
    for method,system in (("directed",network),("ungated",(*network[:-1],replace(network[-1],confidence=0.)))):
        tracer = Follower(image,system)
        try:
            (points,status), = tracer.predict(stub[None],BUDGET,families=[q["family"]],batch=1)
        finally:
            tracer.close()
        result[method] = dict(path=(cropped(points)+origin).tolist(),reason=status)
        del tracer
    dense = Dense(image,device=device,batch_size=1,views=4)
    tracks,size = dense.predict(stub[None],BUDGET)
    result["ct"] = dict(path=(cropped(tracks[0,:,:3])+origin).tolist(),
                        info=tracks[0,:,3:].tolist(),reach=float(size[0]))
    for method in ("directed","ungated","ct"):
        path = np.asarray(result[method]["path"])-origin
        np.testing.assert_allclose(path[0],stub[1],atol=.001,rtol=0.)
        result[method]["margin"] = float(np.minimum(path,np.array(image.shape)-1.-path).min())
    return result


def run(a):
    start = time.monotonic()
    with checked_loading(a.manifest):
        network = prepare(a.install,a.manifest,a.backend,1)
    if network[-1].confidence!=.7:
        raise ValueError("Wrong operating point")
    src = Archive(a.cache,a.site,"ct",a.fetch)
    cases = parse_inputs(a.queries,src.shape)
    a.output.mkdir(exist_ok=True,parents=True)
    for n,row in enumerate(cases):
        file = a.output/f"{n:04d}.json"
        if file.exists():
            if json.loads(file.read_bytes())["key"]!=endpoint_hash(row):
                raise ValueError("Existing case differs")
            continue
        image,origin = src.image(row)
        result = predict(image,origin,row,network,a.backend)
        save(file,result)
        del image
        if n%10==0 or n+1==len(cases):
            print("Finished",n+1,"of",len(cases),round(time.monotonic()-start,2),"s",flush=True)
    doc = dict(queries=sha256(a.queries.read_bytes()).hexdigest(),
               tiles=src.hashes,backend=a.backend,
               outputs={f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(a.output.glob("[0-9]*.json"))})
    if len(doc["outputs"])!=len(cases):
        raise ValueError("Unexpected number of outputs")
    if not (a.output/"complete.json").exists():
        save(a.output/"complete.json",doc)
    print("Complete",len(cases),sha256((a.output/"complete.json").read_bytes()).hexdigest())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site",choices=["paris","ox"])
    p.add_argument("queries",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--manifest",type=Path,default=MANIFEST)
    p.add_argument("--install",type=Path,default=Path("current"))
    p.add_argument("--backend",choices=["cuda","cpu"],default="cpu")
    p.add_argument("--fetch",action="store_true")
    run(p.parse_args())
