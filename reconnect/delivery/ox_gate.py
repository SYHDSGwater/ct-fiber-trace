"""Run the published PHerc0332 promotion script on a matched pair of seeds.

The source is fetched separately. Keep the per-fiber JSON private. A script
verdict does not represent an adoption or award decision.
"""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
import numpy as np

from . import ox_data,ox_graph,ox_model

DRIVER = "eval/promote.py"
PIN = "8cc3d25e1f09940c084810f377c359d162048f1875524e2ed80bd7e8428092df"
COORDINATES = "6640ab2b6eeedac6374f21d587471b07050e23c801031c29e794fdc846b3dffe"


def source(data,fetch=False):
    p = ox_data.location(data,DRIVER)
    new = fetch and not p.exists()
    raw = ox_data.request(DRIVER,16*1024) if new else p.read_bytes()
    if sha256(raw).hexdigest()!=PIN:
        raise ValueError("Unexpected promotion script")
    if new:
        ox_data.store(p,raw)
    return p


def check_units(score,official):
    if score["model_state_sha256"]!=official["model_state_sha256"]:
        raise ValueError("Different initial fit")
    def units(v):
        rows = v["slice"]["windows"]["all"]["per_line"]
        return [(r["seq"],r["points"],r["inside"]) for r in rows]
    if units(score)!=units(official):
        raise ValueError("Different lines")
    for name in ("anchors_train","anchors_held"):
        def anchors(a):
            return {key:item["evaluated"] for key,item in a[name]["fibers"].items()}
        if anchors(score)!=anchors(official):
            raise ValueError("Different fiber populations")
    def areas(a):
        return {k:v["frozen_area"] for k,v in a["held_patches"]["patches"].items() if v["present"]}
    if areas(score)!=areas(official):
        raise ValueError("Different surface populations")


def assemble(folder,seed,areas):
    unit = Path(folder)/seed
    record = json.loads((unit/"lines/private_scores.json").read_bytes())
    keys = sorted(areas)
    with np.load(unit/"patches.npz",allow_pickle=False) as geom:
        if (seed!=geom["seed"].item() or record["seed"]!=seed or
                geom["initial_state"].item()!=ox_model.STATE[seed] or
                record["initial_state"]!=ox_model.STATE[seed]):
            raise ValueError("Unexpected model identities")
        values = geom["measured"]
        frozen = geom["areas"]
    if (not np.array_equal(frozen,[areas[k] for k in keys]) or values.shape!=frozen.shape or
            not np.isfinite(values).all() or np.any(values<0.) or np.any(values>frozen+.1)):
        raise ValueError("Inconsistent patch accounting")
    patches = {key:dict(satisfied_area=float(v),frozen_area=areas[key],present=True)
               for key,v in zip(keys,values,strict=True)}
    return dict(model_state_sha256=record["initial_state"],digest_scope="initial FR20 fit",
                postprocessed=not record["baseline"],slice=dict(windows=record["windows"],step=8,min_points=200),
                anchors_train=record["anchors_train"],anchors_held=record["anchors_held"],
                held_patches=dict(patches=patches,missing=0,fraction=float(values.sum()/frozen.sum())))


def public_fields(doc):
    return {"verdict":doc["verdict"],"mode":doc["mode"],
            "lines":doc["f025"],"censored":doc["f025_cens"],
            "off":{k:v for k,v in doc["held_off"].items() if k!="per_fiber"},
            "patches":doc["held_patches"],"n_fibers":doc["n_fibers"],"n_patches":doc["n_patches"]}


def run(data,candidate,dest,reference=None,fetch=False,mode="promote"):
    data = Path(data).resolve()
    script = source(data,fetch)
    ox_data.setup(data)
    import slice_eval
    lines = ox_data.lines(data)
    if ox_graph.check(data)!=(597,COORDINATES):
        raise ValueError("Geometry differs")
    areas = ox_graph.catalog(data)
    out = Path(dest).resolve()
    out.mkdir(parents=True,exist_ok=False)
    ox_data.store(out/"dataset/umbilicus.json",ox_data.read(data,"umbilicus/umbilicus.json"))
    argv = [str(script)]
    for label,folder in (("cand",candidate),("ref",reference)):
        argv.append("--"+label)
        for seed in ("s1","s2"):
            official = json.loads(ox_data.read(data,"fr20/results/"+seed+"/scores_trim.json"))
            test = assemble(folder,seed,areas) if folder is not None else official
            check_units(test,official)
            target = out/(label+"-"+seed+".json")
            ox_data.store(target,json.dumps(test,allow_nan=False).encode("utf8"))
            argv.append(str(target))
    result = out/"private_decision.json"
    argv += ["--mode",mode,"--n","4000","--patch-meta-dir",str(data/ox_graph.PREFIX),
             "--out",str(result)]
    original = slice_eval.load_lines
    # The scorer has a workstation-specific path. Substitute only the path,
    # after checking the line inventory. Leave all tests and resampling intact.
    def local_lines(path,*a,**kw):
        return original(str(lines),*a,**kw)
    with patch.object(slice_eval,"D",str(out)),patch.object(slice_eval,"load_lines",local_lines), \
            patch.object(sys,"argv",argv),patch.object(sys,"path",list(sys.path)),redirect_stdout(io.StringIO()):
        runpy.run_path(str(script),run_name="__main__")
    report = public_fields(json.loads(result.read_bytes()))
    ox_data.store(out/"decision.json",json.dumps(report,allow_nan=False,indent=2).encode("ascii"))
    print(json.dumps(report,allow_nan=False))
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--reference",type=Path,help="A paired local run. Defaults to the published scores.")
    p.add_argument("--fetch",action="store_true",help="Allow downloading the verified evaluation script")
    p.add_argument("--mode",choices=("promote","equivalence"),default="promote")
    run(**vars(p.parse_args()))
