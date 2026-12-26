"""Aggregate the Oxford replays without releasing per-line, per-fiber or patch records."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from . import ox_data,ox_gate,ox_model
from .restart_scores import export

METHODS = ("coupled","inner-phase","single","uniform","narrow","attenuated",
           "inner-relative","inner-band","inner-intensity")
EXTRA = ("inner-smooth","inner-linear","inner-bounded")
WINDOWS = {"all":(51,152139),"z1900_2900":(18,50365),
           "z2902_5098":(35,100525),"z3350_4300":(18,47376)}
FIELDS = ("lines","points","scored","outside","off_model","f025","f05",
          "f025_cens","f05_cens","jumps_per_1k")
ROUTES = {"NOT PROMOTED":"no","PROMOTE (geometry route)":"geometry",
          "PROMOTE (topology route)":"topology",
          "INCONCLUSIVE (spatially unstable or patch guard)":"inconclusive"}


def geometry(method,k,diag):
    row = dict(method=method,seed=k)
    for name in ("moved","mean_shift","mean_absolute","max_absolute","p95_absolute",
                 "slope_min","slope_max","probes"):
        row[name] = diag[name]
    for name in ("warp_closure","input_roundtrip","corrected_roundtrip","mesh_displacement"):
        values = diag[name]
        if len(values)!=4 or not all(x>=0 for x in values) or sorted(values)!=values:
            raise ValueError("Invalid geometry check")
        for suffix,value in zip(("median","p99","p999","maximum"),values,strict=True):
            row[name+"_"+suffix] = value
    for name in ("nodes","knots","max_dz","max_angle_step","largest_angular_change",
                 "largest_axial_change","inverse_slope_min","inverse_slope_max","boundary_probes",
                 "changed_nearest","changed_interior","near_boundary","max_delta"):
        row[name] = diag.get(name)
    if (row["probes"]!=49152 or row["slope_min"]<=0
            or (method.startswith("inner-") and row["boundary_probes"]!=262144)):
        raise ValueError("Wrong sample or derivative")
    return row


def aggregate(record,method,k,tables):
    windows = record["slice"]["windows"]
    for name,counts in WINDOWS.items():
        obj = windows[name]
        if (obj["lines"],obj["points"])!=counts or len(obj["per_line"])!=counts[0]:
            raise ValueError("Changed line population")
        tables["lines"].append(dict(method=method,seed=k,subset=name,**{j:obj[j] for j in FIELDS}))
    for side,n in (("train",172),("held",22)):
        rec = record["anchors_"+side]
        if rec["n_fibers"]!=n or len(rec["fibers"])!=n:
            raise ValueError("Changed fiber population")
        fields = ("n_fibers","evaluated","off","rejected","nonfinite","outside_z",
                  "equal_fiber_off_rate","pooled_off_rate","correct_fraction")
        tables["anchors"].append(dict(method=method,seed=k,subset=side,**{j:rec[j] for j in fields}))
    result = record["held_patches"]
    kept = [r for r in result["patches"].values() if r["present"]]
    total = sum(r["frozen_area"] for r in kept)
    sat = sum(r["satisfied_area"] for r in kept)
    if len(kept)!=597 or total!=167374800 or abs(sat/total-result["fraction"])>1.e-9:
        raise ValueError("Different held patch inventory")
    tables["area"].append(dict(method=method,seed=k,patches=len(kept),area=total,measured=sat,
                               satisfaction=sat/total))
    return np.array([windows["all"]["f025"],record["anchors_held"]["equal_fiber_off_rate"],sat/total])


def decision(report,method,ref,changes):
    if (report["mode"]!="promote" or report["n_fibers"]!=22 or report["n_patches"]!=597
            or report["verdict"] not in ROUTES):
        raise ValueError("Unrecognized promotion report")
    expected = np.array([report[name]["per_seed"] for name in ("lines","off","patches")])
    np.testing.assert_allclose(expected,100.*np.asarray(changes).T,rtol=0.,atol=1.e-6)
    row = dict(method=method,reference=ref,group=ROUTES[report["verdict"]])
    for name in ("lines","censored","off","patches"):
        stats = report[name]
        for key in ("mean","lower95","upper95"):
            if key in stats:
                row[name+"_"+key] = stats[key]
        for key in ("per_seed","ci90","ci90_5blocks","leave_one_block_out_range"):
            if key in stats:
                lo,hi = stats[key]
                suffix = ("_s1","_s2") if key=="per_seed" else ("_lo","_hi")
                row[name+"_"+key+suffix[0]] = lo
                row[name+"_"+key+suffix[1]] = hi
    return row

def run(data,root,dest,methods=METHODS):
    if dest.exists():
        raise FileExistsError(dest)
    if len(methods)!=len(set(methods)) or not set(methods)<=set(METHODS+EXTRA):
        raise ValueError("Unexpected adjustment")
    tables = defaultdict(list)
    summary = defaultdict(list)
    for k,seed in enumerate(("s1","s2"),start=1):
        released = json.loads(ox_data.read(data,"fr20/results/"+seed+"/scores_trim.json"))
        if released["model_state_sha256"]!=ox_model.STATE[seed]:
            raise ValueError("Initial stage differs")
        areas = {label:r["frozen_area"] for label,r in released["held_patches"]["patches"].items()
                 if r["present"]}
        summary["published"].append(aggregate(released,"published",k,tables))
        for method in ("colab",*methods):
            base = root/method
            result = ox_gate.assemble(base,seed,areas)
            ox_gate.check_units(result,released)
            if result["postprocessed"]!=(method!="colab"):
                raise ValueError("Wrong processing flag")
            summary[method].append(aggregate(result,method,k,tables))
            if method=="colab":
                continue
            doc = json.loads((base/seed/"summary.json").read_bytes())
            if (doc["profile"]!=method or doc["seed"]!=seed
                    or doc["scores"]["f025"]!=result["slice"]["windows"]["all"]["f025"]):
                raise ValueError("Wrong candidate folder")
            tables["geometry"].append(geometry(method,k,doc["diagnostics"]))
    for method in methods:
        for suffix,ref in (("local","colab"),("pub","published")):
            raw = root/method/("gated-"+method+"-"+suffix+".json")
            change = np.array(summary[method])-np.array(summary[ref])
            row = decision(json.loads(raw.read_bytes()),method,ref,change)
            tables["promotion"].append(row)
            print(method,ref,row["group"],"deltas in pp",np.round(change*100.,5).tolist())
    dest.mkdir(parents=True)
    for name,items in tables.items():
        export(dest/(name+".csv"),items)
    return tables


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--methods",nargs="*",choices=METHODS+EXTRA,default=METHODS)
    run(**vars(p.parse_args()))
