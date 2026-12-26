"""Check saved one-tip forecasts at the next available manual controls.

Path length is measured from the automatic terminal. Sparse marks can test
proximity and order, not physical correctness between observations.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

from ctfiber.geometry import distances
from gaps.continuation import LENGTH,check,stopped
from gaps.oxmeasure import project
from .restart_predict import checked,load_initial,partial,policies,tag


def score(start, points, line, tol):
    p,x = check(points),check(line)
    if np.linalg.norm(start-x[0])>.001 or distances(x)[-1]>LENGTH+.01:
        raise ValueError("Mismatched or unbounded trajectory")
    h = distances(np.vstack((start,p)))[1:]
    length = float(distances(x)[-1])
    d,s = project(p,x if len(x)>1 else np.repeat(x,2,axis=0))
    reached = (h<=length+tol/2.)&(length>0.)
    valid = (d<=tol)&(s>=.5*h)&(s<=1.5*h+8.)&(np.diff(np.r_[0.,s])>=-.0001)
    good = np.logical_and.accumulate(valid)
    return reached,good&reached,valid,h,d


def uniform(cases):
    """One fixed allowance after a confidence stop, matching aggregate output length."""
    def lines(k):
        for c in cases:
            yield partial(c["paths"]["directed"],c["reason"],c["paths"]["ungated"],k)
    def volume(paths):
        return sum(distances(p)[-1] for p in paths)
    goal = volume(c["paths"]["agreement"] for c in cases)
    lo,hi = 0.,LENGTH
    possible = volume(lines(hi))
    if possible<goal-.01:
        raise ArithmeticError("Cannot match total extension budget")
    for _ in range(36):
        mid = (lo+hi)/2.
        if volume(lines(mid))<goal:
            lo = mid
        else:
            hi = mid
    result = list(lines(hi))
    if abs(volume(result)-goal)>.02:
        raise ArithmeticError("Unmatched length budgets")
    for c,line in zip(cases,result,strict=True):
        c["paths"]["uniform"] = line
    return hi


def load_cases(root,ct,forecasts):
    queries = root/"queries.json"
    rows = json.loads(queries.read_bytes())
    a,b = load_initial(ct),load_initial(forecasts)
    if (a["queries"]!=sha256(queries.read_bytes()).hexdigest() or b["queries"]!=a["queries"]
            or len(a["outputs"])!=len(rows) or len(b["outputs"])!=len(rows)):
        raise ValueError("Mismatched studies")
    cases = []
    for i,row in enumerate(rows):
        initial = checked(ct,a,i)
        r = checked(forecasts,b,i)
        key = f"{i:04d}.json"
        if r["initial"]!=a["outputs"][key] or r["key"]!=tag(row):
            raise ValueError("Mismatched field estimate")
        paths,offer = policies(row,initial,{k:np.asarray(v) for k,v in r["field"].items()})
        if offer.status!=r["action"]:
            raise ValueError("Unstable decisions")
        np.testing.assert_allclose(offer.points,r["proposal"],rtol=0.,atol=1.e-7)
        cases.append(dict(q=row,reason=initial["directed"]["reason"],paths=paths,
                          expanded=initial["expansions"],status=r["status"],added=offer.added))
    print("Uniform increment",round(uniform(cases),6),flush=True)
    return cases


def load_extra(cases,file):
    """Complete native or follower controls, generated without manual marks."""
    records = [json.loads(x) for x in file.read_bytes().splitlines()]
    if len(records)!=len(cases):
        raise ValueError("Incomplete controls")
    methods = set(records[0])-{"index"}
    if methods not in ({"native","width"},{"conf25","conf50","conf60"}):
        raise ValueError("Unexpected comparison")
    for i,(c,rec) in enumerate(zip(cases,records,strict=True)):
        if rec["index"]!=i or set(rec)!=(methods|{"index"}):
            raise ValueError("Wrong order")
        for m in sorted(methods):
            if m in c["paths"]:
                raise ValueError("Duplicate control")
            x = stopped(rec[m]["path"])
            if np.linalg.norm(x[0]-c["q"]["arm"][-1])>.001:
                raise ValueError("Wrong seed")
            c["paths"][m] = x


def filters(r,c):
    yield "all"
    if c["reason"]=="confidence":
        yield "confidence"
        if distances(c["paths"]["directed"])[-1]<.001:
            yield "empty"
    yield "vertical" if c["q"]["family"]=="V" else "horizontal"
    yield "source_confidence" if r["confidence"] else "source_other"


def record(case,r,tol,method):
    start = np.array(case["q"]["arm"][-1])
    a,g,_,h,_ = score(start,r["points"],case["paths"]["directed"],tol)
    x = case["paths"][method]
    b,j,valid,_,_ = score(start,r["points"],x,tol)
    far = h>=64.
    return np.array([len(h),b.sum(),j.sum(),sum(b&~j),j[0],bool(j[-1]),
                     sum(b&valid),sum(b&far),sum(j&far),sum(j&~g),sum(g&~j),
                     sum(b&~a),sum(j&~a),sum(a&~b),np.any(b&~j),j.sum()>g.sum(),
                     j.sum()<g.sum(),distances(x)[-1]],float)


FIELDS = ("marks","reached","passed","missed","first","complete","local_hits","reached_far","passed_far",
          "gained","lost","new_reach","new_pass","lost_reach","any_miss","better","worse","length")


def table(cases,refs):
    methods = list(cases[0]["paths"])
    store = defaultdict(list)
    for r in refs:
        c = cases[r["index"]]
        for tol in (4,8):
            for m in methods:
                rec = record(c,r,tol,m)
                for subset in filters(r,c):
                    store[subset,tol,m].append((r["file"],r["index"],rec))
    for (subset,tol,method),data in sorted(store.items()):
        a = np.array([x[2] for x in data])
        tot = np.sum(a,axis=0)
        row = dict(subset=subset,tolerance=tol,method=method,files=len({x[0] for x in data}),
                   tips=len({x[1] for x in data}),observations=len(data))
        row.update({k:int(v) for k,v in zip(FIELDS,tot,strict=True)})
        row["length"] = round(float(tot[-1]),4)
        if row["passed"]+row["missed"]!=row["reached"] or row["reached"]>row["marks"]:
            raise ArithmeticError("Inconsistent counts")
        yield row


def bootstrap(cases,refs):
    """Descriptive, paired resampling of entire files within each release."""
    names = sorted(set(r["file"] for r in refs))
    ids = {k:i for i,k in enumerate(names)}
    rng = np.random.default_rng(92731)
    weights = rng.multinomial(len(names),np.ones(len(names))/len(names),size=4000)
    for tol in (4,8):
        for method in ("directed","uniform"):
            stats = np.zeros((len(names),5))
            for r in refs:
                c = cases[r["index"]]
                a = record(c,r,tol,"agreement")
                b = record(c,r,tol,method)
                stats[ids[r["file"]]] += [a[2]-b[2],a[3]-b[3],a[0],
                                         (a[2]-b[2])/a[0],1.]
            samples = weights@stats
            row = dict(tolerance=tol,method=method,files=len(names))
            for label,est in (("pass",samples[:,0]/samples[:,2]),
                              ("miss",samples[:,1]/samples[:,2]),
                              ("per_observation",samples[:,3]/samples[:,4])):
                lo,hi = np.percentile(est,[2.5,97.5])
                row[label+"_lo"] = round(float(lo),6)
                row[label+"_hi"] = round(float(hi),6)
            yield row


def export(file,rows):
    rows = list(rows)
    with file.open("x",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def evaluate(a):
    cases = load_cases(a.root,a.ct,a.forecasts)
    for f in a.extra:
        load_extra(cases,f)
    refs = json.loads((a.root/"controls.json").read_bytes())
    if set(x["index"] for x in refs)!=set(range(len(cases))):
        raise ValueError("Missing or unexpected query")
    n = len(cases)
    info = dict(tips=n,expanded=sum(c["expanded"]>0 for c in cases),
                stopped=sum(c["reason"]=="confidence" for c in cases),
                length_zero=sum(distances(c["paths"]["directed"])[-1]<.001 for c in cases),
                extended=sum(c["added"]>0 for c in cases),
                extra_length=round(sum(c["added"] for c in cases),4),
                max_extra=round(max(c["added"] for c in cases),4),
                field_stop=sum(c["status"]["resumed"]!="budget" for c in cases))
    print(info)
    rows = list(table(cases,refs))
    intervals = list(bootstrap(cases,refs))
    for row in rows:
        if row["subset"]=="all" and row["tolerance"]==8:
            print(row["method"],*(row[k] for k in ("reached","passed","missed","first",
                                                     "gained","lost","new_reach","new_pass","any_miss")))
    a.dest.mkdir(parents=True,exist_ok=False)
    export(a.dest/"coverage.csv",rows)
    export(a.dest/"intervals.csv",intervals)
    export(a.dest/"activity.csv",[info])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","ct","forecasts","dest"):
        p.add_argument(k,type=Path)
    p.add_argument("--extra",type=Path,nargs="*",default=[])
    evaluate(p.parse_args())
