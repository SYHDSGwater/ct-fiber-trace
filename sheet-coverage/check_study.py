"""Verify the two published source trees, study locks and aggregate arithmetic.

Run with standard Python. No network connection or neural-network runtime
is necessary. This cannot attest to the original inputs or infer accuracy
outside the studied regions.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import csv
from statistics import mean

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"reconnect"
BASE_PIN="8684e7f559175d4c058cc2762630b0c9d1c6a32581d5cd1ce3c4cd83fb8357db"


def require(ok,what):
    if not ok:
        raise ValueError("Failed check: "+str(what))


def read(path):
    return json.loads(path.read_text("utf8"))


def file_check(path,parent,expected):
    require(path.is_file() and not path.is_symlink() and
            path.resolve().is_relative_to(parent.resolve()),path)
    require(hashlib.sha256(path.read_bytes()).hexdigest()==expected,path.name)


def same(x,y):
    require(math.isclose(x,y,rel_tol=1.e-9,abs_tol=1.e-10),(x,y))


def hashes():
    file_check(BASE/"CHECKSUMS.sha256",BASE,BASE_PIN)
    count=0
    for folder in (HERE,BASE):
        rows=(folder/"CHECKSUMS.sha256").read_text("utf8").splitlines()
        for row in rows:
            sha,name=row.split("  ",1)
            file_check(folder/name,folder,sha)
            count+=1
        for name,sha in read(folder/"SOURCES.json").items():
            file_check(folder/name,folder,sha)
    for name in ("PATCH_DISTANCE","FAR","CLOSURE","FACE"):
        items=read(HERE/f"OX_{name}_LOCK.json")["sha256"]
        for key,h in items.items():
            if key.startswith("output/center-final26/"):
                file_check(BASE/key.removeprefix("output/center-final26/"),BASE,h)
            else:
                file_check(HERE/key.removeprefix("supplement/"),HERE,h)
    notebook=read(HERE/"JoinedWindows.ipynb")
    cells=notebook["cells"]
    require(len(cells)==17 and all(not c.get("outputs") for c in cells),"unexecuted tutorial")
    src="".join(cells[2]["source"])
    for folder in (HERE,BASE):
        require(hashlib.sha256((folder/"SOURCES.json").read_bytes()).hexdigest()in src,"notebook source pin")
    print("Checked",count,"files, two notebook manifests and four study records")


def shifts(item):
    same(item["band"]-item["initial"],item["delta"])
    if "by_seed_delta" in item:
        require(len(item["by_seed_delta"])==2,"two fits")
        same(mean(item["by_seed_delta"]),item["delta"])
    if "by_seed" in item:
        a,b=zip(*item["by_seed"],strict=True)
        same(mean(a),item["initial"])
        same(mean(b),item["band"])
    if "paired_ci95" in item:
        lo,hi=item["paired_ci95"]
        require(math.isfinite(lo) and math.isfinite(hi) and lo<=hi,"ordered interval")
    if "equal_patch" in item:
        p,q=item["equal_patch"]
        same(q-p,item["equal_patch_delta"])


def audit(scope,physical):
    report=read(HERE/"results"/(scope+".json"))
    require(report["scope"]==scope,"region")
    p=report["patches"]
    require(p["patches_in_catalog"]==p["represented"]==597,"patch set")
    require(p["roi_centers"]==418437 and p["roi_area"]==167374800,"full patch area")
    same(p["coverage"],p["matched"]["area"]/p["roi_area"])
    same(p["inside_fraction_all"],p["inside"]["area"]/p["roi_area"])
    same(p["inside_fraction_matched"],p["inside"]["area"]/p["matched"]["area"])
    for window,part in (("matched","all"),("inside",scope)):
        obj=p[window]
        require(obj["centers"]==physical["patches"][part]["n"],"fixed common centers")
        same(obj["area"],400*obj["centers"])
        for k,item in obj["metrics"].items():
            if k.endswith("_transitions"):
                for q in item.values():
                    same(q["fraction"],mean(q["by_seed"]))
                    same(q["fraction"],mean(q["counts"])/obj["centers"])
            else:
                shifts(item)
                for s,key in enumerate(("s1","s2")):
                    x,y=item[key]
                    same(y-x,item["by_seed_delta"][s])
                if k.endswith("_mean24"):
                    for key,total in (("patch_changes",obj["patches"]),("block_changes",10)):
                        d=item[key]
                        same(sum(d[t] for t in ("improved","unchanged","worsened")),total)
    for kind,data in report["fibers"].items():
        require(data["all"]["n"]==3522 and data["all"]["fibers"]==22,"held markers")
        if kind=="reference":
            require(data["inside"]["n"]==physical["fibers"][scope]["n"],"fixed in-region markers")
        for part in data.values():
            for item in part.get("metrics",{}).values():shifts(item)
    scores=report["scores"]
    for key,item in scores.items():
        if key!="geometry":shifts(item)
    focus=p["inside" if scope=="far" else "matched"]
    eligible=(focus["centers"]>=50000 and focus["patches"]>=50) if scope=="far" else p["coverage"]>=.95
    main=focus["metrics"]["center_mean24"]
    t=focus["metrics"]["center_transitions"]
    ok=(eligible and max(main["by_seed_delta"])<0 and main["paired_ci95"][1]<0
        and t["adverse"]["fraction"]<=t["reverse"]["fraction"])
    manual=report["fibers"]["reference"]["all"]["metrics"]["mean24"]
    supported=max(manual["by_seed_delta"])<0 and manual["paired_ci95"][1]<0
    verdict=report["diagnostics"]
    require(eligible==verdict["patches_adequate"] and ok==verdict["patches_corroborate"],"patch screen")
    require(supported==verdict["held_fiber_reduction"],"fiber screen")
    if scope=="near":
        with (BASE/"results/physical/geometry.csv").open(encoding="utf8")as f:
            initial=[r for r in csv.DictReader(f)if r["method"]=="initial"and r["subset"]=="median"]
        require(len(initial)==2,"original line measurements")
        near=mean(k["initial_capped"][0]for k in scores["geometry"])
        require(abs(near-mean(float(r["mean24"])for r in initial))<1.e-5,"same line baseline")
    print(scope,"primary graph change",round(main["delta"],6),"held fiber change",round(manual["delta"],6))
    return report


def other():
    numerical=read(HERE/"results"/"physical-roundtrip.json")
    for sections in numerical.values():
        for values in sections.values():
            if values["n"]==0:continue
            m=values["by_seed"]
            same(sum(a["weighted_mean"]for a in m),values["bound_weighted"])
            same(sum(a["equal_group_mean"]for a in m),values["bound_equal_group"])
    initial=read(HERE/"results"/"node-roundtrip.json")
    for s in initial.values():
        require(s["near"]["count"]==37564 and s["far"]["count"]==87796,"probe counts")
    data=read(HERE/"results"/"applications.json")
    for seq in data["backend"]:
        require(seq["count"]==87796 and 0<=seq["maximum"]<=.05,"CPU comparison")
    for x in data["joins"]:
        require(x["verified_overlap_per_grid"]==25025,"overlap")
        require(x["vertices"]==65*3457 and x["triangles"]==2*64*3456,"combined shape")
    demo=read(HERE/"results"/"simulated.json")
    require(demo["identical_to_direct"]and demo["vertices"]==145*1145,"simulated join")
    inventory=read(HERE/"results"/"inventory.json")
    require(inventory["shared"]==0 and inventory["separation"]==144,"separate inputs")
    for record in inventory["regions"]:
        same(record["chunks"],record["present"]+record["absent"])
    inspection=read(HERE/"results"/"review.json")
    for row in inspection["near"]+inspection["far"]:
        g,c,q=row["geometry"],row["contacts"],row["support"]
        require(g["vertices"]==q["vertices"],"number of displayed sites")
        same(q["before"]+q["became_dark"]-q["became_bright"],q["after"])
        same(c["before"]["intersections"]+c["added_cross"]-c["removed_cross"],c["after"]["intersections"])
    by_seed=read(HERE/"results"/"sampling.json")["fits"]
    for fit,original in zip(by_seed,inspection["far"],strict=True):
        first=fit["levels"][0]
        same(first["opposed"],original["geometry"]["opposed"])
        same(first["before"],original["contacts"]["before"]["intersections"])
        same(first["after"],original["contacts"]["after"]["intersections"])
        for factor,row in zip((1,2,4,8),fit["levels"],strict=True):
            require(row["factor"]==factor,"sampling step")
            same(row["triangles"],first["triangles"]*factor*factor)
            same(row["before"]+row["added"]-row["removed"],row["after"])
    return numerical


def main():
    hashes()
    bounds=other()
    a,b=[audit(k,bounds)for k in ("near","far")]
    require(a["patches"]["matched"]["centers"]==b["patches"]["matched"]["centers"],"same common set size")
    print("Aggregate checks complete. See RUN.md to reproduce from the CT.")


if __name__=="__main__":
    main()
