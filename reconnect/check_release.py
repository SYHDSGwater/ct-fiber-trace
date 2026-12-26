"""Check the published files and aggregate claims, without network access."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def check(name, digest):
    file = HERE/name
    verify(file.resolve().is_relative_to(HERE) and not file.is_symlink(), "Path "+name)
    raw = file.read_bytes()
    verify(hashlib.sha256(raw).hexdigest()==digest, "Checksum "+name)


def table(name, **values):
    with (HERE/"results"/(name+".csv")).open(encoding="utf8",newline="")as f:
        return [r for r in csv.DictReader(f)
                if all(r[key]==value for key,value in values.items())]


def one(name, **values):
    selected = table(name,**values)
    verify(len(selected)==1, "Ambiguous table filter "+name)
    return selected[0]


def same(a,b):
    verify(math.isclose(float(a),float(b),rel_tol=1.e-10,abs_tol=1.e-10),f"Mismatch {a} and {b}")


def totals():
    initial,adjusted = [],[]
    for seed in ("1","2"):
        ref = one("physical/geometry",method="initial",seed=seed,subset="median")
        band = one("physical/geometry",method="band",seed=seed,subset="median")
        same(band["sites"],152139)
        same(ref["lines"],51)
        initial.append(float(ref["mean24"]))
        adjusted.append(float(band["mean24"]))
        verify(adjusted[-1]<initial[-1],"Physical direction")
        line = one("physical/spatial",method="band",seed=seed,assignment="median")
        same(line["improved"],51)
        same(one("physical/precision",seed=seed,precision="after")["positive"],0)
        view = one("display/view",seed=seed)
        same(view["vertices"],1250571)
        same(view["after_intersections"],0)
        same(int(view["before"])-int(view["after"]),int(view["became_bright"])-int(view["became_dark"]))
    change = mean(adjusted)-mean(initial)
    result = one("physical/paired",method="band",subset="median",metric="mean24")
    same(change,result["delta"])
    verify(float(result["hi"])<0.,"Uncertain sign")
    repeat = one("replication/paired",method="inner-band",assignment="median",metric="mean24")
    verify(abs(float(repeat["delta"])-change)<.001,"Device repeat")
    for ref in ("colab","published"):
        rows = table("official/promotion",reference=ref)
        verify(len(rows)==12,"Missing candidate")
        passed = {r["method"]for r in rows if r["group"]=="geometry"}
        verify(passed=={"inner-phase","inner-band","inner-intensity","inner-linear"},"Screen")
        best = one("official/promotion",method="inner-band",reference=ref)
        same(best["off_mean"],0)
        verify(float(best["lines_mean"])>4. and float(best["patches_mean"])>0.7,"Angular effect")
    print(f"Mean capped distance {mean(initial):.4f} -> {mean(adjusted):.4f} working voxels")
    print("Checked the aggregate tables. To rerun from CT, follow REPRODUCE.md.")


def main():
    lines = (HERE/"CHECKSUMS.sha256").read_text(encoding="utf8").splitlines()
    found = set()
    for line in lines:
        digest,name = line.split("  ",1)
        verify(name not in found,"Duplicate file")
        check(name,digest)
        found.add(name)
    for name,digest in json.loads((HERE/"SOURCES.json").read_bytes()).items():
        check(name,digest)
    # The upstream cell study is represented by the digest of its manifest.
    # Only the Oxford plans and their own direct inputs are part of this check.
    for lock in HERE.glob("OX_*LOCK.json"):
        for name,digest in json.loads(lock.read_bytes())["sha256"].items():
            check(name,digest)
    print("Verified",len(found),"published files against the distributed checksum list")
    totals()


if __name__=="__main__":
    main()
