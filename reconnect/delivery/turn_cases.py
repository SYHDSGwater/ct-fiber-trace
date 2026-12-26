"""Form a blinded set of endpoint pairs from annotated turns of Paris 4."""
from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import numpy as np
from .paris import ROOT,small
from .restart_store import SITES,blocks
from .p4measure import save

SOURCE = {"relative_windings":"a3243511d4eb91387a9b32f4dbff11514b08c3ae36e9b2a2b8222607b4883ac1",
          "same_windings":"d9be52c5ebb42853f75f235241cbfd159738f6f34468bcd182523bc91dc91048",
          "umbilicus":"c5f30b0d135c1d333f8170e592079a3d5a636e0071c0dcce560eecebb0ee2602"}
CUT = 9750
SPACE = 112
SIDE = 192
SHAPE = np.array(SITES["paris"][0])
EXPECTED = {"dev":(420,252,1426),"test":(873,232,4275)}


def source(root,name,fetch=False):
    path = root/(name+".json")
    expected = SOURCE[name]
    if fetch and not path.exists():
        raw = small(ROOT+path.name)
        if sha256(raw).hexdigest()!=expected:
            raise ValueError("Unexpected winding source")
        root.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as f:
            f.write(raw)
    data = path.read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError("Unknown annotation file")
    return json.loads(data)


def extent(points):
    p = np.asarray(points,float)
    if (p.shape!=(2,3) or not np.isfinite(p).all()
            or not 8.<=np.linalg.norm(p[1]-p[0])<=128.):
        raise ValueError("Supply two endpoints separated by 8 to 128 working voxels")
    o = np.floor(np.mean(p,axis=0)).astype(int)-SIDE//2
    if (o<0).any() or (o+SIDE>SHAPE).any() or np.logical_or(p-o<24.,p-o>SIDE-25).any():
        raise ValueError("Incomplete CT support")
    return o


def partition(p):
    if p[:,0].max()<=CUT-SPACE:
        return "dev"
    if p[:,0].min()>=CUT+SPACE:
        return "test"
    return None


def groups(root,fetch=False):
    for name in ("relative_windings","same_windings"):
        doc = source(root,name,fetch)
        if str(doc["vc_pointcollections_json_version"])!="1":
            raise ValueError("Unexpected collection format")
        for i,bundle in sorted(doc["collections"].items(),key=lambda pair:int(pair[0])):
            row = sorted(bundle["points"].items(),key=lambda pair:int(pair[0]))
            if len(row)<2:
                continue
            p = np.array([point["p"][::-1] for _,point in row],float)
            if (p.shape!=(len(row),3) or not np.all((p>=0.)&(p<SHAPE)) or
                    bundle.get("metadata",{}).get("winding_is_absolute",False)):
                raise ValueError("Bad relative point set")
            v = [point["wind_a"] for _,point in row]
            if name=="same_windings":
                if any(x is not None for x in v):
                    raise ValueError("Unexpected same-winding label")
                turns = np.zeros(len(v),int)
            else:
                if not np.all(np.diff(np.array(v,float))==1):
                    raise ValueError("Review winding sequence before using this file")
                turns = np.arange(len(v),dtype=int)
            yield name,i,p,turns


def choices(p):
    """Minimum hash per 32-voxel distance bin. Do not inspect winding counts."""
    i,j = np.triu_indices(len(p),1)
    d = np.linalg.norm(p[i]-p[j],axis=1)
    winners = {}
    for h in np.flatnonzero((d>=8.)&(d<=128.)):
        a,b = int(i[h]),int(j[h])
        key = min(int(d[h]//32),3)
        token = sha256(np.array([p[a],p[b]],dtype="<f8").tobytes()).hexdigest()
        if key not in winners or token<winners[key][0]:
            winners[key] = (token,a,b)
    return winners


def form(root,fetch=False):
    rows = {part:[] for part in EXPECTED}
    for category,i,p,w in groups(root,fetch):
        part = partition(p)
        if part is None:
            continue
        for bucket,(_,a,b) in choices(p).items():
            if tuple(p[b])<tuple(p[a]):
                a,b = b,a
            pair = p[[a,b]]
            extent(pair)
            q = {"points":pair.tolist()}
            token = sha256(pair.astype("<f8").tobytes()).hexdigest()
            truth = dict(group=category+"/"+i,indices=[a,b],bin=bucket,
                         delta=int(w[b]-w[a]),token=token)
            rows[part].append((token,q,truth))
    source(root,"umbilicus",fetch)
    return rows


def queries(path):
    docs = json.loads(path.read_bytes())
    if not isinstance(docs,list) or not docs:
        raise ValueError("Missing endpoint pairs")
    for q in docs:
        if set(q)!={"points"}:
            raise ValueError("Only two coordinates may be supplied")
        extent(q["points"])
    return docs


def draw(root,dest,fetch=False):
    if dest.exists():
        raise FileExistsError(dest)
    rows = form(root,fetch)
    names = set()
    chunks = set()
    for part,items in rows.items():
        items.sort(key=lambda it:it[0])
        new = set()
        values = Counter()
        for token,q,k in items:
            if token in names:
                raise ValueError("Duplicate pair")
            names.add(token)
            o = extent(q["points"])
            new.update(blocks(o,o+SIDE-1,128,SHAPE))
            values[abs(k["delta"])] += 1
        if (len(items),values[0],len(new))!=EXPECTED[part] or new&chunks:
            raise ValueError("Unexpected footprint or overlap across slabs")
        chunks.update(new)
        print(part,len(items),len(new),len({i[2]["group"] for i in items}),sorted(values.items()))
    for part,items in rows.items():
        out = dest/part
        out.mkdir(parents=True)
        save(out/"queries.json",[q for _,q,_ in items])
        save(out/"private.json",[k for _,_,k in items])


if __name__=="__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root",type=Path)
    a.add_argument("dest",type=Path)
    a.add_argument("--fetch",action="store_true")
    draw(**vars(a.parse_args()))
