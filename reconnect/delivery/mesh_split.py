"""Disjoint source volumes for surface teaching and testing.

The margin is intentionally larger than the crop required by any one predictor.
The same document order is used to verify every query before scoring.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import numpy as np

from .p4measure import save
from .p4window import SHAPE
from .restart_store import blocks

TRAIN = ("low","middle","front","back")
TEST = ("top",)
HALF = 360


def tiles(query):
    p = np.asarray(query["arm"][-1])
    return set(blocks(p-HALF,p+HALF,128,SHAPE))


def relation(pool):
    return set(chain.from_iterable(tiles(q) for q in pool))


def inherited(directory,names):
    for name in names:
        doc = json.loads((directory/(name+"-list.json")).read_bytes())
        if name!=doc["patch"] or doc["counts"]["eligible"]!=len(doc["items"]):
            raise ValueError("Wrong mesh pool")
        for row in doc["items"]:
            yield dict(patch=name,**row)


def store(dest,pool):
    tags = set()
    index = []
    queries = []
    for item in sorted(pool,key=lambda row:row["code"]):
        if item["code"] in tags:
            raise ValueError("Duplicate query")
        tags.add(item["code"])
        index.append({k:v for k,v in item.items() if k!="query"})
        queries.append(item["query"])
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"queries.json",queries)
    save(dest/"private.json",index)
    print(dest.name,len(pool),sum(1 for q in queries if q["family"]=="H"),
          sum(x.get("distant",False) for x in index),
          sha256((dest/"queries.json").read_bytes()).hexdigest())


def partition(folder,history):
    old = relation(q for f in history for q in json.loads(f.read_bytes()))
    train = list(inherited(folder,TRAIN))
    test = list(inherited(folder,TEST))
    if len({r["key"] for r in train+test})!=len(train)+len(test):
        raise ValueError("Duplicate automatic fiber or missing exclusion")
    used = relation(r["query"] for r in train)
    held = []
    for r in test:
        region = tiles(r["query"])
        if not region&used:
            held.append(dict(r,distant=not (region&old)))
    return train,held


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("history",type=Path,nargs=2,help="Earlier pilot and main Paris queries")
    a = p.parse_args()
    train,held = partition(a.folder,a.history)
    store(a.folder/"dev",train)
    store(a.folder/"test",held)
