"""Fetch only the released Paris 4 AFV and evaluation JSON files for a private run."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib
import json
import re
import sqlite3
import sys
import time

ROOT="https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/"
SIZE=11127046144
OUT=Path("p4")
AFV=OUT/"fibers.afv"
SCOPE="PHercParis4/20260411134726"
AGENT="CTFiberTrace-Study/0.1 (public dataset evaluation)"
URL=ROOT+"eval_fibers/"


def small(url, limit=5*2**20):
    for attempt in range(4):
        try:
            with urlopen(Request(url,headers={"User-Agent":AGENT}),timeout=60) as r:
                data=r.read(limit+1)
                if not r.geturl().startswith(ROOT) or len(data)>limit:
                    raise RuntimeError("Unexpected response")
                return data
        except Exception:
            if attempt==3:
                raise
            time.sleep(2**attempt)


def named(name):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.json",name):
        raise ValueError("Bad name")
    file=OUT/"manual"/name
    if file.is_file():
        return
    raw=small(URL+name)
    doc=json.loads(raw)
    if not isinstance(doc.get("control_points"),list):
        raise ValueError("Bad document")
    with file.open("xb") as out:
        out.write(raw)


def manual():
    data=small(URL)
    names=sorted(set(re.findall(r'href="([a-zA-Z0-9_.-]+\.json)"',data.decode())))
    print("names",len(names),hashlib.sha256("\n".join(names).encode()).hexdigest(),flush=True)
    if not 80<=len(names)<=1000:
        raise ValueError("Unexpected evaluation collection")
    (OUT/"manual").mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,_ in enumerate(pool.map(named,names),1):
            if i%100==0 or i==len(names):
                print("Downloaded manual files",i,flush=True)


def afv():
    OUT.mkdir(parents=True,exist_ok=True)
    start=AFV.stat().st_size if AFV.exists() else 0
    if start>SIZE:
        raise RuntimeError("Unexpected size")
    attempts=0
    t=time.monotonic()
    while start<SIZE:
        try:
            req=Request(ROOT+"fibers.afv",headers={"User-Agent":AGENT,
                        "Accept-Encoding":"identity","Range":f"bytes={start}-"})
            with urlopen(req,timeout=120) as r:
                if r.status!=206 or r.headers["Content-Range"]!=f"bytes {start}-{SIZE-1}/{SIZE}":
                    raise RuntimeError("Bad range reply "+str(r.status)+" "+str(r.headers["Content-Range"]))
                if AFV.exists() and AFV.stat().st_size!=start:
                    raise FileExistsError("Unexpected concurrent write")
                with AFV.open("ab" if start else "xb") as out:
                    while data:=r.read(4*2**20):
                        if start==0 and not data.startswith(b"SQLite format 3\0"):
                            raise RuntimeError("Bad data")
                        if start+len(data)>SIZE:
                            raise RuntimeError("Length mismatch")
                        out.write(data)
                        if start//2**29!=(start+len(data))//2**29 or not start:
                            print("AFV",start+len(data),"/",SIZE,round(time.monotonic()-t,1),flush=True)
                        start+=len(data)
                    if start<SIZE:
                        raise IOError("Incomplete")
        except Exception as e:
            attempts+=1
            print("AFV",attempts,str(e)[:100],flush=True)
            if attempts>5:
                raise
            start=AFV.stat().st_size if AFV.exists() else 0
            time.sleep(2**attempts)
    with AFV.open("rb") as fp:
        print("AFV digest",hashlib.file_digest(fp,"sha256").hexdigest(), flush=True)
    from contextlib import closing
    with closing(sqlite3.connect(AFV.absolute().as_uri()+"?immutable=1&mode=ro",uri=True)) as db:
        db.execute("pragma trusted_schema=OFF")
        meta=dict(db.execute("select key,value from metadata"))
        assert json.loads(meta["frame"])["vc_open_data_coordinate_space"]==SCOPE
        assert json.loads(meta["complete"]) is True and int(meta["fiber_count"])==931104
        print("Coverage",db.execute("""select family,count(*),min(min_z),max(max_z),
                         min(min_y),max(max_y),min(min_x),max(max_x) from fibers group by family""").fetchall())
        print("Annotation",db.execute("select substr(annotation,1,280) from fibers limit 1").fetchone())


if __name__=="__main__":
    for job in sys.argv[1:]:
        {"afv":afv,"manual":manual}[job]()
