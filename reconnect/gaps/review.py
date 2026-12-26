"""Write a standalone review bundle. Only a separate explicit action exports geometry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
from ctfiber.frames import Frame
from . import engine
from .render import atlas
from .sources import xyz,vector


def canonical(obj):
    return json.dumps(obj,allow_nan=False,sort_keys=True,separators=(",",":"),ensure_ascii=True)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode("ascii")).hexdigest()


def save_json(file,obj):
    with Path(file).open("x",encoding="utf8",newline="\n") as out:
        out.write(canonical(obj)+"\n")


def record(i,case,a,b,frame,origin):
    def end(t):
        return dict(key=t.key,side=t.side,family=t.family)
    # Only the new interval is exported, never the two original segments.
    doc=frame.export(case.line,case.line[[0,-1]],origin)
    doc["source"]="CT Fiber Trace • reviewed interval"
    return dict(id=f"b{i:04d}",left=end(a),right=end(b),volume=frame.volume_id,
                length=case.separation,mean_discrepancy=case.discrepancy,
                mass=case.mass,upper=case.upper,reach=case.reach,
                flags=case.flags,diagnostics=case.diagnostics,geometry=doc,
                group_sources=getattr(case,"group_sources",None))


def panel(image,info,case,a,b):
    extra=dict(blend=case.blend,field=case.field,correction=case.correction,
               left=a.observed()[-65:],right=b.observed()[-65:])
    ct=atlas(image,case.line,extra)
    chart={k:v for k,v in info.items() if k!="geometry"}
    diff=np.linalg.norm(case.correction-case.field,axis=1)
    chart.update(scan=ct,focus=int(np.argmax(diff)/(len(diff)-1)*(ct["count"]-1)+.5))
    return chart


def write_html(file,data):
    tpl=Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    if tpl.count("__CTFT_PAYLOAD__")!=1:
        raise ValueError("Invalid page template")
    # Untrusted filenames, source IDs and tags can contain arbitrary Unicode
    # including HTML closing tags. Escape before embedding, use textContent in JS.
    text=canonical(data).replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    with Path(file).open("x",encoding="utf-8",newline="\n") as out:
        out.write(tpl.replace("__CTFT_PAYLOAD__",text))


def write(dest,image,left,right,cases,*,frame=Frame(),origin=(0,0,0),stats=None,title="Fiber connections"):
    dest=Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    origin=vector(origin)
    cases=sorted(cases,key=lambda v:(bool(v.flags),-v.mass,v.i,v.j))
    ids=[e.key for x in cases for e in (left[x.i],right[x.j])]
    if len(ids)!=len(set(ids)):
        raise ValueError("A proposed review must not reuse a source")
    records=[]
    pages=[]
    for k,c in enumerate(cases,1):
        a,b=left[c.i],right[c.j]
        if ((a.family and b.family and a.family!=b.family) or
            not np.allclose(c.line[[0,-1]],np.stack((a.points[-1],b.points[-1])),rtol=0,atol=1e-5)):
            raise ValueError("Mismatched geometry")
        item=record(k,c,a,b,frame,origin)
        records.append(item)
        pages.append(panel(image,item,c,a,b))
    summary={"left":len(left),"right":len(right),**(stats or {})}
    report=dict(format="ctft.proposals.1",model=engine.MODEL_SHA,origin=origin.tolist(),
                base_step=frame.base_step,volume=frame.volume_id,summary=summary,records=records)
    stamp=digest(report)
    dest.mkdir(exist_ok=False,parents=True)
    save_json(dest/"proposals.json",report)
    write_html(dest/"review.html",dict(format="ctft.review.1",title=title,
               summary=summary,stamp=stamp,items=pages,readOnly=False,
               volume=frame.volume_id,baseStep=frame.base_step,origin=origin.tolist()))
    return stamp


def selected(report,choices):
    if (not isinstance(report,dict) or report.get("format")!="ctft.proposals.1" or
        report.get("model")!=engine.MODEL_SHA or not isinstance(choices,dict) or
        choices.get("format")!="ctft.decisions.1" or choices.get("stamp")!=digest(report)):
        raise ValueError("Decision file does not identify this exact review")
    decisions=choices.get("decisions")
    records=report["records"]
    items={r["id"]:r for r in records}
    if (len(items)!=len(records) or not isinstance(decisions,dict) or
        not all(id in items and value in ("accept","reject") for id,value in decisions.items())):
        raise ValueError("Invalid decision or unknown ID")
    used=set()
    for id,d in decisions.items():
        if d!="accept":
            continue
        if not re.fullmatch(r"b[0-9]{4}",id):
            raise ValueError("Invalid proposal ID")
        row=items[id]
        for side in ("left","right"):
            item=row[side]
            if item["key"] in used:
                raise ValueError("Duplicate source")
            used.add(item["key"])
        raw=row["geometry"]
        if raw.get("version")!=4 or raw.get("type")!="vc3d_fiber":
            raise ValueError("Wrong output format")
        pts=xyz(raw["line_points"])
        controls=xyz([q["position"] for q in raw["control_points"]])
        if len(controls)!=2 or not np.allclose(controls,pts[[0,-1]],rtol=0,atol=1e-5):
            raise ValueError("Output endpoints do not match")
        scale=Frame(report["base_step"],report["volume"])
        if report["volume"] is not None and raw.get("coordinates")!=dict(
                volume_uuid=scale.volume_id,scale_factor=1):
            raise ValueError("Mismatched volume")
        # Rebuild geometry so no source attributes can become trace provenance.
        result=Frame(1.,scale.volume_id).export(pts[:,::-1],controls[:,::-1])
        result["source"]="CT Fiber Trace reviewed interval"
        yield id,row,result


def export(review,decisions,dest):
    review=Path(review)
    report=json.loads((review/"proposals.json").read_text(encoding="utf8"))
    verdict=json.loads(Path(decisions).read_text(encoding="utf-8-sig"))
    accepted=list(selected(report,verdict))
    if not accepted:
        raise ValueError("No accepted connections in this review")
    dest=Path(dest)
    dest.mkdir(exist_ok=False,parents=True)
    geo=dest/"geometry"
    geo.mkdir()
    provenance=[]
    for id,r,doc in accepted:
        name=id+".json"
        save_json(geo/name,doc)
        provenance.append(dict(id=id,file="geometry/"+name,uuid=doc["uuid"],left=r["left"],right=r["right"],
                               flags=r["flags"],mass=r["mass"],upper=r["upper"],
                               group_sources=r.get("group_sources")))
    save_json(dest/"provenance.json",dict(format="ctft.accepted.1",review=verdict["stamp"],
              model=report["model"],volume=report["volume"],intervals=provenance))
    return len(accepted)
