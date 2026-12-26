"""Compare matched surfaces on a full turn. Run 'demo' without any scan files."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from gaps.leaf_geometry import Domain,Phantom,Sheet,map_sheet,properties
from gaps.leaf_frames import compose,page


def put(path,content):
    with path.open("xb") as out:
        out.write(content)


def record(path,obj):
    put(path,(json.dumps(obj,indent=2,allow_nan=False)+"\n").encode("utf8"))


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def build(sheet,dest,volume,title,**kwargs):
    folder = Path(dest)
    folder.mkdir(parents=True,exist_ok=False)
    payload = compose(sheet,volume,title,report=lambda *v:print(*v,flush=True),**kwargs)
    put(folder/"review.html",page(payload).encode("utf8"))
    record(folder/"geometry.json",payload["summary"])
    if hasattr(volume,"proof"):
        record(folder/"ct-hashes.json",volume.proof())
    print("Written",folder/"review.html",(folder/"review.html").stat().st_size,flush=True)
    return payload["summary"]


def demo(dest):
    data = Phantom()
    sheet = data.surface()
    info = build(sheet,dest,data,"A synthetic roll  ·  1¼ turns",rows=3,cols=5,width=208)
    sheet.save(Path(dest)/"synthetic.npz",dict(source="phantom"))
    return info


def project(data,plan,seed,correction,target,*,weights=None,threads=3):
    """Require the locked full-bank format. Save both raw *unsmoothed* grids."""
    from . import ox_model,ox_data,ox_plan,ox_replay
    from gaps.radial_chart import Correction
    ox_data.setup(data)
    import torch
    torch.set_num_threads(threads)
    grid,_,signature = ox_plan.read(plan)
    delta,meta = Correction.read(correction)
    ox_replay.validate(delta,meta,grid,signature,seed)
    ck = ox_model.state(data if weights is None else weights,seed)
    model = ox_model.build(data,ck)
    dr = model.get_dr_per_winding().detach()
    method = ox_replay.attach(model,delta,dr)
    sheet = map_sheet(method,float(dr))
    provenance = dict(source="ox-fr20",seed=seed,state=ox_model.STATE[seed],profile=meta["profile"],
                      pitch=float(dr),correction=digest(correction),plan=signature,
                      observations=meta["inputs"]["ledger"])
    sheet.save(target,provenance)
    check,header = Sheet.load(target)
    if (header!=provenance or not all(np.array_equal(getattr(sheet,k),getattr(check,k))
                                     for k in ("before","after","turns"))):
        raise ArithmeticError("Sheet round trip failed")
    results = properties(sheet)
    print(json.dumps(results,allow_nan=False),flush=True)
    return results


def real(sheet):
    from . import ox_model,ox_correct
    from gaps import leaf_fit
    profiles = set(ox_correct.PROFILES)|{"inner-"+v for v in leaf_fit.OPTIONS}
    surface,src = Sheet.load(sheet)
    if (surface.domain!=Domain() or src["source"]!="ox-fr20" or
            src["state"]!=ox_model.STATE[src["seed"]] or src["profile"] not in profiles
            or not src["observations"] or not src["plan"]):
        raise ValueError("Expected the Oxford FR20 sheet and metadata")
    return surface,src


def render(sheet,cache,dest,*,fetch=False,keep=80):
    from .ox_volume import CT
    surface,src = real(sheet)
    label = f"Oxford FR20  ·  {src['seed'].upper()}  /  {src['profile']}"
    return build(surface,dest,CT(cache,fetch,keep),label)


def export(sheet,dest,*,level):
    """Explicitly opt in to two new unreviewed tifxyz grids."""
    from gaps import tifxyz
    surface,src = real(sheet)
    if level not in (0,2):
        raise ValueError("Choose CT-level coordinates (0) or the original volume coordinates (2)")
    valid = np.ones(surface.domain.shape,bool)
    target = Path(dest)
    target.mkdir(parents=True,exist_ok=False)
    for name in ("before","after"):
        xyz = getattr(surface,name)
        key = "ctft-"+src["seed"]+"-"+src["profile"]+"-"+name
        folder = target/key
        tifxyz.store(folder,xyz,valid,surface.domain.step,level=level,
                     volume="20251211183505" if level==2 else None,name=key)
        other = tifxyz.load(folder,level=level)
        if not np.array_equal(other.points,xyz):
            raise ValueError("Coordinate mismatch after storage")
    record(target/"source.json",dict(provenance=src,unreviewed=True,
                                    stored_multiplier=2**level,sheet_sha256=digest(sheet)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    a = commands.add_parser("demo",help="Build an interactive offline example")
    a.add_argument("dest",type=Path)
    a.set_defaults(call=demo)
    p = commands.add_parser("project",help="Map corresponding sites to CT coordinates")
    p.add_argument("data",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("seed",choices=["s1","s2"])
    p.add_argument("correction",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--threads",type=int,default=3)
    p.set_defaults(call=project)
    b = commands.add_parser("render",help="Review an existing sheet from project")
    b.add_argument("sheet",type=Path)
    b.add_argument("cache",type=Path)
    b.add_argument("dest",type=Path)
    b.add_argument("--fetch",action="store_true")
    b.add_argument("--keep",type=int,default=80)
    b.set_defaults(call=render)
    x = commands.add_parser("export",help="Write two new tifxyz directories, unreviewed")
    x.add_argument("sheet",type=Path)
    x.add_argument("dest",type=Path)
    x.add_argument("--level",type=int,choices=[0,2],required=True,
                   help="0 for original CT values in this study, 2 for full volume XYZ")
    x.set_defaults(call=export)
    args = vars(parser.parse_args())
    run = args.pop("call")
    run(**args)


if __name__=="__main__":
    main()
