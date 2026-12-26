"""Sensitivity to the two historical PHerc0332 WC21 fits on the same annotations.

Use the FR20 CT tile inventory, but derive the mapping and correction from
each original WC21 fit. No FR20 displacement field is transferred.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import io
import json
from pathlib import Path
import shutil
import zipfile
from unittest.mock import patch

import numpy as np

from gaps import leaf_fit,leaf_lock,sheet_precision
from gaps.radial_chart import Shifted
from . import ox_band,ox_checkpoint,ox_data,ox_distance,ox_metric
from . import ox_model,ox_plan,ox_positions,ox_precise,ox_reference
from .restart_scores import export

INFO = {
    "s1": {
        "state": "59208eb275c17713d1881931b8b886ede00e757bb1c65ad2f68c551df675138b",
        "scores": "c349c21c22bd8fc6a7a375f8d204d3bb998c1f93e2a5787225524d71550fe3bf",
        "size": 1578727425,
        "weight": "959568b5ea85d66bd0e2df6bb152436a80eca796b2a2fee5fdb9f6fd9ef6ed13"
    },
    "s2": {
        "state": "9f71b8dea03be1678701d50f28e25c93ab13f30d6165bbbc3c15b7e7944413c7",
        "scores": "703699e23e32b7728aafdf631603a48521f9f9aec0dff80dffc722c92d5b00e8",
        "size": 1578727425,
        "weight": "826f7b3463e653598855ce5d481ba49726290b6c1e1157d13f0eabbad627e861"
    }
}
PLAN = "81c4f22a0ae64b68f9fb2332aef828b562af95a3d2ab7de7e62985cb2662163f"


def retrieve(folder,seed,fetch=False):
    """Use the range reader with published WC21 file pins and a separate root."""
    spec = INFO[seed]
    source = ox_checkpoint.ROOT+"wc21/results/"+seed+"/"
    folder = Path(folder)
    target = folder/"wc21/results"/seed/"checkpoint_fitted.ckpt"
    if target.exists() or not fetch:
        if (target.is_symlink() or target.stat().st_size!=spec["size"]
                or ox_positions.hash_file(target)!=spec["weight"]):
            raise ValueError("Unexpected WC21 checkpoint")
        return target
    from urllib.request import Request,urlopen
    import time
    target.parent.mkdir(exist_ok=True,parents=True)
    offset = retries = 0
    size = spec["size"]
    with target.open("xb")as f:
        while offset<size:
            try:
                req = Request(source+target.name,headers={"User-Agent":ox_checkpoint.AUTHOR,
                              "Range":f"bytes={offset}-","Accept-Encoding":"identity"})
                with urlopen(req,timeout=95)as r:
                    if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {offset}-{size-1}/{size}":
                        raise ValueError("Unexpected range")
                    while offset<size:
                        part = r.read(min(size-offset,2**22))
                        if not part:
                            raise OSError("Short read")
                        f.write(part)
                        offset += len(part)
                        if offset//(256*2**20)!=(offset-len(part))//(256*2**20):
                            print("WC21",seed,offset,flush=True)
            except OSError:
                retries += 1
                if retries>10:
                    raise
                time.sleep(min(20,2**retries))
    return retrieve(folder,seed)


def weights(folder,seed,fetch=False):
    import torch
    from checkpoint_io import model_state_sha256
    spec = INFO[seed]
    file = retrieve(folder,seed,fetch)
    doc = file.with_name("scores_trim.json")
    if fetch and not doc.exists():
        raw = ox_data.request("wc21/results/"+seed+"/scores_trim.json",2**22)
        if ox_data.sha256(raw).hexdigest()!=spec["scores"]:
            raise ValueError("Different released scores")
        ox_data.store(doc,raw)
    if ox_positions.hash_file(doc)!=spec["scores"]:
        raise ValueError("Different score archive")
    expected = json.loads(doc.read_bytes())
    if expected["model_state_sha256"]!=spec["state"] or expected["checkpoint_sha256"]!=spec["weight"]:
        raise ValueError("Wrong historical run")
    with io.BytesIO()as stream:
        with zipfile.ZipFile(file)as src,zipfile.ZipFile(stream,"w",allowZip64=True)as dst:
            for item in src.infolist():
                with src.open(item)as a:
                    if item.filename.endswith("/data.pkl"):
                        dst.writestr(item.filename,ox_model.header(a.read(65536)))
                    else:
                        with dst.open(item.filename,"w")as b:
                            shutil.copyfileobj(a,b,2**20)
        stream.seek(0)
        ck = torch.load(stream,map_location="cpu",weights_only=True)
    verified = model_state_sha256(ck["spiral_and_transform"],(),ck["z_begin"],ck["z_end"])
    if (verified!=spec["state"] or ck["model_state_sha256"]!=verified or
            ck["spiral_outward_sense"]!="ACW" or ck["z_begin"]!=expected["z_begin"] or
            ck["z_end"]!=expected["z_end"]):
        raise ValueError("Historical fit mismatch")
    return ck,expected


def model(folder,seed,threads,device="cpu",fetch=False):
    import torch
    torch.set_num_threads(threads)
    ox_data.setup(folder)
    ck,release = weights(folder,seed,fetch)
    net = ox_model.build(folder,ck,device=device)
    return net,ck,release


def frame(plan):
    c,_,sig = ox_plan.read(plan)
    if sig!=PLAN:
        raise ValueError("Expected the same, fixed CT selection")
    return c


def coordinates(folder,plan,seed,output,*,threads=2,device="cpu",fetch=False):
    import torch
    c = frame(plan)
    net,ck,release = model(folder,seed,threads,device=device,fetch=fetch)
    tr = net.get_slice_to_spiral_transform()
    dr = float(net.get_dr_per_winding().detach())
    print("Frame",seed,dr,ck["z_begin"],ck["z_end"],flush=True)
    error = 0.
    if device=="cuda":
        # Compare a periodic sample of the requested inverse to a CPU replay.
        other = ox_model.build(folder,ck,device="cpu").get_slice_to_spiral_transform()
        idx = np.arange(0,int(np.prod(c.shape)),997)
        with torch.inference_mode():
            points = torch.from_numpy(c.at(idx,dr))
            delta = [torch.linalg.vector_norm(other.inv(block)-tr.inv(block.cuda()).cpu(),dim=1)
                     for block in points.split(16384)]
            residual = torch.cat(delta).numpy()
        error = float(residual.max())
        print("Backend agreement",len(residual),np.quantile(residual,[.5,.99,1.]),flush=True)
        if not np.isfinite(error) or error>.05:
            raise ArithmeticError("Use the CPU path with a fresh output directory")
    dst = output/seed
    dst.mkdir(exist_ok=False,parents=True)
    path = dst/"nodes.npy"
    rec = ox_positions.generate(c,tr,dr,path,device=device)
    header = dict(state=INFO[seed]["state"],sha256=ox_positions.hash_file(path),grid=asdict(c),
                  backend=device,validation_error=error,stats=rec,pitch=dr)
    ox_data.store(dst/"nodes.json",json.dumps(header,allow_nan=False).encode("ascii"))
    print("Verified coordinates",seed,rec["nodes"],rec["errors"],flush=True)


def solve(plan,bank,seed,output,*,device="cuda"):
    c = frame(plan)
    dst = output/seed
    meta = json.loads((dst/"nodes.json").read_bytes())
    path = dst/"nodes.npy"
    if (meta["state"]!=INFO[seed]["state"] or meta["grid"]!=asdict(c)
            or meta["sha256"]!=ox_positions.hash_file(path) or meta["validation_error"]>.05):
        raise ValueError("Wrong coordinates")
    ox_band.solve(plan,path,bank,seed,meta["state"],dst/"band.npz",device)

def evaluate(folder,plan,seed,output,*,threads=2):
    """Original and modified WC21. This is a shorter sensitivity check, without a gate."""
    net,ck,release = model(folder,seed,threads)
    import s1_score as ref
    c = frame(plan)
    dst = output/seed
    field,meta = leaf_lock.Lift.read(dst/"band.npz")
    if (field.chart!=c or meta["inputs"]["state"]!=INFO[seed]["state"] or
            meta["inputs"]["plan"]!=PLAN or meta["inputs"]["seed"]!=seed or
            meta["settings"]!=asdict(leaf_fit.OPTIONS["band"]) or meta["channel"]!="band"):
        raise ValueError("Different historical control")
    lines_dir = ox_data.lines(folder)
    axis = ox_data.read(folder,"umbilicus/umbilicus.json")
    test = dst/"measurements"
    test.mkdir(exist_ok=False)
    ox_data.store(test/"dataset/umbilicus.json",axis)
    orig = net.get_slice_to_spiral_transform()
    dr = net.get_dr_per_winding().detach()
    with patch.object(ref.S,"D",str(test.resolve())):
        traces = ref.S.load_lines(str(lines_dir),8)
    truth,n,sites = ox_distance.locations(orig,dr,traces)
    grid = sheet_precision.vertices(sites,float(dr))
    rows = []
    for key in ("initial","band"):
        warp = None if key=="initial" else leaf_lock.WithinTurn(field,dr)
        tr = orig if warp is None else Shifted(orig,warp)
        run = Path(folder)/"wc21/results"/seed
        reader = ox_reference.Reader(tr,dr)
        with patch.object(ref.S,"D",str(test.resolve())), \
                patch.object(ref.SF,"load_checkpoint_cpu",return_value=ck), \
                patch.object(ref.fsc,"_build_model",return_value=reader):
            r = ref.slice_window(str(run),traces,ck,*ref.WINDOWS["all"])
        if key=="initial":
            published = release["slice"]["windows"]["all"]
            if any(abs(published[m]-r[m])>.0002 for m in ("f025","f05")):
                raise ValueError("Large discrepancy from released line rates")
        v = ox_precise.project(orig,grid,warp)
        _,dist,facet = sites.measure(v,np.tile(truth,(2,1)))
        rows.append({k:r[k] for k in ("f025","f05","scored","off_model","jumps_per_1k")})
        ox_distance.save(test/(key+".npz"),counts=n,dist=dist,facet=facet)
        print("Measured",seed,key,len(dist),flush=True)
    result = dict(state=INFO[seed]["state"],plan=PLAN,run=rows,
                  hashes=[ox_positions.hash_file(test/(k+".npz")) for k in ("initial","band")])
    ox_data.store(test/"reference.json",json.dumps(result,allow_nan=False).encode("ascii"))


def summarize(output,dest):
    if dest.exists():
        raise FileExistsError(dest)
    rows,paired = [],[]
    changes = {k:[] for k in ox_distance.KINDS}
    labels = None
    for seed in INFO:
        folder = output/seed/"measurements"
        record = json.loads((folder/"reference.json").read_bytes())
        if record["state"]!=INFO[seed]["state"] or record["plan"]!=PLAN:
            raise ValueError("Unexpected reference fit")
        for j,method in enumerate(("initial","band")):
            path = folder/(method+".npz")
            if ox_positions.hash_file(path)!=record["hashes"][j]:
                raise ValueError("Distance data changed")
            with np.load(path,allow_pickle=False)as a:
                n,d,f = a["counts"],a["dist"],a["facet"]
            if (n.shape!=(51,) or n.sum()!=152139 or d.shape!=f.shape or
                    d.shape!=(2*int(n.sum()),) or not np.isfinite(d+f).all() or
                    np.any(f<0.) or np.any(f>d+1.e-5)):
                raise ValueError("Inconsistent observations")
            if labels is not None:
                np.testing.assert_array_equal(labels,n)
            labels = n
            for k,subset in enumerate(ox_distance.KINDS):
                sl = slice(k*int(n.sum()),(k+1)*int(n.sum()))
                z = np.zeros_like(f[sl])
                vals,tables = ox_metric.summary(d[sl],f[sl],z,z,z,n)
                rows.append(dict(seed=int(seed[-1]),method=method,assignment=subset,**record["run"][j],
                                 **{q:vals[q]for q in ("lines","sites","mean24","within2","within6",
                                                  "p50","p99","facet_mean24","facet_within2","facet_within6")}))
                if method=="initial":
                    changes[subset].append(tables)
                else:
                    a = changes[subset][-1]
                    changes[subset][-1] = np.column_stack((n,tables[:,1:]-a[:,1:]))
    for group,pair in changes.items():
        for row in ox_metric.resample(np.mean(pair,axis=0)):
            paired.append(dict(assignment=group,**row))
    dest.mkdir(parents=True)
    export(dest/"wc21.csv",rows)
    export(dest/"paired.csv",paired)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True)
    for fn in (coordinates,solve,evaluate,summarize):
        a = modes.add_parser(fn.__name__)
        if fn in (coordinates,evaluate):
            a.add_argument("folder",type=Path)
            a.add_argument("--threads",type=int,default=2)
        if fn!=summarize:
            a.add_argument("plan",type=Path)
            if fn==solve:
                a.add_argument("bank",type=Path)
            a.add_argument("seed",choices=tuple(INFO))
        a.add_argument("output",type=Path)
        if fn in (coordinates,solve):
            a.add_argument("--device",choices=("cuda","cpu"),default="cpu" if fn==coordinates else "cuda")
        if fn==coordinates:
            a.add_argument("--fetch",action="store_true")
        if fn==summarize:
            a.add_argument("dest",type=Path)
        a.set_defaults(fn=fn)
    opts = vars(p.parse_args())
    opts.pop("fn")(**opts)
