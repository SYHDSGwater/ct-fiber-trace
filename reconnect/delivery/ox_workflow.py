"""Build and inspect an Oxford FR20 sheet with a single command.

This is an application path. It never asks for scoring lines, anchor files,
a patch catalog download or decisions. Remote reads require --fetch.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from gaps import leaf_geometry,sheet_precision,tifxyz
from gaps.radial_chart import Cylinder
from . import ox_band,ox_cells,ox_checkpoint,ox_data,ox_direct,ox_leaf
from . import ox_model,ox_plan,ox_positions,ox_sheet,ox_volume,phasor_source


PLANS = {
    "strip":"26a3b5ec3abee3257505df76e8378005c787719dd8d4eae383efe05a918f135f",
    "full":"81c4f22a0ae64b68f9fb2332aef828b562af95a3d2ab7de7e62985cb2662163f"
}


def geometry(scope):
    """Central 256 axial voxels for a preview, or the published experiment domain."""
    if scope=="strip":
        return (Cylinder(z0=2874.,nz=93,u0=47.,nu=29),
                leaf_geometry.Domain(start_z=3022.,rows=65))
    if scope=="full":
        return Cylinder(),leaf_geometry.Domain()
    raise ValueError("Select strip or full")


def config(seed="s1",scope="strip",channel="band",device="cuda",workers=5,threads=2):
    if (scope not in PLANS or seed not in ox_model.STATE or channel not in ("band","intensity")
            or device not in ("cuda","cpu") or not 1<=workers<=8 or not 1<=threads<=32):
        raise ValueError("Invalid workflow configuration")
    return dict(seed=seed,scope=scope,channel=channel,
                device="cpu" if channel=="intensity" else device,workers=workers,threads=threads)


def log(*args):
    print(*args,flush=True)


def write(path,doc):
    ox_data.store(path,(json.dumps(doc,indent=2,allow_nan=False)+"\n").encode("utf8"))


def check_paths(destination,cache):
    target,storage = map(lambda p:Path(p).expanduser().resolve(),(destination,cache))
    if target.exists():
        raise FileExistsError(f"Choose a new output directory. Already present: {target}")
    if target.is_relative_to(storage) or storage.is_relative_to(target):
        raise ValueError("Choose separate application output and cache directories")
    return target,storage


def cached_bank(cache,opts):
    """Only the predictor needs a GPU. Check the producer before skipping it."""
    if opts["channel"]!="band":
        return False
    scope,device = opts["scope"],opts["device"]
    folder = cache/"tiles"/scope/("v2-"+device)
    file = folder/"complete.json"
    if not file.exists():
        return False
    if file.is_symlink() or not file.is_file() or file.stat().st_size>8*1024**2:
        raise ValueError("Unexpected completion record")
    book = json.loads(file.read_bytes())
    expected = ox_cells.settings(PLANS[scope],"v2",device)
    n = {"strip":773,"full":5572}[scope]
    if (book.get("run")!=expected or not book.get("tiles") or
            set(book.get("outputs",{}))!={ox_cells.name(i)for i in range(n)}):
        raise ValueError("The tile bank does not match this plan and device")
    # ox_cells.bank verifies the bytes of every input and its source ledger
    # during the streaming solve, before a correction can be saved.
    return True


def resources(cache,opts,fetch):
    """Keep the checkpoint and the cylinder derived from it separate from the CT bank."""
    data = cache/"data"
    scope,seed = opts["scope"],opts["seed"]
    chart,domain = geometry(scope)
    ox_data.prepare(data,fetch=fetch)
    for identifier in sorted({"s1",seed}):
        ox_checkpoint.obtain(data,identifier,fetch=fetch)
    if opts["channel"]=="band" and not cached_bank(cache,opts):
        phasor_source.install(cache/"atlas-v2",cache/"winding-install",download=fetch)
    plan = cache/"plans"/(scope+".json")
    if not plan.exists():
        ck = ox_model.state(data,"s1")
        m = ox_model.build(data,ck)
        pitch = float(m.get_dr_per_winding().detach())
        spec = ox_plan.request(chart,m.get_slice_to_spiral_transform(),pitch)
        ox_plan.write(plan,spec)
        del m,ck
    grid,origins,digest = ox_plan.read(plan)
    if grid!=chart or digest!=PLANS[scope]:
        raise ValueError("The reference sampling grid differs. Use a fresh cache and the tested CPU setup.")
    log("CT regions",len(origins),"scope",scope,"plan",digest)
    return data,plan,domain,origins


def coordinates(cache,data,plan,opts):
    scope,seed = opts["scope"],opts["seed"]
    directory = cache/"positions"/scope
    path = directory/("positions-"+seed+".npy")
    chart,_ = geometry(scope)
    if path.exists() or path.with_suffix(".json").exists():
        ox_positions.read(directory,chart,seed)
        metadata = json.loads(path.with_suffix(".json").read_bytes())
        if metadata["backend"]!="cpu":
            raise ValueError("Use the CPU coordinates for this workflow")
        log("Reusing checked node positions")
    else:
        ox_positions.run(data,plan,seed,directory,threads=opts["threads"])
    return directory


def acquire(cache,plan,opts,origins,fetch):
    """The CT cache is shared. A completed tile bank is verified during streaming."""
    from .restart_store import Archive
    scope,device = opts["scope"],opts["device"]
    folder = cache/"tiles"/scope/("v2-"+device)
    if cached_bank(cache,opts):
        log("Using the local bank. All tiles will be checked.")
        return folder
    ct = Archive(cache/"ct","ox","ct",fetch)
    ox_cells.prefetch(ct,origins,opts["workers"])
    if opts["channel"]=="intensity":
        return None
    settings = SimpleNamespace(plan=plan,cache=cache/"ct",dest=folder,
                               atlas=cache/"atlas-v2",install=cache/"winding-install",
                               fetch=False,device=device,model="v2",warm=False,
                               through=None,workers=opts["workers"])
    ox_cells.run(settings)
    return folder


def output_surfaces(folder,sheet,seed,channel,scope):
    valid = np.ones(sheet.domain.shape,bool)
    for name in ("before","after"):
        label = f"ctft-{seed}-{scope}-{channel}-{name}"
        path = folder/label
        xyz = getattr(sheet,name)
        tifxyz.store(path,xyz,valid,sheet.domain.step,level=2,
                     volume="20251211183505",name=label)
        restored = tifxyz.load(path,level=2)
        np.testing.assert_array_equal(restored.points,xyz)
        if not restored.valid.all():
            raise ArithmeticError("Loss of mesh support")
        log("Verified original-volume tifxyz",path.name)


def make_sheet(out,cache,data,plan,correction,domain,opts,fetch,review,contacts):
    seed,scope,channel = (opts[k]for k in ("seed","scope","channel"))
    field,meta,src = ox_sheet.read(plan,seed,correction)
    if meta["channel"]!=channel:
        raise ValueError("Different input channel")
    ck = ox_model.state(data,seed)
    model = ox_model.build(data,ck)
    dr = float(model.get_dr_per_winding().detach())
    mapped = ox_sheet.attach(model.get_slice_to_spiral_transform(),dr,field)
    sheet = sheet_precision.map_sheet(mapped,dr,domain)
    measures = ox_sheet.save(out/"sheet.npz",sheet,src,meta,seed,dr)
    output_surfaces(out/"surfaces",sheet,seed,channel,scope)
    if contacts:
        from gaps.leaf_contacts import compare
        measures["contact_screen"] = compare(sheet)
    write(out/"geometry.json",measures)
    if review:
        parts = dict(rows=3,cols=9,half=(12,32)) if scope=="strip" else {}
        v = ox_volume.CT(cache/"ct",fetch=fetch,keep=192)
        label = f"Oxford FR20  ·  {seed.upper()}  /  {channel}  /  {scope}"
        ox_leaf.build(sheet,out/"review",v,label,**parts)
    return measures


def run(destination,cache,*,seed="s1",scope="strip",channel="band",device="cuda",
        workers=5,threads=2,fetch=False,review=True,contacts=False):
    start = time.monotonic()
    out,cache = check_paths(destination,cache)
    opts = config(seed,scope,channel,device,workers,threads)
    os.environ.setdefault("TORCHDYNAMO_DISABLE","1")
    os.environ.setdefault("VC_DISABLE_NATIVE_SPIRAL_SAMPLING","1")
    os.environ.setdefault("FIT_SPIRAL_TRITON","0")
    import torch
    torch.set_num_threads(threads)
    reuse = cached_bank(cache,opts)
    if opts["device"]=="cuda" and not reuse and not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is needed for this choice. For CPU use --channel intensity.")
    if contacts:
        from gaps.crossing import COMPILED
        if not COMPILED:
            raise RuntimeError("Install numba for the optional contact test")
    times = {}
    def mark(label):
        elapsed = time.monotonic()-start
        times[label] = round(elapsed,2)
        log("Elapsed",label,times[label],"seconds")
    log("Settings",opts)
    data,plan,domain,origins = resources(cache,opts,fetch)
    mark("inputs")
    bank = acquire(cache,plan,opts,origins,fetch)
    mark("measurements")
    pos = coordinates(cache,data,plan,opts)
    mark("positions")
    out.mkdir(exist_ok=False,parents=True)
    if channel=="intensity":
        correction = out/"direct"
        ox_direct.run(plan,pos,seed,cache/"ct",correction,fetch=fetch)
    else:
        correction = out/"band.npz"
        ox_band.run(plan,pos,seed,bank,correction,device=opts["device"])
    mark("fit")
    metrics = make_sheet(out,cache,data,plan,correction,domain,opts,fetch,review,contacts)
    mark("complete")
    info = dict(settings=opts,torch=str(torch.__version__),numpy=np.__version__,
                state=ox_model.STATE[seed],plan=PLANS[scope],regions=len(origins),
                elapsed_seconds=times,sheet=ox_positions.hash_file(out/"sheet.npz"),
                source_level=2,export_level=0,unreviewed=True,review=review,contacts=contacts,
                reused_bank=reuse)
    write(out/"record.json",info)
    if review:
        log("Open",out/"review/review.html")
    log("Unreviewed mesh pair",out/"surfaces","vertices",metrics["vertices"])
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path,help="New output folder, outside the cache")
    p.add_argument("--cache",type=Path,required=True,help="Dedicated local cache for public inputs")
    p.add_argument("--scope",choices=tuple(PLANS),default="strip")
    p.add_argument("--seed",choices=tuple(ox_model.STATE),default="s1")
    p.add_argument("--channel",choices=("band","intensity"),default="band")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda",help="Device used to make the Atlas bank. A complete bank can be read on a CPU.")
    p.add_argument("--workers",type=int,choices=range(1,9),default=5)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--fetch",action="store_true",help="Permit retrieval of external data, code and weights")
    p.add_argument("--no-review",action="store_false",dest="review")
    p.add_argument("--contacts",action="store_true",help="Run the optional mesh contact screen")
    run(**vars(p.parse_args()))


if __name__=="__main__":
    main()
