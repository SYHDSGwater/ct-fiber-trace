"""Fetch the winding branch of the official v4 model into a new private folder.

One ~1.95 GB file and the inference dependencies from a fixed Villa checkout.
Run in a fresh Python process. This is separate from the directed CT follower.
The patch-grower package initializer needs a native export library. It is
unnecessary for the winding branch, so this leaf is a namespace package.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.request import Request,urlopen
from .current_source import PIN,fetch


REF = Path(__file__).resolve().parents[1]/"winding-reference.json"
HASH = "ce37865aadc6539fdeaca16c8a0db03276bb877dcdc1ee2e3333c7e76fca195f"
FILE = "atlas_joint_192_v4_step9000.pt"
REV = "dcd02fe36a8dcc9bdda35c8b0b70106681e73992"
SIZE = 1945523111
SHA = "812916b7b79d3755b71c7185bc6e80f5b454dcc01baed17cad4da55a0db8afb9"
REMOTE = f"https://huggingface.co/scrollprize/winding_surface_model/resolve/{REV}/{FILE}"
VOLUME = Path("winding-install")


def sources(folder,download=False):
    raw = REF.read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(raw).hexdigest()!=HASH:
        raise ValueError("Change in manifest")
    table = json.loads(raw)
    base = (Path(folder)/"src").resolve()
    if table["source"]!=PIN or len(table["files"])!=17:
        raise ValueError("Wrong version")
    def verify(item):
        name,oid = item
        path = base/name.removeprefix("dinovol/").removeprefix("vesuvius/src/")
        if (not path.resolve().is_relative_to(base) or path.is_symlink() or
                path.suffix!=".py" or not name.startswith(("dinovol/","vesuvius/src/"))):
            raise ValueError("Source path")
        if path.exists() or not download:
            data = path.read_bytes()
        else:
            data = fetch(f"https://raw.githubusercontent.com/ScrollPrize/villa/{PIN}/{name}",2**20)
        blob = b"blob "+str(len(data)).encode()+b"\0"+data
        if hashlib.sha1(blob).hexdigest()!=oid:
            raise ValueError("Unexpected source bytes in "+name)
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
        return path
    with ThreadPoolExecutor(max_workers=4) as pool:
        names = set(pool.map(verify,table["files"].items()))
    found = {p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    if found!=names:
        raise ValueError("Use an isolated source tree")
    return base


def download_weights(path):
    req = Request(REMOTE,headers={"User-Agent":"CTFiberTrace-Study/0.1"})
    for retry in range(4):
        try:
            with tempfile.TemporaryFile(dir=path.parent) as f:
                with urlopen(req,timeout=90) as response:
                    if response.status!=200 or int(response.headers.get("Content-Length",SIZE))!=SIZE:
                        raise IOError("Unexpected response")
                    h = hashlib.sha256()
                    while f.tell()<=SIZE:
                        data = response.read(2**22)
                        if not data:
                            break
                        h.update(data)
                        f.write(data)
                        if f.tell()%(2**28)==0:
                            print("Downloaded",f.tell()//2**20,"MiB",flush=True)
                if f.tell()!=SIZE or h.hexdigest()!=SHA:
                    raise IOError("Invalid winding checkpoint")
                f.seek(0)
                with path.open("xb") as out:
                    shutil.copyfileobj(f,out,length=2**22)
            return
        except OSError:
            if retry==3 or path.exists():
                raise
            time.sleep(2**retry)


def weights(folder,download=False):
    path = Path(folder)/FILE
    if path.is_symlink():
        raise ValueError("Use a regular file")
    if download and not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        download_weights(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**22),b""):
            h.update(b)
    if path.stat().st_size!=SIZE or h.hexdigest()!=SHA:
        raise ValueError("Wrong checkpoint")
    return path


def load(folder=VOLUME,device="cuda"):
    """Use the official v4 winding network and EMA, without starting the grower."""
    import torch
    src = sources(folder)
    file = weights(folder)
    qualified = ("vesuvius.neural_tracing.winding_models","dinovol_2")
    if any(n==k or n.startswith(k+".") for k in qualified for n in sys.modules):
        raise ValueError("Run in a fresh process")
    sys.path.insert(0,str(src))
    from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.winding_model import AtlasWindingModel
    for name,module in tuple(sys.modules.items()):
        if not any(name==k or name.startswith(k+".") for k in qualified):
            continue
        p = getattr(module,"__file__",None)
        if p and not Path(p).resolve().is_relative_to(src):
            raise ValueError("Unexpected module "+name)
    ck = torch.load(file,map_location="cpu",weights_only=True,mmap=True)
    meta = ck["cfg"]
    if ck["step"]!=9000 or meta["side"]!=192 or meta["embed_dim"]!=32:
        raise ValueError("Unexpected weights")
    model = AtlasWindingModel(embed_dim=32,grad_checkpointing=False,pretrained=False,
                                token_refine_dilations=tuple(meta["token_refine_dilations"]),
                                half_res_winding_heads=bool(meta["half_res_winding_heads"]))
    def winding(params):
        return {k.removeprefix("winding."):v for key,v in params.items()
                if (k:=key.replace("_orig_mod.","")).startswith("winding.")}
    model.load_state_dict(winding(ck["model"]),strict=True)
    state = dict(model.named_parameters())
    average = winding(ck["ema"])
    if not average:
        raise ValueError("No EMA")
    with torch.no_grad():
        for name,value in average.items():
            if name not in state or value.shape!=state[name].shape:
                raise ValueError("Unmatched EMA parameter")
            state[name].copy_(value)
    print("Winding",len(average),"EMA parameters of",len(state),flush=True)
    model.eval().to(device)
    if torch.device(device).type=="cuda":
        model.enable_channels_last_3d()
    return model


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install",type=Path,default=VOLUME)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--load",choices=("cpu","cuda"))
    a = p.parse_args()
    print("Source",sources(a.install,a.fetch),flush=True)
    print("Weights",weights(a.install,a.fetch).name,SHA,flush=True)
    if a.load:
        model = load(a.install,a.load)
        print("Ready",sum(v.numel() for v in model.parameters()),flush=True)
