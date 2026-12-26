"""Private loader for the newer Atlas phasor and orientation checkpoint.

This is a second model, distinct from the v4 surface decoder. Load only
verified source and weights, in a fresh process. The private loader substitutes
a population z-score for the native vc_reader preprocessing dependency.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import types
from urllib.request import Request,urlopen

from . import winding_source as v4

NAME = "wsm_v2_ckpt_025000.pt"
REPO = "scrollprize/winding_surface_model_v2"
RELEASE = "00375ee93f5c7dfdfb1274057b82720e3c5ca010"
SIZE = 1180923201
SHA = "c10f3599a2602764fd7ac61dd05076caa25ef7d4b5e4e6987d2603e524e3e83e"
BASE = Path("atlas-v2")
ROOT = "vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_surface/"
OID = "8133e8bb81ddb8a2f745c5edfb5c6a05cd233c81"


class Normalize:
    def __init__(self,method,*,nonzero,eps):
        if method!="zscore" or eps!=1.e-6:
            raise ValueError("Unexpected normalization")
        self.valid = bool(nonzero)
        self.eps = eps

    def batch(self,x):
        """Population moments per volume in float64. Preserve excluded zeros."""
        import torch
        if x.ndim!=5 or x.shape[1]!=1 or x.dtype!=torch.uint8:
            raise ValueError("Expected batched single-channel uint8 volumes")
        a = x.double()
        dims = (2,3,4)
        if not self.valid:
            variance,mean = torch.var_mean(a,dim=dims,correction=0,keepdim=True)
            return ((a-mean)/variance.sqrt().clamp_min(self.eps)).float()
        valid = x!=0
        count = valid.sum(dim=dims,keepdim=True).clamp_min(1)
        mean = a.sum(dim=dims,keepdim=True)/count
        centered = (a-mean)*valid
        scale = (centered.square().sum(dim=dims,keepdim=True)/count).sqrt()
        return (centered/scale.clamp_min(self.eps)).float()


def leaf(folder,name,oid,download=False):
    target = Path(folder)/"pinned"/name
    if target.is_symlink():
        raise ValueError("Unexpected source link")
    if not target.exists() and download:
        blob = v4.fetch(f"https://raw.githubusercontent.com/ScrollPrize/villa/{v4.PIN}/{ROOT}{name}",2**20)
    else:
        blob = target.read_bytes()
    if hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest()!=oid:
        raise ValueError("Unexpected Atlas source file")
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as f:
            f.write(blob)
    return target,blob


def weights(folder,download=False):
    path = Path(folder)/NAME
    if path.is_symlink():
        raise ValueError("Expected regular checkpoint")
    if download and not path.exists():
        url = f"https://huggingface.co/{REPO}/resolve/{RELEASE}/{NAME}"
        path.parent.mkdir(parents=True,exist_ok=True)
        req = Request(url,headers={"User-Agent":"CTFiberTrace-Study/0.1"})
        with tempfile.TemporaryFile(dir=path.parent) as tmp:
            with urlopen(req,timeout=120) as r:
                if r.status!=200 or int(r.headers.get("Content-Length",SIZE))!=SIZE:
                    raise IOError("Unexpected checkpoint size")
                h = hashlib.sha256()
                while tmp.tell()<=SIZE:
                    block = r.read(2**22)
                    if not block:
                        break
                    h.update(block)
                    tmp.write(block)
                if tmp.tell()!=SIZE or h.hexdigest()!=SHA:
                    raise IOError("Unexpected checkpoint bytes")
            tmp.seek(0)
            with path.open("xb") as out:
                shutil.copyfileobj(tmp,out,2**22)
    with path.open("rb") as f:
        check = hashlib.sha256()
        for block in iter(lambda:f.read(2**22),b""):
            check.update(block)
    if path.stat().st_size!=SIZE or check.hexdigest()!=SHA:
        raise ValueError("Wrong phasor checkpoint")
    return path


def install(folder=BASE,shared=v4.VOLUME,download=False):
    src = v4.sources(shared,download)
    leaf(folder,"model.py",OID,download)
    weights(folder,download)
    return src


def load(folder=BASE,shared=v4.VOLUME,device="cuda"):
    """Adapt the official load_atlas_checkpoint choices to a T4 runtime."""
    import torch
    prefix = ("vesuvius.neural_tracing.winding_models","dinovol_2")
    if any(n==k or n.startswith(k+".") for k in prefix for n in sys.modules):
        raise ValueError("Run in a fresh process")
    source = v4.sources(shared)
    sys.path.insert(0,str(source))
    path,data = leaf(folder,"model.py",OID)
    script = data.decode("utf8")
    token = "from vc_reader import transforms as vc_transforms"
    if script.count(token)!=1:
        raise ValueError("Unexpected reader interface")
    script = script.replace(token,"from delivery import phasor_source as vc_transforms")
    name = "_ctft_atlas_v2_verified"
    module = types.ModuleType(name)
    module.__file__ = str(path.resolve())
    sys.modules[name] = module
    exec(compile(script,module.__file__,"exec"),module.__dict__)
    for tag,item in tuple(sys.modules.items()):
        if any(tag==k or tag.startswith(k+".") for k in prefix):
            p = getattr(item,"__file__",None)
            if p and not Path(p).resolve().is_relative_to(source):
                raise ValueError("Unexpected dependency "+tag)
    ck = torch.load(weights(folder),map_location="cpu",weights_only=True,mmap=True)
    cfg = ck["cfg"]
    if (ck["step"]!=25000 or cfg["side"]!=192 or cfg["pooled_phasor_grid"]!=16
            or cfg["vit_attention_mode"]!="full" or "ct_norm" in cfg or cfg.get("decoder_96_only")):
        raise ValueError("Unsupported Atlas version")
    model = module.AtlasV9Model(init_backbone="none",pooled_phasor_grid=cfg["pooled_phasor_grid"],
                                pooled_phasor_max_turns=cfg["pooled_phasor_max_turns"],
                                vit_attention_mode=cfg["vit_attention_mode"],decoder_96_only=False,
                                ct_norm="zscore")
    state = {k.replace("_orig_mod.","").replace("module.",""):v for k,v in ck["ema_model"].items()}
    if len(state)!=376:
        raise ValueError("Missing EMA weights")
    model.load_state_dict(state,strict=True)
    model.eval().to(device)
    if torch.device(device).type=="cuda" and cfg["channels_last_3d"]:
        model.enable_channels_last_3d()
    print("Atlas v2",len(state),"EMA tensors",sum(k.numel() for k in model.parameters()),flush=True)
    return model


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install",type=Path,default=BASE)
    p.add_argument("--shared",type=Path,default=v4.VOLUME)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--load",choices=("cpu","cuda"))
    a = p.parse_args()
    print(install(a.install,a.shared,a.fetch),SHA,flush=True)
    if a.load:
        load(a.install,a.shared,a.load)
