"""Use the surface decoder of the same v4 checkpoint as a comparison.

Only the two additional pinned Python leaves are fetched. As for the
winding-only model, keep all upstream software and weights local.
"""
from __future__ import annotations
import argparse
from hashlib import sha1
from pathlib import Path
import sys

from . import winding_source as w

ROOT = "vesuvius/src/vesuvius/neural_tracing/winding_models/legacy/winding_surface_v4/"
SOURCES = {"geometry.py":"ee548eda099a75789b1719e596d53650006fa37d",
           "surface_model.py":"8c4bc6b6fdee2a98719f547a63d8be2160b63d11"}


def sources(folder,download=False):
    base = (Path(folder)/"decoder").resolve()
    for name,oid in SOURCES.items():
        f = base/name
        if f.is_symlink():
            raise ValueError("Require regular source files")
        if f.exists() or not download:
            raw = f.read_bytes()
        else:
            raw = w.fetch(f"https://raw.githubusercontent.com/ScrollPrize/villa/{w.PIN}/{ROOT}{name}",2**20)
        if sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=oid:
            raise ValueError("Unexpected upstream bytes in "+name)
        if not f.exists():
            base.mkdir(parents=True,exist_ok=True)
            with f.open("xb") as out:
                out.write(raw)
    found = {p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    if found!={base/k for k in SOURCES}:
        raise ValueError("Unexpected files in decoder directory")
    return base


def config(meta,state):
    """Constructor for the public joint v4 step 9000 release."""
    from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.surface_model import AtlasSurfaceModel
    if (meta["side"]!=192 or meta["fine_grid"]!=49 or meta["embed_dim"]!=32
            or meta.get("surface_decoder_mode","transformer")!="transformer"):
        raise ValueError("Wrong checkpoint family")
    flags = ("coarse_grid","fine_grid","spacing","refine_channels","embed_dim",
             "half_res_winding_heads","use_local_normal_input","use_local_refine_frame",
             "detach_physical_heads_for_surface","use_pooled_kv_deformable",
             "use_cross_sheet_attn","cross_sheet_pool_grid","coarse_span_scale")
    kwargs = {k:meta[k] for k in flags}
    for k in ("refine_caps","refine_dilations","token_refine_dilations"):
        kwargs[k] = tuple(meta[k])
    kwargs["refine_radii"] = tuple(tuple(r) for r in meta["refine_radii"])
    mode = meta.get("winding_head_mode")
    if mode is None and any(k.startswith("winding.winding_stem.") for k in state):
        mode = "half_res_fuse"
    return AtlasSurfaceModel(pretrained_atlas=False,freeze_encoder=True,
                             dim=meta["surface_dim"],num_layers=meta["surface_layers"],
                             heads=meta["surface_heads"],winding_head_mode=mode,
                             coarse_dphi_sigma=meta.get("coarse_dphi_sigma",.35),
                             refine_final_dphi_scale=meta.get("refine_final_dphi_scale",1.),
                             **kwargs)


def load(folder=w.VOLUME,device="cuda"):
    import torch
    base = sources(folder)
    src = w.sources(folder)
    file = w.weights(folder)
    qualified = ("vesuvius.neural_tracing.winding_models","dinovol_2")
    if any(n==k or n.startswith(k+".") for k in qualified for n in sys.modules):
        raise ValueError("Run in a fresh process")
    sys.path.insert(0,str(src))
    from vesuvius.neural_tracing.winding_models.legacy import winding_surface_v4
    winding_surface_v4.__path__.append(str(base))
    ck = torch.load(file,map_location="cpu",mmap=True,weights_only=True)
    if ck["step"]!=9000:
        raise ValueError("Unexpected training step")
    def retired(key):
        return key.startswith(("coarse_valid.","refine_valid."))
    def tensors(key):
        return {name:v for k,v in ck[key].items()
                if not retired(name:=k.replace("_orig_mod.",""))}
    state = tensors("model")
    model = config(ck["cfg"],state)
    for name,module in tuple(sys.modules.items()):
        if any(name==k or name.startswith(k+".") for k in qualified):
            p = getattr(module,"__file__",None)
            if p and not any(Path(p).resolve().is_relative_to(t) for t in (src,base)):
                raise ValueError("Unexpected module "+name)
    model.load_state_dict(state,strict=True)
    params = dict(model.named_parameters())
    average = tensors("ema")
    with torch.no_grad():
        for k,v in average.items():
            if k not in params or params[k].shape!=v.shape:
                raise ValueError("Unknown EMA key "+k)
            params[k].copy_(v)
    print("Surface EMA",len(average),"of",len(params),flush=True)
    model.eval().to(device)
    if torch.device(device).type=="cuda":
        model.winding.enable_channels_last_3d()
    return model


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--install",type=Path,default=w.VOLUME)
    parser.add_argument("--load",choices=["cpu","cuda"])
    a = parser.parse_args()
    print("Decoder",sources(a.install,a.fetch),flush=True)
    if a.load:
        print("Full model",sum(v.numel() for v in load(a.install,a.load).parameters()))
