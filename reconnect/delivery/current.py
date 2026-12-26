"""Blinded transfer comparison with Villa's published directed fiber follower.

Use the upstream EMA, frame network, observation builder, crop grid geometry,
policy and trace loop. Replace remote-store access with trilinear reads from
a supplied dense crop on the GPU. Never supply opposite candidates or labels.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import ModuleType
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from ctfiber import dataset
from ctfiber.geometry import unit,distances,interpolate
from gaps.sections import panels
from . import current_source as src

DEVICE='cuda'


def unsupported(*a,**kw):
    raise NotImplementedError("This comparison supports only dense GPU crop inference")


def import_surface():
    """Declare unavailable training-only dependencies. Fail on actual invocation.

    No external CT reads, native augmentation or training utilities are needed.
    All CT reads use the injected GPU crop functions below.
    """
    from importlib.util import find_spec
    if "vc_reader" in sys.modules or find_spec("vc_reader") is not None:
        return
    class Inactive:
        def __init__(self,*a,**kw):
            pass
        __call__=batch=unsupported
    base=ModuleType("vc_reader")
    base.__path__=[]
    sys.modules["vc_reader"]=base
    for suffix in ("reader","cuda","transforms","torch"):
        module=ModuleType("vc_reader."+suffix)
        sys.modules[module.__name__]=module
        setattr(base,suffix,module)
    base.reader.ZarrReader=Inactive
    base.reader.open_zarr=unsupported
    base.cuda.is_available=lambda:False
    base.torch.sample_array=unsupported
    base.transforms.Normalize=Inactive


class DenseCrop:
    """Same ZYX axes, XYZ indexing for grid_sample and zero fill outside."""
    def __init__(self,volume):
        if volume.dtype!=np.uint8 or volume.ndim!=3:
            raise TypeError("Expected uint8 ZYX")
        self.dtype=volume.dtype
        self.shape=volume.shape
        self.ct=torch.as_tensor(np.ascontiguousarray(volume),device=DEVICE,dtype=torch.float32)[None,None]
        self.ext=(np.array(self.shape,dtype=float)-1.)/2.

    def affine(self,size,origins,axes):
        # affine_grid maps normalized output XYZ to normalized input XYZ.
        half=(np.asarray(size)-1)/2.
        mid=origins+(axes@half)
        scale=axes*half[None,None,:]/self.ext[None,:,None]
        shift=mid/self.ext-1.
        theta=np.concatenate([scale[:,::-1,::-1],shift[:,::-1,None]],axis=2)
        theta=torch.as_tensor(theta,dtype=torch.float32,device=self.ct.device)
        n=len(origins)
        grid=F.affine_grid(theta,(n,1,*size),align_corners=True)
        result=F.grid_sample(self.ct,grid.view(1,-1,*size[1:],3),mode="bilinear",
                             padding_mode="zeros",align_corners=True)
        return result.view(n,1,*size)

    def patches(self,items,ct,spec,crop):
        from vesuvius.neural_tracing.tracers.shared.crop_sampling.crops import crop_grids
        from vesuvius.neural_tracing.tracers.shared.crop_sampling.normalization import ZSCORE_EPSILON
        if spec.ct_normalization["method"]!="crop_zscore_v1":
            raise ValueError("Unknown normalization")
        size,origins,axes=crop_grids(items,crop,spec.input_scale)
        x=self.affine(size,origins,axes)/255.
        sd,mu=torch.std_mean(x,dim=(2,3,4),correction=0,keepdim=True)
        return (x-mu)/sd.clamp_min(ZSCORE_EPSILON)


def test_affine():
    from scipy.ndimage import affine_transform
    v=np.random.default_rng(227).integers(0,256,(32,48,64),dtype=np.uint8)
    size=(17,21,26)
    origins=np.array([[-1.7,5.,11.],[20.1,33.,4.2]])
    axes=np.array([[[1.,.2,0.],[0.,.7,-.3],[.2,-.1,1.5]],
                   [[.7,-.5,0.],[.2,.9,.4],[.2,1.,.2]]])
    want=np.stack([affine_transform(v.astype(float),a,offset=o,output_shape=size,
                     order=1,mode="grid-constant",cval=0.) for a,o in zip(axes,origins)])
    got=DenseCrop(v).affine(size,origins,axes)[:,0].cpu().numpy()
    err=np.abs(got-want)
    print("Affine parity 0..255 scale",float(err.max()),float(err.mean()),flush=True)
    if err.max()>.012:
        raise AssertionError("Affine reader mismatch")


def verified_load():
    from vesuvius.neural_tracing.tracers.models.checkpoint import load_checkpoint
    from vesuvius.neural_tracing.tracers.shared.policy import checkpoint_policy
    from vesuvius.neural_tracing.tracers.fibers.tracing.trace import TraceParams
    head=src.verify_model("heading_model.pt")
    model,crop,n,spec,ck=load_checkpoint(src.verify_model("last.pt"),device=DEVICE)
    if (model.cfg.frame_checkpoint_sha256!=src.MODELS["heading_model.pt"][1] or
            spec.input_scale!=2 or spec.ct_level!=2):
        raise ValueError("Unexpected model provenance or resolution")
    model.cfg.frame_checkpoint=str(head)
    policy=checkpoint_policy(ck,model.cfg)
    print("Policy",policy.to_dict(),"scale",spec.input_scale,flush=True)
    params=TraceParams.from_policy(policy,max_len=100.,precision="fp32",seed=0,refit_retry=False)
    return model,crop,n,spec,params


class Follower:
    def __init__(self,volume,network):
        from vesuvius.neural_tracing.tracers.fibers.tracing.trace import FiberTracer
        from vesuvius.neural_tracing.tracers.fibers.heading_model.model import HeadingPredictor
        import copy
        model,crop,n,spec,params=network
        self.ratio=spec.input_scale
        self.data=DenseCrop(volume)
        self.tracer=FiberTracer(model,self.data,spec,crop,n,params,device=DEVICE)
        self.tracer.observations.crop_images=self.data.patches
        if self.tracer.frame_predictor is None:
            raise ValueError("Expected learned frame model")
        self.tracer.frame_predictor=HeadingPredictor(
            copy.deepcopy(self.tracer.frame_predictor.model),DEVICE,self.data.patches)

    @torch.inference_mode()
    def predict(self,stubs,limit,families=None,batch=12):
        t0=time.perf_counter()
        self.tracer.p=replace(self.tracer.p,max_len=limit/self.ratio)
        goals=stubs[:,1,::-1]/self.ratio
        heading=unit(stubs[:,1]-stubs[:,0])[:,::-1].copy()
        if families is None:
            families=np.where(np.abs(heading[:,2])>=np.sqrt(.5),"V","H").tolist()
        answers=[]
        for start in range(0,len(stubs),batch):
            sl=slice(start,start+batch)
            paths,reasons=self.tracer.trace(goals[sl].copy(),heading[sl].copy(),
                                           families=list(families[sl]))
            for path,reason in zip(paths,reasons):
                line=np.asarray(path,float).reshape(-1,3)[:,::-1]*self.ratio
                if not len(line) or not np.all(np.isfinite(line)):
                    raise RuntimeError("Invalid prediction")
                if np.linalg.norm(line[0]-stubs[len(answers),1])>1e-3:
                    raise RuntimeError("Unexpected seed")
                answers.append((line,str(reason)))
            if start==0 or (start+batch)%(batch*12)==0:
                print("batch",len(answers),len(stubs),round(time.perf_counter()-t0,1),flush=True)
        if len(answers)!=len(stubs):
            raise ValueError("Missing outcomes")
        return answers

    def close(self):
        self.tracer.close()


def resample(stubs,answers,limit):
    samples=np.arange(0,limit+1,2)
    curves=np.zeros((len(stubs),len(samples),6),dtype=np.float32)
    valid=np.zeros(len(stubs),dtype=np.float32)
    reasons=[]
    for k,(path,reason) in enumerate(answers):
        d=distances(path)
        curves[k,:,:3]=interpolate(path,d,samples)
        valid[k]=min(d[-1],limit)
        reasons.append(reason)
    return curves,valid,reasons


def main(args):
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    global DEVICE
    DEVICE=args.device
    torch.set_num_threads(args.threads)
    src.prepare(args.manifest)
    import_surface()
    test_affine()
    model=verified_load()
    arch=Path(args.archive)
    if args.mode=="probe":
        cube=dataset.DEV[0]
        p=next(panels(arch,[cube],[64]))
        engine=Follower(dataset.load_cube(arch,cube),model)
        trials=engine.predict(p.left[:10],152)
        print("DEV",len(trials),"valid",sum(len(q)>1 for q,_ in trials),flush=True)
        engine.close()
        return
    root=Path(args.dest)
    root.mkdir(exist_ok=True)
    start=time.perf_counter()
    items=[]
    for idx in args.indices:
        cube=dataset.TEST[idx]
        engine=Follower(dataset.load_cube(arch,cube),model)
        for p in panels(arch,[cube],[64,128]):
            dest=root/(p.key+".npz")
            ids=p.ids[0]+p.ids[1]
            items.append(dest)
            ends=np.concatenate((p.left,p.right))
            if dest.exists():
                with np.load(dest,allow_pickle=False) as z:
                    if not (np.array_equal(z["ids"],ids) and np.allclose(z["ends"],ends)
                            and str(z["pin"])==src.PIN):
                        raise ValueError("Mismatch on resume")
                continue
            t=time.perf_counter()
            limit=2*p.width+24
            answers=engine.predict(ends,limit,batch=args.batch)
            tracks,valid,reasons=resample(ends,answers,limit)
            with dest.open("xb") as f:
                np.savez(f,ids=ids,ends=ends,track=tracks,valid=valid,reasons=np.array(reasons),
                         pin=src.PIN,hf=src.HF,seconds=time.perf_counter()-t)
            print(p.key,len(ends),round(time.perf_counter()-start,1),flush=True)
        engine.close()
        del engine
    final=root.with_suffix(".zip")
    with zipfile.ZipFile(final,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p in items:
            z.write(p,p.name)
    with final.open("rb") as b:
        print(final,final.stat().st_size,hashlib.file_digest(b,"sha256").hexdigest(),flush=True)


def safe_main(args):
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]="1"
    mc=np.core.multiarray
    alias=[] if mc._reconstruct.__module__=="numpy._core.multiarray" else [(mc._reconstruct,"numpy._core.multiarray._reconstruct")]
    with torch.serialization.safe_globals([mc._reconstruct,*alias,np.ndarray,np.dtype,
        *[type(np.dtype(k)) for k in (np.uint32,np.int32,np.int64,np.uint8,np.float32,np.float64)]]):
        main(args)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["probe","predict"])
    p.add_argument("--manifest",default="/tracer-d21.json")
    p.add_argument("--dest",default="follower")
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--indices",type=int,nargs="+",default=list(range(len(dataset.TEST))))
    p.add_argument("--archive",default="fiber-skeletons.zip")
    safe_main(p.parse_args())
