"""Train the correction network on simulated guide errors in development CT.

No evaluation volumes, validation measurements, actual wrong joins or predicted
test geometry are used. One deterministic subset of trees is omitted from each
development block. The augmentation is procedural and needs no rollout cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.subset import available
from ctfiber import dataset
from ctfiber.geometry import axes, distances, interpolate
from training.aim import conv, Block, dump

from . import refine
from .sections import polylines
from .refine import SIZE, PITCH, DEPTH, PLANES, MARGIN, OUTPUT


class Correction(nn.Module):
    def __init__(self,width=8):
        super().__init__()
        c = width
        s = torch.arange(SIZE,dtype=torch.float32) - (SIZE-1)/2
        r2 = s[:,None]**2+s[None,:]**2
        z = torch.arange(DEPTH,dtype=torch.float32) - MARGIN
        d2 = torch.minimum(z.abs(),(z-PLANES+1).abs())**2
        features = torch.stack([
            torch.exp(-r2/23.).expand(DEPTH,-1,-1),
            torch.exp(-d2[:,None,None]*.35 - r2 * .30),
            ((2*z/(PLANES-1))-1.)[:,None,None].expand(-1,SIZE,SIZE),
        ])
        self.register_buffer("coords",features[None])
        y = s[::2]+.5
        self.register_buffer("plane",torch.stack(torch.meshgrid(y,y,indexing="ij"),-1).reshape(-1,2))
        self.inp = nn.Sequential(conv(4,c,3,(1,2,2)),Block(c))
        self.enc = nn.Sequential(conv(c,c*2,3,2),Block(c*2))
        self.mid = nn.Sequential(conv(c*2,c*3,3,2),Block(c*3),Block(c*3))
        self.up = nn.Sequential(conv(c*5,c*2),Block(c*2))
        self.out = nn.Sequential(conv(c*3,c),Block(c),nn.Conv3d(c,1,1))

    def forward(self, ct):
        x = torch.cat((ct[:,None],self.coords.expand(len(ct),-1,-1,-1,-1)),dim=1)
        x = self.inp(x.contiguous(memory_format=torch.channels_last_3d))
        y = self.enc(x)
        z = self.mid(y)
        y = self.up(torch.cat((y,F.interpolate(z, scale_factor=2.,mode="nearest")),1))
        x = self.out(torch.cat((x,F.interpolate(y,scale_factor=2.,mode="nearest")),1))
        return x[:,0,OUTPUT].flatten(2)


def blocks(archive):
    groups=[]
    for cube in dataset.DEV:
        training, withheld=[],[]
        for key,x in polylines(archive,cube).items():
            t=distances(x)
            if t[-1] >= 59:
                (training if available(cube,key) else withheld).append((x,t))
        if not training or not withheld:
            raise ValueError("Expected development trees in both groups")
        groups.append((dataset.load_cube(archive,cube),training,withheld))
    return groups


def perturb(line,rng):
    """Synthetic initial guide with sparse landmarks and smooth lateral drift."""
    n=17
    s=np.linspace(0.,1.,n)
    arc=distances(line)
    knots=int(rng.choice([2,3,4,5,7],p=[.12,.28,.28,.22,.10]))
    u=np.linspace(0.,1.,knots)
    pivots=interpolate(line,arc,arc[-1]*u)
    guide=interpolate(pivots,u,s)
    # Vary a smooth discrepancy at several spatial frequencies.
    std=rng.choice([.75,1.65,3.0,5.5],p=[.20,.38,.31,.11])
    modes=np.arange(1,5,dtype=float)
    coeff=rng.normal(size=(4,2))*std/(modes[:,None]**1.45)
    frame=axes(line[-1]-line[0])[1:]
    guide+=(np.sin(np.pi*s[:,None]*modes)@coeff)@frame
    if rng.random()<.5:
        shift=rng.uniform(-.75,.75,(2,3))
        guide+=shift[0]*(1-s[:,None])+shift[1]*s[:,None]
    return guide


def example(groups,rng,withheld=False):
    for _ in range(80):
        im,train,val=groups[rng.integers(len(groups))]
        source=val if withheld else train
        x,t=source[rng.integers(len(source))]
        span=rng.uniform(48.,min(196.,t[-1]))
        a=rng.uniform(0.,max(0.,t[-1]-span))
        b=a+span
        start,stop=interpolate(x,t,[a,b])
        if np.linalg.norm(stop-start) < span*.68:
            continue
        line=np.vstack((start,x[(t>a)&(t<b)],stop))
        if rng.random()<.5:
            line=line[::-1].copy()
        guide=perturb(line,rng)
        try:
            c=refine.chart(guide,sigma=rng.uniform(4.,9.))
            c=refine.orient(c,rng.uniform(-np.pi,np.pi),rng.random()<.5,
                            zoom=rng.uniform(.9,1.12))
            label,valid=refine.targets(c,line)
            if valid.sum()<PLANES*.8:
                continue
            patch=refine.sample(im,c)
        except ValueError as exc:
            if "Singular chart" in str(exc) or "No CT contrast" in str(exc):
                continue
            raise
        if rng.random()<.4:
            patch+=rng.normal(size=patch.shape).astype(np.float32)*rng.uniform(.0,.10)
        return patch,label,valid
    raise RuntimeError("Unable to sample a valid training region")


def batch(groups, rng, n, device, withheld=False):
    samples=(example(groups,rng,withheld) for _ in range(n))
    return tuple(torch.as_tensor(np.stack(v),device=device) for v in zip(*samples))


def loss(net, images, y, valid):
    raw=net(images)
    logprob=raw.log_softmax(-1)
    pred=logprob.exp() @ net.plane
    visible=(y.abs().amax(-1) <= SIZE/2.-1.)
    ok=valid & visible
    num=ok.sum().clamp_min(1)
    r2=((net.plane[None,None]-y[:,:,None])**2).sum(-1)
    goal=(-r2/(2*.84**2)).softmax(-1)
    ce=(-(logprob*goal).sum(-1)*ok).sum()/num
    loc=(((pred-y)**2).sum(-1)+.025).sqrt()
    mae=(loc*ok).sum()/num
    presence=F.binary_cross_entropy_with_logits(torch.logsumexp(raw,-1),visible.float(),
                                              reduction="none")
    presence=(presence*valid).sum()/valid.sum().clamp_min(1)
    smooth=F.smooth_l1_loss(pred[:,1:]-pred[:,:-1],y[:,1:]-y[:,:-1],
                           beta=.45,reduction="none").sum(-1)
    vel=(smooth*(ok[:,1:] & ok[:,:-1])).sum()/num
    prior=(y.norm(dim=-1)*ok).sum()/num
    return ce+.44*mae+.55*presence+.28*vel,torch.stack([ce,mae,prior,presence,vel]).detach()


class Predictor:
    def __init__(self,path,device="cpu"):
        self.device=torch.device(device)
        self.net=Correction()
        with np.load(path,allow_pickle=False) as f:
            self.plane=f["plane"]
            self.net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=True)
        self.net.eval().to(device=self.device,memory_format=torch.channels_last_3d)

    @torch.inference_mode()
    def __call__(self,x):
        return self.net(torch.as_tensor(x,device=self.device)).cpu().numpy()


def fit(archive,output,steps,threads,seed,batch_size,report,device):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    device=torch.device(device)
    if device.type=="cpu":
        torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(seed)
    output.mkdir(exist_ok=False,parents=True)
    config=dict(steps=steps,device=str(device),threads=threads,seed=seed,batch_size=batch_size,
                torch=torch.__version__,numpy=np.__version__,report=report,
                volumes=dataset.DEV,voxel_pitch=PITCH,planes=PLANES,width=SIZE)
    (output/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    print("Preparing volumes",flush=True)
    groups=blocks(archive)
    model=Correction().to(device=device,memory_format=torch.channels_last_3d)
    print("Training",sum(a.numel() for a in model.parameters()),"parameters",flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0028,weight_decay=.008)
    schedule=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0028,total_steps=steps,pct_start=.07)
    validation = np.random.default_rng(21598)
    dev=[batch(groups,validation,6,device,True) for _ in range(8)]
    start=time.perf_counter()
    accum=[]
    with (output/"progress.jsonl").open("x",encoding="utf-8",newline="\n") as f:
        for step in range(1,steps+1):
            x=batch(groups,rng,batch_size,device)
            optimizer.zero_grad(set_to_none=True)
            obj,metrics=loss(model,*x)
            obj.backward()
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            accum.append(metrics.cpu().numpy())
            if step in (1,10,steps) or step%report==0:
                model.eval()
                with torch.inference_mode():
                    val=torch.stack([loss(model,*z)[1] for z in dev]).mean(0).cpu().numpy()
                model.train()
                avg=np.mean(accum,0)
                row=dict(step=step,train=avg.astype(float).round(6).tolist(),
                         val=val.astype(float).round(6).tolist(),gradient=round(float(gn),5),
                         elapsed=round(time.perf_counter()-start,2))
                f.write(json.dumps(row,allow_nan=False)+"\n")
                f.flush()
                accum.clear()
                print(step,"train",round(row["train"][1],3),"dev",round(row["val"][1],3),
                      "prior",round(row["val"][2],3),"s",row["elapsed"],flush=True)
            if step in (500,2000,5000,9000,14000) and step<steps:
                dump(model,output/f"correct-{step}.npz")
    sha=dump(model,output/"correct.npz")
    (output/"correct.sha256").write_text(sha+"  correct.npz\n",encoding="utf-8")
    print(sha,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--steps",type=int,default=18000)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--seed",type=int,default=73481)
    p.add_argument("--batch-size",type=int,default=6)
    p.add_argument("--report",type=int,default=250)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    fit(**vars(p.parse_args()))
