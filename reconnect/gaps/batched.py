"""Batch both cap sampling and the heading network on one resident CT crop.

This optional PyTorch implementation accepts a bounded dense crop. A full
scroll must be tiled before use. The small geometry arrays stay on the CPU,
where they can share the original independent readout and interpolation code.
"""

from __future__ import annotations

import math

import numpy as np

from ctfiber.geometry import axes, distances, interpolate
from filament.advance import readout
from filament.cap import D, W, TEMPLATE
from filament.runtime import arrays


def rotations(views):
    """The four orientations of the established continuation model."""
    if views not in (1, 2, 4, 8):
        raise ValueError("Use 1, 2, 4 or 8 views")
    rot = []
    for angle, mirror in zip([0, 1, -2, 3, 4, -3, 2, -1][:views],
                             [False, True, True, False, True, False, False, True]):
        c, s = math.cos(angle * np.pi/4), math.sin(angle * np.pi/4)
        d = -1 if mirror else 1
        rot.append([[1., 0, 0], [0, d*c, d*s], [0, -s, c]])
    return np.array(rot)


class Dense:
    """Keep one region and the frozen net resident across many requests."""

    def __init__(self, volume, device="cuda", *, batch_size=12, views=4):
        import torch
        from training.aim import Aim

        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Use cpu or cuda")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("No CUDA device. Pass device='cpu' to run on the host.")
        self.rot = rotations(views)
        self.views = views
        if type(batch_size) is not int or not 1 <= batch_size <= 64:
            raise ValueError("Use a batch size from 1 to 64")
        self.batch_size = batch_size
        self.shape = np.asarray(volume.shape, dtype=int)
        if (self.shape.shape != (3,) or np.any(self.shape < 2) or
                math.prod(self.shape.tolist()) > 640**3):
            raise ValueError("Pass a dense 3D CT region of at most 640³ voxels")
        if not isinstance(volume, np.ndarray) or volume.dtype.kind not in "uif":
            raise TypeError("Use a dense real NumPy array in ZYX order")
        if not np.all(np.isfinite(volume)):
            raise ValueError("CT contains nonfinite samples")
        state = arrays("aim")
        self.plane = state["plane"]
        self.net = Aim()
        self.net.load_state_dict({k: torch.from_numpy(x) for k, x in state.items()}, strict=True)
        self.net.eval().to(device=self.device, memory_format=torch.channels_last_3d)
        self.ct = torch.as_tensor(np.ascontiguousarray(volume), device=self.device,
                                  dtype=torch.float32)[None, None]
        self.grid = torch.as_tensor(TEMPLATE, device=self.device).reshape(-1,3)
        self.factor = torch.tensor(2./(self.shape-1), dtype=torch.float32, device=self.device)

    def headings(self, pairs):
        """One small host transfer for all heatmaps of all views in a batch."""
        import torch
        from torch.nn.functional import grid_sample

        if not 1 <= len(pairs) <= self.batch_size:
            raise ValueError("Request exceeds the heading batch")
        bases = np.stack([axes(p-a) for a,p in pairs])[:,None] @ np.eye(3)
        frames = self.rot[None] @ bases
        with torch.inference_mode():
            mat = torch.as_tensor(frames.reshape(-1,3,3), device=self.device, dtype=torch.float32)
            center = torch.as_tensor(np.repeat(pairs[:,1],self.views,axis=0),
                                     device=self.device,dtype=torch.float32)
            # One 5-D input and a stack of query planes. grid_sample uses XYZ.
            xyz = self.grid @ mat
            xyz.add_(center[:,None]).mul_(self.factor).sub_(1.)
            coords = xyz.reshape(1,-1,W,W,3).flip(-1)
            patch = grid_sample(self.ct, coords, align_corners=True, mode="bilinear",
                                padding_mode="border").reshape(-1,D,W,W)
            deviation, mean = torch.std_mean(patch, dim=(1,2,3), correction=0, keepdim=True)
            patch = (patch - mean) / deviation.clamp(min=1.e-5)
            output = self.net(patch.clamp_(-3., 3.))
            score = output.reshape(len(pairs), self.views, *output.shape[1:]).cpu().numpy()
            sd = deviation.reshape(len(pairs), self.views).cpu().numpy()
        if not (np.isfinite(score).all() and np.isfinite(sd).all()):
            raise ArithmeticError("Nonfinite batched forecast")
        return score, frames, sd

    def predict(self, ends, distance, step=24):
        ends = np.asarray(ends, float)
        if (ends.ndim != 3 or ends.shape[1:] != (2,3) or not np.isfinite(ends).all() or
                np.any(ends < 0) or np.any(ends > self.shape-1) or
                np.any(np.linalg.norm(ends[:, 1]-ends[:, 0], axis=1) < 0.25)):
            raise ValueError("Expected in-volume old and current marks (N,2,3)")
        if not 4 <= distance <= 768 or step not in (12, 16, 24, 32):
            raise ValueError("Invalid prediction distance or step")
        samples = np.arange(0, math.ceil(distance/2)+1) * 2
        tracks = np.empty((len(ends),len(samples),6),np.float32)
        valid = np.zeros(len(ends),np.float32)
        for start in range(0,len(ends),self.batch_size):
            batch = ends[start:start+self.batch_size]
            paths = [line.copy() for line in batch]
            signals = [[np.zeros((1,3))] for _ in batch]
            live = np.arange(len(batch))
            pairs = batch.copy()
            for _ in range(math.ceil(distance/step)):
                if not len(live):
                    break
                scores,frames,sd = self.headings(pairs[live])
                new_live = []
                for pos,i in enumerate(live):
                    if sd[pos].min() <= 1.e-5:
                        continue
                    data = scores[pos], frames[pos], self.plane, pairs[i,1], sd[pos]
                    points,spread,between,lost,_ = readout(data,k=self.views)
                    q = points[1:1+step//2]
                    m = int(np.cumprod(((q>=0)&(q<=self.shape-1)).all(1)).sum())
                    if m:
                        paths[i] = np.vstack((paths[i],q[:m]))
                        signals[i].append(np.stack([spread,between,lost],axis=1)[:m])
                    if m == len(q):
                        arc = distances(paths[i])
                        if arc[-1]-arc[1] < samples[-1]:
                            pairs[i] = interpolate(paths[i],arc,[arc[-1]-24.,arc[-1]])
                            new_live.append(i)
                live = np.asarray(new_live, dtype=int)
            for i,(line,values) in enumerate(zip(paths,signals)):
                arc = distances(line[1:])
                signal = np.vstack(values)
                if len(signal)>1:
                    signal[0]=signal[1]
                tracks[start+i]=interpolate(np.hstack([line[1:],signal]),arc,samples)
                valid[start+i]=min(arc[-1],float(samples[-1]))
        return tracks, valid
