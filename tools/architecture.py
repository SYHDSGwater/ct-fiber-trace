"""Training-only definition of the compact bridge model. Inference uses NumPy."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ctfiber.geometry import interpolate
from ctfiber.learned import PAD

D = 32
W = 24
TICKS = np.linspace(0.0, 1.0, D)


def target(poly, base, f):
    p, q = poly[0], poly[-1]
    t = (poly - p) @ (q - p) / np.sum((q - p) ** 2)
    ids = np.argsort(t)
    ref = interpolate(poly[ids], t[ids], TICKS)
    yz = (ref - base) @ f.T / np.sum(f[0] ** 2)
    yz[[0, -1]] = 0.0
    return yz.astype(np.float32)


def conv(c, n, k=3, s=1):
    return nn.Sequential(
        nn.Conv3d(c, n, k, s, k // 2, bias=False), nn.BatchNorm3d(n), nn.SiLU(inplace=True)
    )


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(
            conv(c, c), nn.Conv3d(c, c, 3, 1, 1, bias=False), nn.BatchNorm3d(c)
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class Net(nn.Module):
    def __init__(self, c=8):
        super().__init__()
        t = torch.arange(-PAD, D + PAD).float()
        r = torch.linspace(-1.0, 1.0, W)
        u = r[:, None] ** 2 + r[None, :] ** 2
        h = torch.minimum(t.abs(), (D - 1 - t).abs())
        coords = torch.stack(
            [
                torch.exp(-u * 8).expand(len(t), -1, -1),
                torch.exp(-((h / 2.0) ** 2))[:, None, None] * torch.exp(-u * 24.0),
            ]
        )
        self.register_buffer("coords", coords[None])
        h = torch.linspace(-1.0, 1.0, W // 2)
        self.register_buffer(
            "plane", torch.stack(torch.meshgrid(h, h, indexing="ij"), -1).reshape(-1, 2)
        )
        self.inp = nn.Sequential(conv(3, c, 3, (1, 2, 2)), Block(c))
        self.enc = nn.Sequential(conv(c, c * 2, 3, 2), Block(c * 2))
        self.mid = nn.Sequential(conv(c * 2, c * 3, 3, 2), Block(c * 3), Block(c * 3))
        self.judge = nn.Sequential(
            nn.Conv3d(3 * c, 2 * c, 3, padding=(1, 0, 0), bias=False),
            nn.BatchNorm3d(2 * c),
            nn.SiLU(),
            nn.Conv3d(2 * c, 1, 1),
        )
        self.up = nn.Sequential(conv(c * 5, c * 2), Block(c * 2))
        self.out = nn.Sequential(conv(c * 3, c), Block(c), nn.Conv3d(c, 1, 1))

    def forward(self, b):
        x = torch.cat([b[:, None], self.coords.expand(len(b), -1, -1, -1, -1)], 1).contiguous(
            memory_format=torch.channels_last_3d
        )
        x = self.inp(x)
        y = self.enc(x)
        z = self.mid(y)
        score = self.judge(z).mean((1, 2, 3, 4))
        r = self.up(torch.cat([y, F.interpolate(z, scale_factor=2, mode="nearest")], 1))
        a = self.out(torch.cat([x, F.interpolate(r, scale_factor=2, mode="nearest")], 1)).flatten(
            3
        )[:, 0, PAD:-PAD]
        probs = a.softmax(dim=-1)
        yz = probs @ self.plane
        return yz, a, score


def objective(net, x, y, alpha):
    m = len(y)
    pred, a, score = net(x)
    pred = pred[:m]
    a = a[:m]
    d2 = ((net.plane[None, None] - y[:, :, None]) ** 2).sum(-1)
    tar = (-d2 / (2 * 0.085**2)).softmax(-1)
    ce = -(tar * a.log_softmax(dim=-1)).sum(-1).mean()
    reg = torch.sqrt(((y - pred) ** 2).sum(-1) + 0.0003).mean()
    vel = F.smooth_l1_loss(pred[:, 1:] - pred[:, :-1], y[:, 1:] - y[:, :-1], beta=0.03)
    if len(score) > m:
        cls = 0.5 * (F.softplus(-score[:m]).mean() + F.softplus(score[m:]).mean())
        acc = 0.5 * ((score[:m] > 0).float().mean() + (score[m:] < 0).float().mean())
    else:
        cls = acc = score.new_zeros(())
    return ce + 7.0 * reg + vel * 3.0 + alpha * cls, torch.stack((reg, cls, acc)).detach()
