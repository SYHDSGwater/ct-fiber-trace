"""Experimental next-point prediction in a CT scan, from two earlier clicks only."""

from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tools.alternatives import read_paths
from ctfiber import dataset
from ctfiber.geometry import distances, interpolate
from filament.cap import D, W, SEED, PITCH, AHEAD, RANGE, SCALE, view
from bench.subset import available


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


def exits(line, origin, radii):
    """First intersection with each sphere along an ordered annotation."""
    d = line - origin
    ds = np.linalg.norm(d, axis=1)
    if ds[0] >= radii.min():
        raise ValueError("Start must be strictly inside")
    idx = np.searchsorted(np.maximum.accumulate(ds), radii, side="left")
    exact = idx < len(ds)
    i = idx.clip(1, len(ds) - 1)
    a, b = d[i - 1], d[i] - d[i - 1]
    u = (a * b).sum(-1)
    v = (b * b).sum(-1)
    disc = u * u + v * (radii**2 - (a * a).sum(-1))
    f = np.clip((-u + np.sqrt(np.maximum(0, disc))) / np.maximum(v, 1.0e-8), 0.0, 1.0)
    return a + f[:, None] * b, exact


def material(archive, hold):
    groups = []
    for cube in dataset.DEV:
        paths = read_paths(dataset.raw_bytes(archive, cube, "nml"), cube)
        pairs = []
        for key, x in paths.items():
            if hold and not available(cube, key):
                continue
            arc = distances(x)
            if arc[-1] >= 92.0:
                pairs.append((x, arc))
        groups.append((dataset.load_cube(archive, cube), pairs))
        print(cube, len(pairs), flush=True)
    return groups


def sample(groups, rng):
    for _ in range(80):
        img, lines = groups[rng.integers(len(groups))]
        x, d = lines[rng.integers(len(lines))]
        if rng.random() < 0.5:
            x, d = x[::-1], d[-1] - d[::-1]
        lead = rng.uniform(18.0, 30.0)
        t = rng.uniform(lead, max(lead, d[-1] - rng.uniform(61.0, 82.0)))
        old, p = interpolate(x, d, [t - lead, t])
        if np.linalg.norm(p - old) < 8.0:
            continue
        line = np.vstack([p, x[d > t]])
        if rng.random() < 0.35:
            p = p + rng.uniform(-0.65, 0.65, 3)
            old = old + rng.uniform(-0.65, 0.65, 3)
        zoom = rng.uniform(0.92, 1.08)
        xyz, weights = exits(line, p, RANGE * zoom)
        image, f, std = view(img, old, p, rng.uniform(-np.pi, np.pi), bool(rng.integers(2)), zoom)
        if std <= 1.0e-5:
            continue
        rel = xyz @ f.T / zoom**2
        label = rel[:, 1:] / SCALE[SEED + 1 : SEED + AHEAD + 1, None]
        visible = (np.abs(label).max(-1) <= 1.0) & (rel[:, 0] >= RANGE * 0.42)
        return image, label.astype(np.float32), visible, weights
    raise ValueError("No available forward paths")


class Aim(nn.Module):
    def __init__(self, c=8):
        super().__init__()
        r = torch.linspace(-1.0, 1.0, W)
        depth = torch.arange(D).float() - SEED
        radius = r[:, None] ** 2 + r[None, :] ** 2
        feat = torch.stack(
            [
                torch.exp(-radius * 8).expand(D, -1, -1),
                torch.exp(-((depth[:, None, None] / 2) ** 2) - radius * 24),
                depth[:, None, None].expand(-1, W, W) / 32,
            ]
        )
        self.register_buffer("coords", feat[None])
        h = torch.linspace(-1.0, 1.0, W // 2)
        self.register_buffer(
            "plane", torch.stack(torch.meshgrid(h, h, indexing="ij"), -1).reshape(-1, 2)
        )
        self.inp = nn.Sequential(conv(4, c, 3, (1, 2, 2)), Block(c))
        self.enc = nn.Sequential(conv(c, c * 2, 3, 2), Block(c * 2))
        self.mid = nn.Sequential(conv(c * 2, c * 3, 3, 2), Block(c * 3), Block(c * 3))
        self.up = nn.Sequential(conv(c * 5, c * 2), Block(c * 2))
        self.out = nn.Sequential(conv(c * 3, c), Block(c), nn.Conv3d(c, 1, 1))

    def forward(self, ct):
        a = torch.cat((ct[:, None], self.coords.expand(len(ct), -1, -1, -1, -1)), 1).contiguous(
            memory_format=torch.channels_last_3d
        )
        b = self.inp(a)
        c = self.enc(b)
        d = self.mid(c)
        e = self.up(torch.cat([c, F.interpolate(d, scale_factor=2, mode="nearest")], 1))
        s = self.out(torch.cat([b, F.interpolate(e, scale_factor=2, mode="nearest")], 1))
        return s[:, 0, SEED + 1 : SEED + AHEAD + 1].flatten(2)


def objective(net, x, label, inside, weight):
    raw = net(x)
    logits = raw.log_softmax(-1)
    pred = logits.exp() @ net.plane
    use = inside & weight
    count = use.sum().clamp_min(1)
    delta2 = ((net.plane[None, None] - label[:, :, None]) ** 2).sum(-1)
    target = (-delta2 / (2 * 0.067**2)).softmax(-1)
    ce = (-(logits * target).sum(-1) * use).sum() / count
    loc = ((((pred - label) ** 2).sum(-1) + 0.00022).sqrt() * use).sum() / count
    # A fixed zero logit is the outside option for a point off the chart.
    log_total = torch.logsumexp(raw, dim=-1)
    outside = (
        F.binary_cross_entropy_with_logits(log_total, inside.float(), reduction="none") * weight
    ).sum() / weight.sum().clamp_min(1)
    spine = F.smooth_l1_loss(
        pred[:, 1:] - pred[:, :-1], label[:, 1:] - label[:, :-1], beta=0.035, reduction="none"
    ).sum(-1)
    vel = (spine * (use[:, 1:] & use[:, :-1])).sum() / count
    return ce + 5.5 * loc + outside + 0.7 * vel, torch.stack([ce, loc, outside]).detach()


def dump(net, path):
    tensors = {
        k: v.detach().cpu().numpy()
        for k, v in net.state_dict().items()
        if not k.endswith("num_batches_tracked")
    }
    with path.open("xb") as f:
        np.savez_compressed(f, **tensors)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(archive, directory, *, steps, threads, seed, hold, report):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=False)
    config = dict(
        steps=steps,
        threads=threads,
        seed=seed,
        hold=hold,
        torch=torch.__version__,
        numpy=np.__version__,
        D=D,
        W=W,
        seed_index=SEED,
        pitch=PITCH,
        batch=6,
        blocks=dataset.DEV,
    )
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    groups = material(archive, hold)
    model = Aim().to(memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.007)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, total_steps=steps, pct_start=0.08
    )
    totals = []
    tick = time.perf_counter()
    with (directory / "log.jsonl").open("x", encoding="utf-8") as stats:
        for step in range(1, steps + 1):
            data = tuple(
                torch.from_numpy(np.stack(b)) for b in zip(*(sample(groups, rng) for _ in range(6)))
            )
            optimizer.zero_grad(set_to_none=True)
            loss, ev = objective(model, *data)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            totals.append(ev.numpy())
            if step % report == 0 or step == 1 or step == steps:
                m = np.mean(totals, axis=0).astype(float).round(6)
                row = dict(
                    step=step,
                    location_ce=m[0],
                    offset=m[1],
                    outside=m[2],
                    gradient=round(float(norm), 5),
                    elapsed=round(time.perf_counter() - tick, 2),
                )
                print(row, flush=True)
                stats.write(json.dumps(row) + "\n")
                stats.flush()
                totals.clear()
            if hold and step in (500, 2000, 4000, 8000, 12000) and step < steps:
                dump(model, directory / f"aim-{step}.npz")
    digest = dump(model, directory / "aim.npz")
    (directory / "aim.sha256").write_text(digest + "  aim.npz\n", encoding="utf-8")
    print(digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=16800)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=59432)
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--report", type=int, default=250)
    fit(**vars(parser.parse_args()))
