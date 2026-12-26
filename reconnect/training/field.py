"""Learn local transition likelihoods from CT and sparsely marked curves."""

from __future__ import annotations
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools.alternatives import read_paths
from ctfiber import dataset
from ctfiber.geometry import axes, distances, interpolate
from filament.lattice import P, K, PX, raster, neighbor
from bench.subset import available

SHAPES = ((21, 17, 4), (33, 23, 2))


def paths(archive, hold=True):
    groups = []
    for cube in dataset.DEV:
        pool = read_paths(dataset.raw_bytes(archive, cube, "nml"), cube)
        entries = []
        for name, line in pool.items():
            if hold and not available(cube, name):
                continue
            arc = distances(line)
            if arc[-1] >= 73.0:
                entries.append((line, arc))
        print("Development sample", cube, len(entries), flush=True)
        groups.append((dataset.load_cube(archive, cube), entries))
    return groups


def sample(groups, rng, D, W):
    for _ in range(100):
        vol, group = groups[rng.integers(len(groups))]
        x, s = group[rng.integers(len(group))]
        length = min(s[-1], (D - 1) * rng.uniform(3.6, 5.1))
        a = rng.uniform(0, s[-1] - length)
        b = a + length
        p, q = interpolate(x, s, [a, b])
        arc = np.vstack((p, x[(s > a) & (s < b)], q))
        if rng.random() < 0.5:
            p, q = q, p
        u = q - p
        chord = np.linalg.norm(u)
        if chord < 3.12 * (D - 1):
            continue
        f = axes(u)[1:]
        ang = rng.uniform(-np.pi, np.pi)
        c, z = np.cos(ang), np.sin(ang)
        frame = np.array([[c, z], [-z, c]]) @ f
        if rng.random() < 0.5:
            frame[0] *= -1
        scale = PX * rng.uniform(0.91, 1.09)
        shift = rng.integers(-3, 4, size=(2, 2))
        if rng.random() < 0.4:
            shift[1] = shift[0]
        # Rotate the section normal. Both clicks must still be lattice points.
        jump = shift[1] - shift[0]
        norm = np.linalg.norm(jump)
        if norm:
            unit = jump / norm
            lateral = unit @ frame
            sine = scale * norm / chord
            cosine = math.sqrt(1.0 - sine * sine)
            frame += np.outer(unit, (cosine - 1.0) * lateral + sine * u / chord)
        frame *= scale
        lo = p - shift[0] @ frame
        hi = q - shift[1] @ frame
        d = hi - lo
        t = (arc - lo) @ d / (d @ d)
        order = np.argsort(t)
        tick = np.linspace(0.0, 1.0, D)
        y = interpolate(arc[order], t[order], tick)
        loc = ((y - lo) - tick[:, None] * d) @ frame.T / scale**2
        loc[[0, -1]] = shift
        if np.max(np.abs(loc)) > (W // 2) - 0.25:
            continue
        ct = raster(vol, lo, hi, D, W, frame)
        return ct, loc.astype(np.float32) + W // 2
    raise RuntimeError("Insufficient arcs")


def get_batch(groups, n, rng, D, W):
    b = [sample(groups, rng, D, W) for _ in range(n)]
    return tuple(torch.from_numpy(np.stack(vals)) for vals in zip(*b))


def block(c, n, s=1):
    return nn.Sequential(
        nn.Conv3d(c, n, 3, s, 1, bias=False), nn.BatchNorm3d(n), nn.SiLU(inplace=True)
    )


class Local(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.inp = block(1, c, 2)
        self.layers = nn.Sequential(
            block(c, c), block(c, c), nn.Conv3d(c, c, 3, 1, 1, bias=False), nn.BatchNorm3d(c)
        )
        self.finish = nn.Sequential(
            block(c, c), nn.Conv3d(c, c, 3, 1, 1, bias=False), nn.BatchNorm3d(c)
        )
        self.out = nn.Sequential(block(c, c), nn.Conv3d(c, 2 * K + 1, 1))

    def forward(self, x):
        z = self.inp(x[:, None].contiguous(memory_format=torch.channels_last_3d))
        h = F.silu(z + self.layers(z))
        h = F.silu(h + self.finish(h))
        s = self.out(h)[:, :, P:-P, P:-P, P:-P]
        return s.permute(0, 2, 1, 3, 4).flatten(3)


class Criterion:
    """Conditional path loss and an auxiliary local direction loss."""

    def __init__(self, W):
        self.width = W
        g, d, m, near = neighbor(W)
        self.points = torch.as_tensor(g).float()
        self.jumps = torch.as_tensor(d).float()
        self.mask = torch.as_tensor(m)
        self.source = torch.as_tensor(near).long()
        self.offset = torch.as_tensor((np.arange(K - 1, -1, -1)[:, None] * W**2 + near)).long()
        self.prior = -0.55 * (self.jumps**2).sum(-1)[:, None]

    def __call__(self, pred, y):
        D, W = y.shape[1], self.width
        # Compute two normalized directional fields at every site.
        a, b, node = pred.split([K, K, 1], 2)
        a = F.log_softmax(8 * torch.tanh(a / 8) + self.prior, 2)
        b = F.log_softmax(8 * torch.tanh(b / 8) + self.prior, 2)
        u = 1.5 * torch.tanh(node / 3.0)
        fwd = (a[:, :-1] + u[:, :-1]).flatten(2)[:, :, self.offset]
        logphi = (fwd + b[:, 1:] + u[:, 1:]) * 0.5
        trans = torch.exp(logphi) * self.mask
        dist2 = ((self.points - y[:, :, None, :]) ** 2).sum(-1)
        # The marked endpoints are exact lattice sites. Interior observations
        # have finite width, with a floor for folds and annotation noise.
        impulse = (dist2[:, 0, :] == 0).float()
        end = (dist2[:, -1, :] == 0).float()
        target = 0.001 + 0.999 * torch.exp(-dist2 / (2 * 0.68**2))
        target[:, -1] = end
        # Channel 0 fixes only the start, channel 1 fixes only the end,
        # channel 2 additionally constrains all interior positions.
        z = torch.stack([impulse, torch.ones_like(impulse), impulse], 1)
        lz = 0.0
        ones = torch.ones_like(impulse)
        for j in range(1, D):
            corr = (z[:, :, self.source] * trans[:, j - 1, None]).sum(2)
            weights = torch.stack([ones, (ones if j < D - 1 else end), target[:, j]], 1)
            corr = corr * weights
            scale = corr.sum(-1).clamp_min(1e-25)
            z = corr / scale[..., None]
            lz = lz + scale.log()
        crf = (0.5 * (lz[:, 0] + lz[:, 1]) - lz[:, 2]).mean() / (D - 1)
        # Encourage locally plausible CT flow. Integrate over a small neighborhood
        # around each mark, with a weak correction back toward the center.
        center = F.softmax(-dist2 / (2 * 0.72**2), -1)

        # Restrict auxiliary evaluations to a 3 by 3 area to save CPU time.
        def sparse(x0, x1, heat, logits):
            ids = (x0.round().long() @ torch.tensor([W, 1])).clamp(0, W * W - 1)
            nnbr = self.source[[6, 7, 8, 11, 12, 13, 16, 17, 18]][:, ids].permute(1, 2, 0)
            mask = self.mask[[6, 7, 8, 11, 12, 13, 16, 17, 18]][:, ids].permute(1, 2, 0)
            shift = (x1 - 0.7 * x0)[:, :, None, :] - 0.3 * self.points[nnbr]
            d2 = ((self.jumps[:, None, :] - shift[:, :, None]) ** 2).sum(-1)
            cross = (-d2 / (2 * 0.57**2)).softmax(2)
            phi = logits.gather(-1, nnbr[:, :, None].expand(-1, -1, K, -1))
            wt = heat.gather(-1, nnbr) * mask
            return -(cross * phi * wt[:, :, None, :]).sum((2, 3)).mean()

        loc = 0.5 * (
            sparse(y[:, :-1], y[:, 1:], center[:, :-1], a[:, :-1])
            + sparse(y[:, 1:], y[:, :-1], center[:, 1:], b[:, 1:])
        )
        return crf + 0.35 * loc, torch.stack([crf.detach(), loc.detach()])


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
        shapes=SHAPES,
        P=P,
        pixel=PX,
        blocks=dataset.DEV,
    )
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    groups = paths(archive, hold)
    model = Local().to(memory_format=torch.channels_last_3d)
    criteria = {w: Criterion(w) for d, w, n in SHAPES}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.007)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, total_steps=steps, pct_start=0.08
    )
    totals = []
    tick = time.perf_counter()
    with (directory / "log.jsonl").open("x", encoding="utf-8") as stats:
        for step in range(1, steps + 1):
            D, W, n = SHAPES[int(rng.random() < 0.42)]
            x, y = get_batch(groups, n, rng, D, W)
            loss_fn = criteria[W]
            optimizer.zero_grad(set_to_none=True)
            z = model(x)
            loss, ev = loss_fn(z, y)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            totals.append(ev.numpy())
            if step % report == 0 or step == 1 or step == steps:
                m = np.mean(totals, axis=0).astype(float).round(6)
                row = dict(
                    step=step,
                    path=m[0],
                    direction=m[1],
                    gradient=round(float(norm), 5),
                    elapsed=round(time.perf_counter() - tick, 2),
                )
                print(row, flush=True)
                stats.write(json.dumps(row) + "\n")
                stats.flush()
                totals.clear()
            if hold and step in (500, 2000, 4000, 8000, 12000) and step < steps:
                dump(model, directory / f"local-{step}.npz")
    digest = dump(model, directory / "local.npz")
    (directory / "local.sha256").write_text(digest + "  local.npz\n", encoding="utf-8")
    print(digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=16400)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=28112)
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--report", type=int, default=250)
    fit(**vars(parser.parse_args()))
