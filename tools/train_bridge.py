"""Train on the six development blocks. No test region is read by the trainer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alternatives import read_paths, NearbyPaths
from architecture import Net, objective, target
from ctfiber.dataset import DEV, raw_bytes, load_cube
from ctfiber.geometry import distances, interpolate
from ctfiber.learned import crop


def sample(seg, rng):
    x, arc = seg
    l = min(arc[-1], rng.uniform(47.0, 154.0))
    a = rng.uniform(0.0, max(0, arc[-1] - l))
    b = a + l
    p, q = interpolate(x, arc, [a, b])
    return np.vstack((p, x[(arc > a) & (arc < b)], q))


def sources(archive):
    items = []
    for i, cube in enumerate(DEV):
        vol = load_cube(archive, cube)
        paths = read_paths(raw_bytes(archive, cube, "nml"), cube)
        paths = {k: x for k, x in paths.items() if distances(x)[-1] >= 52}
        items.append((vol, list(paths), NearbyPaths(paths)))
        print("training", i, len(paths), flush=True)
    return items


def batch(items, bs, neg, rng):
    # Same start and chord length for each matched pair. Sample roll, reflection
    # and reversal independently. A few positives have no paired competitor.
    xs = []
    ys = []
    ns = []
    loops = 0
    while len(xs) < bs - neg:
        loops += 1
        if loops > 200:
            raise ValueError("Insufficient matching pairs")
        img, names, idx = items[int(rng.integers(len(items)))]
        name = names[int(rng.integers(len(names)))]
        path = sample(idx.paths[name], rng)
        if rng.random() < 0.5:
            path = path[::-1]
        p, q = path[0], path[-1]
        if np.linalg.norm(p - q) < 32.0:
            continue
        need = len(ns) < neg
        if need:
            opts = idx.find(name, p, q)
            if not opts:
                continue
            candidate = opts[int(rng.integers(len(opts)))].end
        z, base, f = crop(
            img,
            p,
            q,
            theta=rng.uniform(-np.pi, np.pi),
            mirror=rng.random() < 0.5,
            jitter=rng.uniform(0.85, 1.15),
        )
        y = target(path, base, f)
        if np.max(np.abs(y)) > 1.15 and rng.random() < 0.75:
            continue
        if need:
            pq = (p, candidate) if rng.random() < 0.5 else (candidate, p)
            ns.append(
                crop(
                    img,
                    *pq,
                    theta=rng.uniform(-np.pi, np.pi),
                    mirror=rng.random() < 0.5,
                    jitter=rng.uniform(0.85, 1.15),
                )[0]
            )
        xs.append(z)
        ys.append(y)
    return torch.from_numpy(np.array(xs + ns)), torch.from_numpy(np.array(ys))


def train(archive, directory, *, threads=4, steps=13600, seed=58461):
    if steps < 25:
        raise ValueError("Use at least 25 steps for the learning rate schedule")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True)
    config = dict(
        steps=steps,
        seed=seed,
        threads=threads,
        batch=8,
        negatives=3,
        classification_weight=0.75,
        learning_rate=0.003,
        weight_decay=0.005,
        torch=torch.__version__,
        numpy=np.__version__,
        blocks=DEV,
    )
    (directory / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    samples = sources(archive)
    net = Net().to(memory_format=torch.channels_last_3d)
    net.train()
    opt = torch.optim.AdamW(
        net.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=config["learning_rate"], total_steps=steps, pct_start=0.08
    )
    tick = time.perf_counter()
    metrics = []
    with (directory / "progress.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            x, y = batch(samples, config["batch"], config["negatives"], rng)
            opt.zero_grad(set_to_none=True)
            loss, stats = objective(net, x, y, config["classification_weight"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            metrics.append(stats.numpy())
            if step % 400 == 0 or step == steps or step == 1:
                mean = np.mean(metrics, axis=0).astype(float).round(6).tolist()
                row = dict(
                    step=step,
                    offset_loss=mean[0],
                    link_loss=mean[1],
                    training_balanced_accuracy=mean[2],
                    seconds=round(time.perf_counter() - tick, 2),
                )
                print(row, flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
                metrics = []
    file = directory / "bridge.npz"
    arrays = {
        k: v.detach().cpu().numpy()
        for k, v in net.state_dict().items()
        if not k.endswith("num_batches_tracked")
    }
    with file.open("xb") as f:
        np.savez_compressed(f, **arrays)
    checksum = hashlib.sha256(file.read_bytes()).hexdigest()
    (directory / "bridge.sha256").write_text(checksum + "  bridge.npz\n", encoding="utf-8")
    print("SHA-256", checksum, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path, help="A new training output directory")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=13600)
    parser.add_argument("--seed", type=int, default=58461)
    args = parser.parse_args()
    train(args.archive, args.directory, threads=args.threads, steps=args.steps, seed=args.seed)
