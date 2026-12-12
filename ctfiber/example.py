"""Create an artificial CT-like volume and example VC3D inputs, entirely locally."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .dataset import Case
from .io import vc3d, write_new_json


def phantom():
    """Illustrative phantom only. No challenge images or annotations are used."""
    rng = np.random.default_rng(407)
    shape = (160, 96, 104)
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    t = z / 160.0
    bowl = 6 * np.sin(2 * np.pi * t + 0.2) + 3 * np.sin(4 * np.pi * t)
    shear = 12 * np.sin(1.2 * np.pi * t - 0.15) + 2 * np.sin(3 * np.pi * t)
    img = np.full(shape, 86.0, dtype=np.float32)
    curves = []
    for layer in (0, -1, 1):
        for i in range(-4, 5):
            cx = 45 + 10.6 * i + shear + 1.4 * np.cos(10 * t + i * 0.65 + layer)
            cy = 45 + 19 * layer + bowl + 0.12 * (cx - 45) + 2.2 * np.sin(6 * t - 1.15 * i - layer)
            a, b = rng.uniform(1.6, 2.8, 2)
            signal = rng.uniform(56, 84) if layer or i else 94
            d2 = ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2
            intensity = signal * (1 + 0.24 * np.sin(z * 0.14 + i * 4 + layer))
            img += (intensity * np.exp(-0.5 * d2) * (1 - 0.43 * np.exp(-2.5 * d2))).astype(
                np.float32
            )
            if layer == 0 and abs(i) < 2:
                curves.append(np.column_stack([axis.ravel() for axis in (z, cy, cx)]))
        img += 28 * np.exp(-0.5 * ((y - 45 - 19 * layer - bowl - 0.12 * (x - 45)) / 4.0) ** 2)
        trans = ((z + 4 * np.sin(x / 13) + layer * 3 + 5) % 11) - 5
        img += 45 * np.exp(
            -0.5
            * (((y - 54 - 19 * layer - bowl - 0.12 * (x - 45)) / 2.0) ** 2 + (trans / 2.2) ** 2)
        )
    img += 54 * gaussian_filter(rng.standard_normal(shape, dtype=np.float32), (0.85, 1.05, 0.85))
    img = gaussian_filter(img, 0.75)
    img += 5 * rng.standard_normal(shape, dtype=np.float32)
    cases = []
    for i in (1, 0, 2):
        path = curves[i]
        ref = path[16:145].copy()
        cases.append(Case("Phantom", str(i + 1), 128, ref, ref[0] - path[4], path[156] - ref[-1]))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), cases


def create(path):
    image, cases = phantom()
    path.mkdir(parents=True)
    (path / "fibers").mkdir()
    with (path / "synthetic.npy").open("xb") as f:
        np.save(f, image, allow_pickle=False)
    for c in cases:
        obj = vc3d(c.reference, c.endpoints, source="Synthetic example")
        write_new_json(path / "fibers" / f"fiber-{c.tree}.json", obj)
    # A deliberate mismatch for the screening walkthrough.
    wrong = np.stack([cases[0].reference[0], cases[1].reference[-1]])
    write_new_json(
        path / "fibers" / "mismatch.json", vc3d(wrong, wrong, source="Synthetic mismatch")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    try:
        create(args.output)
    except OSError as exc:
        parser.error(str(exc))
