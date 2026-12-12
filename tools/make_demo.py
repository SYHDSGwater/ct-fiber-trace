"""Build a fully offline walkthrough from the synthetic phantom and real tracer."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ctfiber.api import trace
from ctfiber.example import phantom
from ctfiber.geometry import interpolate
from ctfiber.metrics import errors


def make():
    volume, cases = phantom()
    p, q = cases[0].endpoints
    other = cases[1].reference[-1]
    choices = [trace(volume, p, other), trace(volume, p, q)]
    times = cases[0].reference[:, 0]
    # Same z slices for both candidates. The displayed Y follows the midpoint
    # of the two proposals so that neither gets its own hand-picked reslice.
    curves = []
    for c in choices:
        assert np.all(np.diff(c.points[:, 0]) > 0)
        curves.append(interpolate(c.points[:, 1:], c.points[:, 0], times))
    middle = (curves[0] + curves[1]) * 0.5
    iz, ix = np.meshgrid(times, np.arange(20, 85), indexing="ij")
    plane = np.stack([iz, middle[:, 0, None] + np.zeros_like(ix), ix])
    profile = map_coordinates(volume, plane, order=1, output=np.float32)
    frames = volume[times.astype(int), 16:81, 20:85]

    def packed(x):
        contrast = np.clip((x.astype(float) - 80) * 1.89, 0, 255).astype(np.uint8)
        return base64.b64encode(contrast.tobytes()).decode("ascii")

    def coords(x):
        return np.round(x - [16, 20], 3).tolist()

    values = dict(
        frames=packed(frames),
        profile=packed(profile),
        a=coords(curves[0]),
        b=coords(curves[1]),
        reference=coords(cases[0].reference[:, 1:]),
        scores=[round(p.log_support, 2) for p in choices],
        errors=[round(errors(v.points, cases[0].reference)["error"], 2) for v in choices],
    )
    template = Path(__file__).with_name("demo_template.html").read_text(encoding="utf-8")
    assert template.count("/*DATA*/") == 1
    return template.replace("/*DATA*/", json.dumps(values, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    page = make()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(page)
