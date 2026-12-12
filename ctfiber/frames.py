"""Bind a local crop or pyramid level to a VC3D volume's level-0 XYZ grid."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from .io import read_controls, vc3d


def positive(value):
    if type(value) not in (int, float) or not np.isfinite(float(value)) or float(value) <= 0:
        raise ValueError("Expected a positive, finite voxel scale")
    return float(value)


def identifier(value):
    if value is not None and (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 512
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError("Expected a nonempty volume ID")
    return value


def binding(doc):
    """Return declared ID and stored units per base voxel, or None when unknown."""
    meta = doc.get("coordinates")
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise ValueError("Invalid VC3D coordinates")
    ids, scales = set(), set()
    for obj in (doc, meta):
        if obj.get("volume_uuid") is not None:
            ids.add(identifier(obj["volume_uuid"]))
        if obj.get("scale_factor") is not None:
            scales.add(positive(obj["scale_factor"]))
    if doc.get("vc_open_data_coordinate_space") is not None:
        m = re.fullmatch(r"[^/]+/([^/@]+)@L0", str(doc["vc_open_data_coordinate_space"]))
        if m is None:
            raise ValueError("Only level-0 VC3D v3 source positions are supported")
        ids.add(identifier(m[1]))
        scales.add(1.0)
    if doc.get("vc_open_data_source_coordinate_level") not in (None, 0):
        raise ValueError("Only level-0 VC3D v3 source positions are supported")
    if doc.get("vc_open_data_source_coordinate_scale_factor") is not None:
        if positive(doc["vc_open_data_source_coordinate_scale_factor"]) != 1:
            raise ValueError("Expected level-0 VC3D v3 positions")
        scales.add(1.0)
    if len(ids) > 1 or len(scales) > 1:
        raise ValueError("Conflicting coordinate metadata in the fiber")
    return next(iter(ids), None), next(iter(scales), None)


@dataclass(frozen=True)
class Frame:
    """Origin is in working-array voxels. One working voxel spans base_step L0 voxels."""

    base_step: float = 1.0
    volume_id: str | None = None

    def __post_init__(self):
        positive(self.base_step)
        identifier(self.volume_id)

    def controls(self, path, origin=(0, 0, 0)):
        """Read controls. Unbound legacy input is assumed to be expressed at L0."""
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        raw, tags = read_controls(path, [0, 0, 0])
        volume_id, factor = binding(doc)
        if self.volume_id and volume_id and self.volume_id != volume_id:
            raise ValueError(f"Wrong volume. Expected {self.volume_id}, found {volume_id}")
        points = doc["control_points"]
        flags = [v.get("tags", []) if isinstance(v, dict) else [] for v in points]
        if any(not isinstance(t, list) or any(not isinstance(s, str) for s in t) for t in flags):
            raise ValueError("Invalid VC3D point tags")
        # Honor an explicit span gap and also a pair of consecutive break markers.
        for i, (a, b) in enumerate(zip(flags, flags[1:])):
            if "break" in a and "break" in b and "gap" not in tags[i]:
                tags[i] = tags[i] + ["gap"]
        origin = np.asarray(origin, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("Expected a finite 3-D origin")
        denom = positive((factor or 1.0) * self.base_step)
        pts = raw / denom - origin
        if not np.isfinite(pts).all():
            raise ValueError("Coordinates exceed the working grid")
        return pts, tags

    def export(self, points, clicks, origin=(0, 0, 0)):
        """Create independent v4 geometry. No provenance is inherited from the input."""
        step = self.base_step
        out = vc3d(
            np.asarray(points, dtype=float) * step,
            np.asarray(clicks, dtype=float) * step,
            np.asarray(origin, dtype=float) * step,
        )
        if self.volume_id is not None:
            out["coordinates"] = {"volume_uuid": self.volume_id, "scale_factor": 1}
        return out


def frame_options(parser, *, default=1.0):
    parser.add_argument(
        "--base-step",
        type=float,
        default=default,
        help="Base voxels per array voxel, e.g. 4 for level 2 of a dyadic pyramid",
    )
    parser.add_argument(
        "--volume-id",
        help="Explicit volume ID from metadata.json for checking and binding output",
    )
