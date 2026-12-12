"""Adapters for isotropic 3D arrays and geometry in VC3D fiber version 4."""

from __future__ import annotations

import json
from pathlib import Path
import uuid

import numpy as np
import tifffile


def open_volume(path):
    """Open a ZYX cube or an individual three-axis Zarr array (not its group)."""
    file = Path(path)
    if file.suffix.lower() == ".npy":
        array = np.load(file, mmap_mode="r", allow_pickle=False)
    elif file.suffix.lower() in {".tif", ".tiff"}:
        try:
            array = tifffile.memmap(file, mode="r")
        except ValueError:
            array = tifffile.imread(file)
    else:
        import zarr

        array = zarr.open(str(file), mode="r")
    check_volume(array)
    return array


def check_volume(volume):
    if (
        not hasattr(volume, "shape")
        or len(volume.shape) != 3
        or any(n < 2 for n in volume.shape)
        or np.dtype(volume.dtype).kind not in "uif"
    ):
        raise ValueError("Expected a real numeric Z,Y,X volume with each side at least 2 voxels")


def xyz(values, origin):
    origin = np.asarray(origin, float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected three finite ZYX origin coordinates")
    return (np.asarray(values, float) + origin)[:, ::-1].tolist()


def vc3d(points, clicks, origin=(0, 0, 0), *, source="CT Fiber Trace"):
    """Geometry only. Do not invent Lasagna or native segment provenance."""
    return {
        "type": "vc3d_fiber",
        "version": 4,
        "uuid": str(uuid.uuid4()),
        "generation": 1,
        "line_points": xyz(points, origin),
        "control_points": [{"position": p} for p in xyz(clicks, origin)],
        "source": source,
    }


def read_control_points(file, origin):
    """Read VC3D v1, v3 or v4 control positions in the given volume frame."""
    return read_controls(file, origin)[0]


def read_controls(file, origin):
    """Read click geometry and optional v4 span tags without changing the file."""
    obj = json.loads(Path(file).read_text(encoding="utf-8"))
    if (
        not isinstance(obj, dict)
        or obj.get("type", "vc3d_fiber") != "vc3d_fiber"
        or type(obj.get("version", 1)) is not int
        or obj.get("version", 1) not in (1, 3, 4)
    ):
        raise ValueError("Expected a VC3D fiber in version 1, 3 or 4")
    controls = obj.get("control_points")
    if not isinstance(controls, list) or not controls:
        raise ValueError("Expected an array of control points")
    pts, tags = [], []
    for v in controls:
        segment = None
        if isinstance(v, dict):
            segment = v.get("segment_to_next")
            v = v.get("position")
        pts.append(v)
        labels = segment.get("tags", []) if isinstance(segment, dict) else []
        if not isinstance(labels, list) or any(not isinstance(t, str) for t in labels):
            raise ValueError("Expected a list of string span tags")
        tags.append(labels)
    array = np.asarray(pts, float)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError("Expected a list of XYZ coordinates")
    origin = np.asarray(origin, float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected three finite ZYX origin coordinates")
    local = array[:, ::-1] - origin
    if not np.isfinite(local).all():
        raise ValueError("Invalid local position")
    return local, tags[:-1]


def write_new_json(file, obj):
    """Create a new UTF-8 JSON file, refusing replacement."""
    encoded = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    with Path(file).open("x", encoding="utf-8") as handle:
        handle.write(encoded + "\n")
