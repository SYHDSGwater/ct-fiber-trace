"""Build an offline comparison of the input pair and the checked surface."""

from __future__ import annotations
import base64
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import numpy as np
from scipy.ndimage import map_coordinates

from gaps import leaf_frames, surface_views
from mesh_update import BITS
from motion_limit import travel


class LocalVolume:
    """A uint8 ZYX .npy file or a local chunked array in working coordinates."""

    def __init__(self, path, origin=(0, 0, 0)):
        src = Path(path)
        if src.is_dir():
            import zarr

            self.data = zarr.open_array(str(src), mode="r")
        else:
            self.data = np.load(src, allow_pickle=False, mmap_mode="r")
        if self.data.ndim != 3 or self.data.dtype != np.uint8:
            raise ValueError("Expected one uint8 ZYX array at the requested level")
        self.origin = np.asarray(origin, int)
        if self.origin.shape != (3,) or np.any(self.origin < 0):
            raise ValueError("Use the nonnegative CT origin in ZYX order")

    def close(self):
        """Drop this reader's mapping before a temporary crop is released on Windows."""
        self.data = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def sample(self, pts):
        if self.data is None:
            raise ValueError("The local CT reader was closed")
        pts = np.asarray(pts, float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("Expected ZYX sample positions")
        if not len(pts):
            return np.empty(0, np.float32)
        xyz = pts - self.origin
        if (
            not np.isfinite(xyz).all()
            or (xyz < 0.0).any()
            or np.any(xyz > np.array(self.data.shape) - 1)
        ):
            raise ValueError("Review goes outside available CT. Supply a larger crop.")
        lo = np.floor(xyz.min(0)).astype(int)
        hi = np.ceil(xyz.max(0)).astype(int)
        if np.prod(hi - lo + 1) > 128**3:
            order = np.argsort(xyz[:, int(np.argmax(hi - lo))], kind="stable")
            out = np.empty(len(pts), np.float32)
            for half in np.array_split(order, 2):
                out[half] = self.sample(pts[half])
            return out
        block = np.asarray(self.data[tuple(slice(i, j + 1) for i, j in zip(lo, hi))])
        return map_coordinates(
            block, (xyz - lo).T, output=np.float32, order=1, mode="nearest", prefilter=False
        )


def png(arr):
    f = BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(f, format="PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode("ascii")


def _grayscale(data):
    return np.clip((data.astype(float) - 12.0) * (255.0 / 170.0), 0, 255).astype(np.uint8)


def _sites(pair, result):
    v = pair.valid
    distance = travel(pair.a, pair.b)
    labels = []

    def pick(title, mask, priority):
        possible = np.nonzero(v & mask)
        if len(possible[0]) == 0:
            return
        order = np.argsort(-priority[possible], kind="stable")
        y, x = np.array(possible)[:, order]
        keep = np.ones(len(x), bool)
        for _, i, j in labels:
            keep &= abs(y - i) + abs(x - j) > 8
        if keep.any():
            idx = np.flatnonzero(keep)[0]
            labels.append((title, int(y[idx]), int(x[idx])))

    back = travel(pair.b, result.points)
    if result.report.get("format_version") == 2:
        from dual_guard import REASONS

        pick("Separated contact", (result.reasons & REASONS["repair"]) != 0, back)
        pick("Grid edge threshold", (result.reasons & REASONS["edge_threshold"]) != 0, back)
    for bit, title in [
        ("new_intersection", "New intersection"),
        ("new_close", "Close approach"),
        ("normal", "Steep rotation"),
        ("area", "Area change"),
        ("old_intersection", "Existing intersection"),
        ("operator", "Protected input"),
    ]:
        pick(title, (result.reasons & BITS[bit]) != 0, back)
    pick("Largest proposed move", v, distance)
    ii, jj = np.indices(v.shape)
    for suffix, y, x in [("middle", 0.5, 0.5), ("left", 0.30, 0.18), ("right", 0.70, 0.82)]:
        p = -((ii - y * (v.shape[0] - 1)) ** 2 + (jj - x * (v.shape[1] - 1)) ** 2)
        pick("Reference · " + suffix, v, p)
    return labels[:8]


def _overview(grid, valid, volume):
    scale = 2 if valid.size < 650000 else 1
    if valid.all():
        return _grayscale(leaf_frames.overview(grid, volume, scale))
    h, w = valid.shape
    dst = np.zeros(((h - 1) * scale + 1, (w - 1) * scale + 1), np.uint8)
    for block in leaf_frames.regular(h, w, (18, 32)):
        texture = surface_views.Texture(valid[block], scale)
        if not texture.mask.any():
            continue
        values = _grayscale(volume.sample(texture.positions(grid[block])))
        a, b = [s.start * scale for s in block]
        c, d = texture.shape
        dst[a : a + c, b : b + d][texture.mask] = values
    return dst


def _labelmap(valid, weight, reasons):
    out = np.zeros((*valid.shape, 3), np.uint8)
    out[valid] = [23, 57, 67]
    out[valid & (weight > 0.0) & (weight < 1.0)] = [84, 168, 167]
    out[valid & (weight == 0.0)] = [241, 164, 68]
    if reasons.dtype.itemsize > 1:
        from dual_guard import REASONS

        out[valid & ((reasons & REASONS["repair"]) > 0)] = [249, 112, 106]
    out[valid & ((reasons & BITS["operator"]) > 0)] = [192, 145, 242]
    return out


def _slices(pair, result, volume, marks, span=104):
    grids = [pair.a, pair.b, result.points]
    dense = pair.valid.all()
    cuts = [leaf_frames.Cuts(x) for x in grids] if dense else []
    support = None if dense else surface_views.faces(pair.valid)
    flags = BITS
    if result.report.get("format_version") == 2:
        from dual_guard import REASONS

        flags = REASONS
    sites = []
    for name, i, j in marks:
        center = pair.a[i, j].astype(float)
        origin = np.floor(center[1:] - span / 2).astype(int)
        slices = []
        # An identical crop, intensity scale and plane for all three overlays.
        for dz in (-3, 0, 3):
            z = float(np.round(center[0]) + dz)
            y, x = np.mgrid[:span, :span]
            pts = np.column_stack(
                (np.full(y.size, z), y.ravel() + origin[0], x.ravel() + origin[1])
            )
            if volume is not None:
                image = png(_grayscale(volume.sample(pts).reshape(y.shape)))
            else:
                image = None
            paths = []
            for k, grid in enumerate(grids):
                if dense:
                    poly = cuts[k].lines(z, origin, span)
                else:
                    poly = surface_views.cross_section(grid, support, z) - origin[::-1] + 0.5
                    inside = (poly.max(axis=1) >= 0).all(1) & (poly.min(axis=1) <= span).all(1)
                    poly = poly[inside]
                paths.append(np.round(poly, 3).tolist())
            slices.append(dict(delta=dz, z=z, image=image, lines=paths))
        sites.append(
            dict(
                name=name,
                i=i,
                j=j,
                slices=slices,
                shift=float(travel(pair.a[i, j], pair.b[i, j])),
                kept=float(travel(pair.a[i, j], result.points[i, j])),
                reasons=[s for s, k in flags.items() if result.reasons[i, j] & k],
            )
        )
    return sites


def write_review(path, pair, result, report, volume=None, example=False):
    maps = []
    if volume is None:
        # Display both maps on a shared scale. Displacement is measured from A.
        old = travel(pair.a, pair.b)
        end = travel(pair.a, result.points)
        vmax = max(float(old[pair.valid].max()), float(end[pair.valid].max()), 1.0e-9)
        for img in (old, end):
            maps.append(
                png(
                    (
                        np.where(pair.valid, np.clip(img / vmax, 0.0, 1.0) * 235.0 + 15.0, 0.0)
                    ).astype(np.uint8)
                )
            )
    else:
        for grid in (pair.a, pair.b, result.points):
            maps.append(png(_overview(grid, pair.valid, volume)))
        vmax = None
    labels = _labelmap(pair.valid, result.weight, result.reasons)
    sites = _slices(pair, result, volume, _sites(pair, result))
    if not sites:
        raise ValueError("No reviewable samples")
    data = dict(
        planes=maps,
        volume=volume is not None,
        vmax=vmax,
        mask=png(labels),
        simulated=bool(example),
        sites=sites,
        span=104,
        report=report,
    )
    template = Path(__file__).with_name("review_template.html").read_text("utf8")
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    if template.count("__LOCAL_DATA__") != 1:
        raise ValueError("Review template is incomplete")
    with Path(path).open("x", encoding="utf8") as f:
        f.write(template.replace("__LOCAL_DATA__", encoded))
