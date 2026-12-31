"""Read aligned tifxyz pairs, create case-specific masks and write a new candidate."""

from __future__ import annotations
from pathlib import Path
import json
import hashlib
from dataclasses import dataclass
import numpy as np
import tifffile

from gaps import tifxyz
from mesh_update import BITS, apply, check_inputs
from motion_limit import bounded_update


@dataclass
class Pair:
    a: np.ndarray
    b: np.ndarray
    valid: np.ndarray
    spacing: float
    level: int
    volume: str | None

    def fingerprint(self):
        h = hashlib.sha256()
        h.update(
            json.dumps(
                [self.a.shape, self.spacing, self.level, self.volume],
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf8")
        )
        for v in (self.a, self.b, self.valid):
            h.update(np.ascontiguousarray(v, dtype="u1" if v.dtype == bool else "<f4"))
        return h.hexdigest()


def _volume(meta):
    info = meta.get("ct_fiber_trace", {})
    detected = [meta.get("volume"), meta.get("volume_uuid"), info.get("volume"), meta.get("scan")]
    keys = {q for q in detected if q is not None}
    if any(not isinstance(q, str) or not q for q in keys):
        raise ValueError("Invalid volume reference")
    # A scan description may accompany an ID. Prefer a documented volume ID.
    ids = {v for v in detected[:3] if v is not None}
    if len(ids) > 1:
        raise ValueError("Conflicting volume IDs")
    return next(iter(ids), detected[-1])


def checked_grid(folder, level):
    """Detect ambiguous masks or unsupported coordinates before any implicit filtering."""
    if (folder / "mask.png").exists():
        raise ValueError(
            "A PNG mask is present. Supply one aligned TIFF mask or only XYZ sentinels."
        )
    parts = []
    for axis in "xyz":
        value = tifffile.imread(folder / (axis + ".tif"))
        if value.ndim != 2 or value.dtype.kind != "f" or value.dtype.itemsize not in (4, 8):
            raise ValueError("Expected one float32 or float64 array per axis")
        if parts and value.shape != parts[0].shape:
            raise ValueError("Unequal coordinate array dimensions")
        parts.append(value)
    xyz = np.stack(parts, axis=2)
    sentinel = np.all(xyz == -1.0, axis=2)
    if not np.isfinite(xyz).all() or (np.any(xyz < 0.0, axis=2) & ~sentinel).any():
        raise ValueError("Use nonnegative finite coordinates or a whole XYZ triplet of minus ones")
    active = ~sentinel
    mask = folder / "mask.tif"
    if mask.exists():
        pixels = tifffile.imread(mask)
        if (
            pixels.ndim != 2
            or pixels.shape != active.shape
            or pixels.dtype.kind not in "ui"
            or not np.all((pixels == 0) | (pixels == 255))
        ):
            raise ValueError(
                "An input mask must be a single aligned integer plane of zeros and 255s"
            )
        if np.any(sentinel & (pixels == 255)):
            raise ValueError("A present vertex was marked as missing in XYZ")
        active &= pixels == 255
    item = tifxyz.load(folder, level=level)
    if not np.array_equal(active, item.valid) or not np.array_equal(
        xyz[active, ::-1].astype(np.float64), item.points[active] * float(2**level)
    ):
        raise ValueError("The input did not preserve the caller's support and coordinates")
    return item


def read_pair(original, proposal, level):
    if type(level) != int or not 0 <= level <= 8:
        raise ValueError("Select the common working CT level")
    src, dst = Path(original), Path(proposal)
    left, right = [checked_grid(p, level=level) for p in (src, dst)]
    if not np.array_equal(left.valid, right.valid):
        raise ValueError("Grid shape and validity must match")
    if not np.isclose(left.spacing, right.spacing, rtol=1e-7, atol=0.0):
        raise ValueError("Grid scale mismatch")
    v = left.valid
    for item in (left, right):
        meta = item.metadata
        ratio = meta.get("ct_fiber_trace", {}).get("ct_to_stored")
        if ratio is not None and float(ratio) != 2**level:
            raise ValueError("Working CT level disagrees with the export metadata")
        # No silent rounding of an operator-approved float64 grid.
        if not np.array_equal(item.points[v], item.points[v].astype(np.float32)):
            raise ValueError("Input vertices must be exactly representable as float32")
    for key in ("scroll", "scan", "surface_side", "volume_url"):
        x, y = [obj.metadata.get(key) for obj in (left, right)]
        if x is not None and y is not None and x != y:
            raise ValueError("Input metadata mismatch in " + key)
    u, w = _volume(left.metadata), _volume(right.metadata)
    if u and w and u != w:
        raise ValueError("Different volume identifiers")
    a, b = [obj.points.astype(np.float32) for obj in (left, right)]
    check_inputs(a, b, v, np.zeros_like(v), left.spacing)
    return Pair(a, b, v, float(left.spacing), level, u or w)


def _mask(pair, regions):
    lock = np.zeros_like(pair.valid)
    h, w = lock.shape
    if not isinstance(regions, list) or len(regions) > 5000:
        raise ValueError("Expected a list of up to 5,000 circles")
    for spot in regions:
        if not isinstance(spot, list) or len(spot) != 3 or any(type(x) != int for x in spot):
            raise ValueError("Supply integer row, column and radius")
        i, j, r = spot
        if not 0 <= i < h or not 0 <= j < w or not 0 <= r <= min(1024, max(w, h)):
            raise ValueError("Mask center or radius outside supported bounds")
        a, b = max(0, i - r), min(h, i + r + 1)
        c, d = max(0, j - r), min(w, j + r + 1)
        y, x = np.ogrid[a:b, c:d]
        lock[a:b, c:d] |= (i - y) ** 2 + (j - x) ** 2 <= r * r
    return lock & pair.valid


def locks(pair, spots=(), plan=None, mask=None):
    out = _mask(pair, [list(s) for s in spots])
    if plan is not None:
        if Path(plan).stat().st_size > 2**20:
            raise ValueError("Oversized lock list")
        record = json.loads(Path(plan).read_bytes())
        if (
            not isinstance(record, dict)
            or type(record.get("version")) != int
            or record.get("version") != 1
            or record.get("pair_sha256") != pair.fingerprint()
            or record.get("shape") != list(out.shape)
        ):
            raise ValueError("This lock list belongs to a different pair or level")
        out |= _mask(pair, record["circles"])
    if mask is not None:
        pixels = tifffile.imread(mask)
        if pixels.shape != out.shape or pixels.dtype.kind not in "biu" or np.any(pixels < 0):
            raise ValueError("Lock TIFF must be a single integer plane of the same shape")
        if np.any((pixels != 0) & ~pair.valid):
            raise ValueError("Lock mask marks missing vertices")
        out |= pixels != 0
    if (plan is not None or spots or mask is not None) and not out.any():
        raise ValueError("The selection protected no valid vertices")
    return out


def compute(pair, mask, limit=None):
    args = (pair.a, pair.b, pair.valid, pair.spacing)
    if limit is not None:
        return bounded_update(*args, limit, mask)
    return apply(*args, lock=mask)


def check_output(dest, inputs):
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose an unused destination")
    for p in inputs:
        if p is None:
            continue
        if dest.resolve().is_relative_to(Path(p).resolve()):
            raise ValueError("Keep the output outside the input folder")


def _write_tif(path, x):
    with path.open("xb") as f:
        tifffile.imwrite(f, np.ascontiguousarray(x), photometric="minisblack", metadata=None)


def _json(path, x):
    with path.open("x", encoding="utf8") as f:
        json.dump(x, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")


def write_new(pair, result, target, *, viewer=True, volume=None, example=False, repair_motion=None):
    """Write a fresh folder. Only a completed run has a report.json."""
    out = Path(target)
    out.mkdir(parents=True, exist_ok=False)
    key = pair.fingerprint()
    fingerprint = hashlib.sha256(np.ascontiguousarray(result.points, dtype="<f4")).hexdigest()
    ident = "ctft-update-" + hashlib.sha256((key + fingerprint).encode("ascii")).hexdigest()[:16]
    tifxyz.store(
        out / ident,
        result.points,
        pair.valid,
        pair.spacing,
        level=pair.level,
        volume=pair.volume,
        name=ident,
    )
    check = tifxyz.load(out / ident, level=pair.level)
    if not np.array_equal(check.points, result.points) or not np.array_equal(
        check.valid, pair.valid
    ):
        raise ArithmeticError("The exported grid did not round-trip")
    _write_tif(out / "weights.tif", result.weight)
    _write_tif(out / "reasons.tif", result.reasons)
    meaning = BITS
    if repair_motion is not None:
        from dual_guard import REASONS

        meaning = REASONS
        if (
            repair_motion.shape != pair.valid.shape
            or np.any(repair_motion < 0.0)
            or not np.isfinite(repair_motion).all()
        ):
            raise ValueError("Invalid additional displacement")
        if not np.array_equal((repair_motion > 0.0), (result.reasons & REASONS["repair"]) > 0):
            raise ArithmeticError("Repair labels and additional displacement differ")
        _write_tif(out / "repair_motion.tif", np.asarray(repair_motion, np.float32))
    report = dict(
        result.report,
        pair_sha256=key,
        output_sha256=fingerprint,
        edit_folder=ident,
        reason_bits=meaning,
        spacing=pair.spacing,
        working_level=pair.level,
        simulated=bool(example),
    )
    if viewer:
        from local_view import write_review

        write_review(out / "review.html", pair, result, report, volume, example)
    _json(out / "report.json", report)
    return report
