"""Choose changed locations before reading any voxel intensities."""

import json
import numpy as np
import tifffile
from grid import read, retained, describe, conflicts
from paths import edge_metrics
from strip_cost import cells, above, cleanup
from pair_view import locations, representative
from scan_tiles import SCANS


def selected(src, trace, output, case):
    scan = SCANS[case]
    s = read(src, trace)
    matches = json.loads((trace / "provenance.json").read_bytes())
    locator = matches.get("original", {})
    if scan.stamp not in json.dumps(locator) and scan.stamp not in json.dumps(matches["input"]):
        raise ValueError("Unexpected scan coordinates")
    with np.load(trace / "masks.npz", allow_pickle=False) as f:
        ref = f["removed"].astype(bool)
        if f["changed"].any():
            raise ValueError("Reference moves coordinates")
    edit = tifffile.imread(output / "removed.tif") > 0
    candidate = read(output / "review-cut.tifxyz")
    out = s.valid & ~edit
    if not np.array_equal(candidate.valid, out) or not np.array_equal(
        candidate.xyz[out], s.xyz[out]
    ):
        raise ValueError("Output does not match the selected cut")
    del candidate
    price = float(s.area.sum())
    qp = conflicts(trace, s)
    labels = ["input", "reference", "proposed"]
    metrics = {}
    raw = []
    strip = []
    inside = np.ones(s.valid.shape, bool)
    box = np.ones(s.valid.shape, bool)
    for i, n in enumerate(scan.shape[::-1]):
        inside &= (s.xyz[..., i] >= 0) & (s.xyz[..., i] < n - 1)
        margin = 90 if i < 2 else 8
        box &= (s.xyz[..., i] >= margin) & (s.xyz[..., i] < n - 1 - margin)
    readable = cells(inside) & s.ok
    safe = cells(box) & readable
    for k, m in zip(labels, [np.zeros_like(s.valid), ref, edit]):
        ok = retained(s, m)
        slim, fallback = cleanup(above(s) & ~m, 3)
        if fallback:
            raise ValueError("Degenerate preview")
        clip = cells(slim) & s.ok
        t = describe(s, m, qp)
        if k != "input" and t["unresolved_pairs"]:
            raise ValueError("Unresolved input contacts")
        t.update(edge_metrics(s, ok))
        t.update(
            strip_area=float(s.area[clip].sum()),
            strip_share=float(s.area[clip].sum() / price),
            in_bounds_area=float(s.area[ok & readable].sum()),
            strip_inside=float(s.area[clip & readable].sum()),
            strip_vertices=int(slim.sum()),
        )
        metrics[k] = t
        raw.append(ok)
        strip.append(clip)
    metrics["total_area"] = price
    refrow = json.loads((trace / "fields.json").read_bytes())
    if (
        abs(metrics["reference"]["retained"] - refrow["retention"]["operational_retained_fraction"])
        > 1.0e-8
    ):
        raise ValueError("Reference area disagreement")

    def deltas(masks):
        _, r, a = masks
        return [float(s.area[x & ~y].sum()) for x, y in ((a, r), (r, a))]

    metrics["exchanges"] = [deltas(raw), deltas(strip)]
    points = []
    if case == "bridge":
        mark = locations(s, raw)
        at = tuple(mark["saved"])
        if not safe[at]:
            raise ValueError("Bridge lies outside the CT window")
        points.append(dict(title="Reconnected path", method=mark["selected_by"], phase=0, spot=at))
    for label, tag, phase, a, b in [
        ("Kept after cleanup", "newly available", 1, strip[2], strip[1]),
        ("Lost after cleanup", "newly omitted", 1, strip[1], strip[2]),
    ]:
        valid = a & ~b & safe
        if not valid.any():
            raise ValueError("No comparable sites within scan")
        y, x = representative(valid, s.area)
        points.append(
            dict(
                title=label,
                method=f"Interior of largest {tag} patch inside scan margins",
                phase=phase,
                spot=(y, x),
            )
        )
    return s, raw, strip, metrics, points
