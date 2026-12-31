"""Optional, explicitly coordinate-changing repair of two arms of one chart.

Experimental. This is a separate result with different acceptance criteria.
Kept vertices may move by up to one native voxel. Inspect on the CT before use.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import json
import time

import numpy as np
from scipy import ndimage as ndi
import tifffile

from component_cut import export
from fast_census import pairs_for
from grid import read, describe, retained, grid_areas
from motion_guard import indices, penetrate, face_changes
from paths import edge_metrics, solve
from strip_cost import measure


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-12)


def make_offset(g, pairs, component, axis=1, padding=2):
    """Form two disjoint sets of contact-side vertices in a chosen component."""
    if component not in g.core:
        raise ValueError("Select a component in the original area core")
    if axis not in (0, 1) or type(padding) is not int or not 0 <= padding <= 16:
        raise ValueError("Choose axis 0 or 1 and padding 0 to 16")
    w = g.ok.shape[1]
    internal = (g.labels.ravel()[pairs] == component).all(1)
    q = pairs[internal]
    if not len(q):
        raise ValueError("No internal crossing for this component")
    location = (q % w) if axis else (q // w)
    if (np.abs(location[:, 0] - location[:, 1]) < 2).any():
        raise ValueError("The two arms do not separate along the indicated axis")
    sort = np.argsort(location, axis=1)
    targets = indices(g.xyz.shape, np.take_along_axis(q, sort, axis=1))
    left, right = [np.unique(s) for s in (targets[:, 0], targets[:, 1])]
    if np.intersect1d(left, right).size:
        raise ValueError("Both arms would shift the same vertex")
    sites = np.zeros_like(g.valid)
    vv = indices(g.xyz.shape, np.flatnonzero(g.labels.ravel() == component))
    sites.ravel()[vv] = True
    p = g.xyz.reshape(-1, 3)[vv].astype(float)
    across = (p[:, 1] + p[:, 3]) - (p[:, 0] + p[:, 2])
    down = (p[:, 2] + p[:, 3]) - (p[:, 0] + p[:, 1])
    n = normalize(np.cross(across, down))
    average = np.zeros((g.valid.size, 3), float)
    for i in range(4):
        np.add.at(average, vv[:, i], n)
    field = normalize(average)
    sides = normalize(field[targets].sum(axis=2))
    agreement = (sides[:, 0] * sides[:, 1]).sum(axis=1)
    if np.quantile(agreement, 0.05) < 0.9:
        raise ValueError("Inconsistent normals. Inspect the return manually.")

    def envelope(points):
        mark = np.zeros_like(g.valid)
        mark.ravel()[points] = True
        dist = ndi.distance_transform_edt(~mark)
        return np.clip(1.0 - np.maximum(0.0, dist - padding) * 0.5, 0.0, 1.0)

    weights = envelope(left) - envelope(right)
    weights[~sites] = 0.0
    record = dict(
        component=int(component),
        internal_pairs=len(q),
        axis=axis,
        padding=padding,
        contact_vertices=[len(left), len(right)],
        fifth_percentile_normal_cosine=float(np.quantile(agreement, 0.05)),
    )
    return weights[:, :, None] * field.reshape(g.xyz.shape), record


def shift(g, field, amount):
    if not 0 < abs(amount) <= 1.0:
        raise ValueError("Choose signed motion in (0,1] voxels in magnitude")
    base = g.xyz.astype(float)
    step = float(amount)
    for _ in range(8):
        x = (base + step * field).astype(np.float32)
        distance = np.linalg.norm(x[g.valid].astype(float) - base[g.valid], axis=1)
        if float(distance.max()) <= abs(amount):
            return x, step
        step *= 0.998
    raise ValueError("The requested shift is unsafe at the native precision")


def all_hits(g, kernel, workers):
    p, record = pairs_for(g, workers, kernel)
    q, other = penetrate(g.xyz, g.ok)
    union = np.unique(np.vstack((p, q)), axis=0)
    return union, dict(header=record, second=other, union=len(union))


def check_pair(g, reloaded, cap, kernel, workers):
    if reloaded.valid.shape != g.valid.shape or np.any(reloaded.valid & ~g.valid):
        raise ValueError("Unexpected new valid sites")
    cut = g.valid & ~reloaded.valid
    if not np.array_equal(reloaded.ok, retained(g, cut)):
        raise ValueError("The six-distance support changed")
    valid = reloaded.valid
    vector = reloaded.xyz[valid].astype(float) - g.xyz[valid].astype(float)
    distance = np.linalg.norm(vector, axis=1)
    if not np.isfinite(distance).all() or distance.max() > cap:
        raise ValueError("The serialized result exceeds the motion budget")
    changes = face_changes(g.xyz, reloaded.xyz, reloaded.ok)
    if changes["affected_quads"] or changes["degenerate_faces"]:
        raise ValueError("Excess distortion")
    residual, info = all_hits(reloaded, kernel, workers)
    if len(residual):
        raise ValueError("Residual contacts. Do not use this candidate.")
    report = dict(
        moved_kept_vertices=int((distance > 0).sum()),
        maximum_voxels=float(distance.max()),
        rms_all_kept_voxels=float(np.sqrt((distance * distance).mean())),
        sum_kept_voxels=float(distance.sum()),
        support_matches_pure_omissions=True,
        distortion=changes,
        output=info,
        output_area=float(reloaded.area.sum()),
    )
    return report


def canonical(g, mask):
    """Deterministically encode the same quad omissions using free vertices."""
    ok = retained(g, mask)
    lost = np.flatnonzero(g.ok & ~ok)
    if not len(lost):
        return np.zeros_like(g.valid)
    # A free vertex cannot occur in a surviving quad. Each missing
    # quad must still have at least one missing vertex.
    linked = np.zeros_like(g.valid)
    for dx in range(2):
        for dy in range(2):
            linked[dy : dy + ok.shape[0], dx : dx + ok.shape[1]] |= ok
    options = indices(g.xyz.shape, lost)
    free = ~linked.ravel()[options]
    if not free.any(1).all():
        raise ValueError("Face mask cannot be realized")
    chosen = np.zeros(g.valid.size, bool)
    one = free.sum(1) == 1
    chosen[options[one][free[one]]] = True
    active = ~chosen[options].any(1)
    from heapq import heappush, heappop

    pool = {}
    for i in np.nonzero(active)[0]:
        for p in options[i, free[i]]:
            pool.setdefault(int(p), []).append(i)
    queue = []
    for p, v in pool.items():
        heappush(queue, (-len(v), p))
    tentative = []
    while queue:
        minus, p = heappop(queue)
        hit = pool[p]
        count = int(active[hit].sum())
        if not count:
            continue
        if count != -minus:
            heappush(queue, (-count, p))
            continue
        active[hit] = False
        chosen[p] = True
        tentative.append(p)
    seen = chosen[options].sum(1)
    for p in reversed(tentative):
        hit = pool[p]
        if (seen[hit] > 1).all():
            chosen[p] = False
            seen[hit] -= 1
    output = chosen.reshape(g.valid.shape)
    if not np.array_equal(retained(g, output), ok):
        raise ArithmeticError("Re-encoding changed an eligible face")
    return output


def trial(src, dest, kernel, component, amount=0.25, axis=1, padding=2, workers=2):
    t = time.monotonic()
    src, dest = Path(src).resolve(), Path(dest).resolve()
    if dest.exists() or dest.is_relative_to(src):
        raise ValueError("Write outside the source to a new folder")
    if not 0 < abs(amount) <= 1.0:
        raise ValueError("Only up to one native voxel of movement is allowed")
    g = read(src)
    if g.ok.sum() > 600000:
        raise ValueError("The independent box audit here is intended for smaller returns")
    p, original = pairs_for(g, workers, kernel)
    direction, settings = make_offset(g, p, component, axis, padding)
    x, applied = shift(g, direction, amount)
    area, ok = grid_areas(x, g.valid)
    if not np.array_equal(ok, g.ok):
        raise ValueError("The offset would change valid quad support")
    shifted = replace(g, xyz=x)
    pairs, before = all_hits(shifted, kernel, workers)
    # Price the crossing graph with pre-movement areas. No credit for stretch.
    mask, selection = solve(g, pairs)
    # Equal-cost corner choices can differ by platform. Encode a given
    # retained face set deterministically, then measure the stored result.
    mask = canonical(g, mask)
    scored = describe(g, mask, pairs)
    scored.update(edge_metrics(g, retained(g, mask)))
    if not scored["core_pass"] or scored["unresolved_pairs"]:
        raise ValueError("This offset does not rescue the area core")
    if not np.isfinite(area[ok]).all():
        raise ValueError("No finite result")
    report = dict(
        changed_coordinates=True,
        comparison="Movement plus excision. Not a pure masking score.",
        requested_voxel_limit=abs(amount),
        applied_signed_step=applied,
        proposal=settings,
        input_census=original,
        shifted_before_cut=before,
        original_costs=scored,
        input_area=float(g.area.sum()),
        trim_original_costs=measure(g, mask),
    )
    dest.mkdir(parents=True)
    # The writer checks the mask relative to its displaced parent.
    path = export(
        src,
        dest / "after-offset",
        replace(shifted, area=area),
        mask,
        dict(
            reference="Shifted proposal only. Retained coordinates differ from the source.",
            input_coordinates_preserved=False,
            displacement_then_mask=True,
            exact_output=scored,
            prior_to_face_reencoding=selection,
        ),
    )
    y = read(path)
    report["verification"] = check_pair(g, y, abs(amount), kernel, workers)
    count = report["verification"]["moved_kept_vertices"]
    if count == 0:
        raise ValueError("No movement survived. Use the ordinary excision tool.")
    delta = np.zeros_like(g.xyz)
    delta[y.valid] = y.xyz[y.valid] - g.xyz[y.valid]
    with (dest / "kept_delta_xyz.tif").open("xb") as f:
        tifffile.imwrite(
            f,
            np.ascontiguousarray(np.moveaxis(delta, 2, 0)),
            metadata=None,
            photometric="minisblack",
        )
    report["coordinate_file"] = "after-offset/review-cut.tifxyz"
    report["elapsed_seconds"] = time.monotonic() - t
    with (dest / "motion.json").open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--kernel", type=Path, required=True)
    p.add_argument("--component", type=int, required=True, help="Original component label")
    p.add_argument("--axis", type=int, choices=[0, 1], default=1, help="0 rows, 1 columns")
    p.add_argument("--amount", type=float, default=0.25, help="Signed native voxel limit")
    p.add_argument("--padding", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    report = trial(**vars(args))
    print("Experimental offset and cut. Coordinates changed.")
    print("Weakest core with input prices", report["original_costs"]["min_core"])
    print("Maximum displacement in native voxels", report["verification"]["maximum_voxels"])
    print(args.dest / report["coordinate_file"])


if __name__ == "__main__":
    main()
