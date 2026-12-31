"""Restore published pre-cut inputs. No choice of a new cut occurs here.

This code requires an explicitly provided checkout of Windcheck v0.3.2.
The statement that an input was recovered is conditional on matching the
three published SHA-256 digests. The candidate solver is a separate command.
"""

from pathlib import Path
import ast
import hashlib
import io
import json
import sys
from types import ModuleType
import numpy as np
import tifffile

ENGINE = {
    "clearance.py": "6e63066ac099ac1ebc6f2dbf32a57459672b7b990b2cd3b9f753003d33540274",
    "intrinsic.py": "f98f8e36d56b706744fb8d5cf43c88692f9864affd2c9acefaf8fa852658b2a7",
    "repair.py": "42afcc10b24987e666b5f21697903e751149ea2191022d68f2cc0705151ff6c2",
    "tifxyz.py": "41d5dd246608f58a803eb7ede6e9df881b27061422850cc495a9a4af5f94b50c",
}


def bind_engine(path):
    global tifxyz, repair, SurfaceGraph
    # An isolated package uses only the four source files checked here.
    import importlib

    target = Path(path).resolve()
    for filename, digest in ENGINE.items():
        if hashlib.sha256((target / filename).read_bytes()).hexdigest() != digest:
            raise ValueError("Wrong upstream source bytes for " + filename)
    name = "_cut_input_replay"
    bundle = ModuleType(name)
    bundle.__path__ = [str(target)]
    if name in sys.modules:
        raise RuntimeError("Engine already initialized")
    sys.modules[name] = bundle
    repair = importlib.import_module(name + ".repair")
    tifxyz = importlib.import_module(name + ".tifxyz")
    SurfaceGraph = importlib.import_module(name + ".intrinsic").SurfaceGraph


def blob(x):
    with io.BytesIO() as stream:
        tifffile.imwrite(stream, np.ascontiguousarray(x, dtype=np.float32))
        return stream.getvalue()


def verify_raw(path, cert):
    for name in ("x.tif", "y.tif", "z.tif"):
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != cert["hashes"]["input"][name]:
            raise ValueError("Original artifact drifted " + name)


def apply(current, v, op, width, swap=False):
    sig = op["signature"]
    if len(sig) > 1000000:
        raise ValueError("Signature too long")
    (r1, r2), _key = ast.literal_eval(sig)
    if swap:
        r1, r2 = r2, r1
    ev = dict(region_a=r1, region_b=r2)
    info = op["repair"]
    mode = info["split_lambda"]
    delta = float(info["applied_relative_vx"])
    vec = op["winning_candidate"]["direction"]
    graph = SurfaceGraph(current.astype(np.float64), v, diagonal=-1, maxedge=60.0)
    changed, meta = repair.apply_field(graph, current, v, ev, vec, delta, mode, width, gf=graph)
    y = changed.astype(np.float32)
    move = np.linalg.norm(y.astype(float) - current.astype(float), axis=-1)
    report = {
        **meta,
        "final_quantized_moved_vertices": int((move > 0.0).sum()),
        "final_max_disp_vx": float(move.max()),
        "final_rms_disp_vx": float(np.mean(move[move > 0] ** 2) ** 0.5) if move.max() > 0 else 0.0,
    }
    errors = {
        k: (report[k], info[k])
        for k in (
            "field_nonzero_vertices",
            "field_partner_nonzero",
            "final_quantized_moved_vertices",
            "final_max_disp_vx",
            "final_rms_disp_vx",
        )
        if abs(report[k] - info[k]) > 1.0e-9
    }
    return y, errors


def update_local(current, valid, op, width, reference):
    # The serialized signature canonically sorts the two regions, losing which
    # one was translated in the positive direction. Compare retained corners
    # of the supplied result strictly for operand restoration. No reference
    # array is ever passed into the candidate algorithm.
    from copy import deepcopy
    from scipy.sparse.csgraph import dijkstra

    if len(op["signature"]) > 1000000:
        raise ValueError("Invalid operation size")
    (a, b), kind = ast.literal_eval(op["signature"])
    points = np.asarray(tuple(a) + tuple(b), int)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or points.min() < 0
        or np.any(points.max(0) + 1 >= valid.shape)
    ):
        raise ValueError("Invalid recorded region")
    extra = 8
    while True:
        lo = np.maximum(0, points.min(0) - extra)
        hi = np.minimum(valid.shape, points.max(0) + 2 + extra)
        frame = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))
        v = valid[frame]
        raw = current[frame]
        g = SurfaceGraph(raw.astype(np.float64), v, diagonal=-1, maxedge=60.0)

        def local(group):
            return tuple(tuple(int(z) for z in q - lo) for q in group)

        aa, bb = local(a), local(b)
        start = {c for quad in aa + bb for c in g.quad_corners(*quad)}
        levels = dijkstra(g.g, directed=False, indices=sorted(start), min_only=True, limit=width)
        boundary = np.zeros(v.shape, bool)
        if lo[0] > 0:
            boundary[:2] = 1
        if lo[1] > 0:
            boundary[:, :2] = 1
        if hi[0] < valid.shape[0]:
            boundary[-2:] = 1
        if hi[1] < valid.shape[1]:
            boundary[:, -2:] = 1
        if not np.any(np.isfinite(levels[g.idx[boundary & (g.idx >= 0)]])):
            break
        extra *= 2
        if extra > 16384:
            raise ValueError("Unbounded crop")
    # Quantize after each transaction, as the source program does.
    record = deepcopy(op)
    record["signature"] = repr(((aa, bb), kind))
    r = reference[frame]
    proposed = []
    errors = []
    for swap in [False, True]:
        y, err = apply(raw, v, record, width, swap)
        errors.append(err)
        if err:
            continue
        live = np.any(y != raw, 2) & np.any(r != -1.0, 2) & np.isfinite(r).all(2)
        cost = float(np.sum((r[live].astype(float) - y[live]) ** 2))
        proposed.append((cost, swap, y))
    if not proposed:
        raise ValueError("No transaction matched " + str(errors)[:310])
    cost, swap, y = min(proposed, key=lambda x: x[:2])
    current[frame] = y
    return int(swap)


def replay(base, cert, q, ref):
    sid = cert["segment"]
    origin = base / "pre-repair" / sid
    verify_raw(origin, cert)
    x = tifxyz.read(origin)
    current = x.points.copy()
    info = []
    for op in cert["transactions"]:
        if op["outcome"] != "accepted":
            continue
        side = update_local(current, x.valid, op, cert["support_vx"], ref)
        info.append(side)
    kept = np.any(ref != -1.0, axis=-1) & np.isfinite(ref).all(2)
    mismatch = int(np.count_nonzero(np.any(current[kept] != ref[kept], axis=1)))
    if mismatch:
        raise ValueError(f"Different at {mismatch} surviving coordinates")
    planes = [blob(p) for p in np.moveaxis(current, 2, 0)]
    signatures = [hashlib.sha256(p).hexdigest() for p in planes]
    wanted = [q["input"]["hashes"][k] for k in "xyz"]
    if signatures != wanted:
        raise ValueError("Regenerated file hash mismatch")
    target = base / "bench-inputs" / sid
    target.mkdir(exist_ok=False)
    for name, data in zip(["x.tif", "y.tif", "z.tif"], planes):
        with (target / name).open("xb") as f:
            f.write(data)
    meta = json.loads((origin / "meta.json").read_bytes())
    points = current[x.valid]
    meta["bbox"] = [points.min(0).tolist(), points.max(0).tolist()]
    meta["source_note"] = (
        "Replayed published transactions. Each XYZ plane matches the Windcheck v0.3.2 digest. Local metadata derived from upstream."
    )
    with (target / "meta.json").open("x", encoding="utf8") as f:
        json.dump(meta, f)
    return dict(transactions=len(info), reversed_order=sum(info), status="exact")
