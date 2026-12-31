"""Plan whole-quad excisions for plain export or subsequent strip cleanup."""

from __future__ import annotations
import hashlib
import time
import numpy as np

from grid import retained, describe
from paths import solve as routed, edge_metrics, feasible_routes
from large_grid import sparse
from cover import weight, priced
from strip_cost import measure, prepare, propose
from neighborhood import polish

SEARCH = ((5, 520, False), (4, 260, True))
FINE = ((6, 1200, True), (5, 600, True))
RATIOS = (0.05, 0.10)
TOLERANCE = 0.0006


def rescue_locks(s, a, pairs, seed, operator, method):
    """Freeze the chosen bridge and small surviving components, when present."""
    keep = operator.copy()
    if method.startswith("route-"):
        # Regenerate locks on the same weighted seed that proposed the route.
        # Reuse the original incidence graph for its stable ordering.
        from cover import build

        graph = build(s, pairs)
        base = priced(s, graph, weight(s, 0.15), lock=operator)
        for name, lock in feasible_routes(s, pairs, graph, operator, base):
            if method == name or method == name + "-swap":
                keep |= lock
                break
        else:
            raise ArithmeticError("Unknown route")
    if method.startswith(("route-", "weight")):
        small = np.zeros_like(s.total, dtype=bool)
        small[s.core] = s.total[s.core] < 0.15 * s.total.max()
        mask = small[s.labels] & retained(s, seed)
        for i in [0, 1]:
            for j in [0, 1]:
                keep[i : i + len(mask), j : j + mask.shape[1]] |= mask
    if np.any(keep & seed):
        raise ArithmeticError("Inconsistent rescue lock")
    return keep


def get_record(s, pairs, m, label, profile):
    row = describe(s, m, pairs)
    if row["unresolved_pairs"] or not row["quads"]:
        raise ArithmeticError("Incomplete cover")
    row.update(edge_metrics(s, retained(s, m)))
    row["method"] = label
    row["strip"] = measure(s, m, 3)
    row["profile"] = profile
    return row


def choose(rows):
    # Preserve the best attainable gate, including the baseline solution.
    good = [i for i, r in enumerate(rows) if r["core_pass"]]
    if not good:
        least = min(r["core_failed"] for r in rows)
        candidates = [i for i, r in enumerate(rows) if r["core_failed"] == least]
        high = max(rows[i]["min_core"] for i in candidates)
        good = [i for i in candidates if rows[i]["min_core"] >= high - 1.0e-10]
    edge = [i for i in good if rows[i]["edge_min_core"] >= 0.9]
    if edge:
        good = edge
    best = max(
        good, key=lambda i: (rows[i]["retained"], rows[i]["edge_largest"], rows[i]["strip"]["area"])
    )
    top = rows[best]
    strip = [
        i
        for i in good
        if not rows[i]["strip"]["fallback"]
        and rows[i]["retained"] >= top["retained"] - TOLERANCE
        and rows[i]["edge_largest"] >= top["edge_largest"] - 0.001
        and rows[i]["largest_retained"] >= top["largest_retained"] - 0.001
        and rows[i]["min_core"] >= top["min_core"] - 0.02
    ]
    if not strip or top["strip"]["fallback"]:
        return {"area": best, "strip": best}
    # A unit of lost input area must buy at least ten units after cleanup.
    chosen = max(
        strip,
        key=lambda i: (
            rows[i]["strip"]["fraction"] + 10.0 * rows[i]["retained"],
            rows[i]["retained"],
            rows[i]["edge_largest"],
        ),
    )
    return {"area": best, "strip": chosen}


def plan(s, pairs, protect=None):
    """No reference file, mask or score is passed to the optimizer."""
    start = time.perf_counter()
    if protect is None:
        protect = np.zeros_like(s.valid)
    seed, stage = routed(s, pairs, protect)
    prior = stage["choice"]
    rows = []
    packed = []
    seen = set()
    logs = {}

    def add(m, name, kind):
        if (m & protect).any():
            raise ArithmeticError("Operator lock removed")
        blob = np.packbits(m)
        signature = hashlib.sha256(blob).digest()
        if signature in seen:
            return
        seen.add(signature)
        rows.append(get_record(s, pairs, m, name, kind))
        packed.append(blob)

    add(seed, prior["method"], "route solver")
    if len(pairs):
        a, q = sparse(s, pairs)
        lock = rescue_locks(s, a, pairs, seed, protect, prior["method"])
        fee = np.zeros(len(q), np.float64)
        ok = q < s.area.size
        fee[ok] = s.area.ravel()[q[ok]]
        # More local branching on smaller covers has bounded overall cost.
        schedule = FINE if seed.sum() <= 500 else SEARCH
        refined, logs["raw"] = polish(s, a, fee, seed, lock, schedule)
        add(refined, "joint-area", "area")
        if any(log["accepted"] for log in logs["raw"]):
            again, logs["raw2"] = polish(s, a, fee, refined, lock, ((5, 700, True),))
            add(again, "joint-area-2", "area")
        pr = prepare(s, a, q, 3)
        if pr is not None:
            links, base, parent, point = pr
            for ratio in RATIOS:
                label = f"strip-{ratio:g}"
                cut = propose(s, pr, ratio, 0.0, lock)
                add(cut, label, "strip")
                price = base.copy()
                price[point:] *= ratio
                cut, logs[label] = polish(s, links, price, cut, lock, SEARCH)
                add(cut, label + "-joint", "strip")
                # Keep the deletion footprint as a starting point, then
                # reconsider the vertices against raw quad cost alone.
                cut, logs[label + "-raw"] = polish(s, a, fee, cut, lock, SEARCH)
                add(cut, label + "-area", "strip")
    options = choose(rows)
    masks = {}
    for mode, i in options.items():
        masks[mode] = (
            np.unpackbits(packed[i], count=s.valid.size).reshape(s.valid.shape).astype(bool)
        )
    return masks, dict(
        raw_pair_count=len(pairs),
        route_seed=prior["method"],
        choices=options,
        operator_locks=int(protect.sum()),
        candidates=rows,
        search=logs,
        elapsed_sec=time.perf_counter() - start,
    )


def solve(s, pairs, protect=None, mode="area"):
    if mode not in ("area", "strip"):
        raise ValueError("Choose area or strip")
    masks, info = plan(s, pairs, protect)
    i = info["choices"][mode]
    return masks[mode], dict(info, mode=mode, choice=info["candidates"][i])
