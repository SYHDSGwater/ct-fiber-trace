"""Try to keep small components intact. Certify some failures by packing lost area.

Use one adjacency convention on both sides of each comparison. The input can be
an original strip or a resampled surface. The optional prior cut may only omit
vertices from the same input. It is never counted as an independent result.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.optimize import milp, Bounds, LinearConstraint

from area_bound import enclose, dual, check_integer_dual
from component_cut import export
from cover import priced, build, weight
from depth_cut import census
from grid import read, retained, describe
from late_cut import check_parent
from run_cut import load_locks, check_written, dump
from strip_solver import solve
from swap import improve


def neighborhood(adjacency):
    if adjacency not in (4, 8):
        raise ValueError("Choose four or eight neighbors")
    return ndi.generate_binary_structure(2, 1 if adjacency == 4 else 2)


def original(s, adjacency):
    label, n = ndi.label(s.ok, neighborhood(adjacency))
    mass = np.bincount(label.ravel(), weights=s.area.ravel(), minlength=n + 1)
    order = np.argsort(-mass, kind="stable")
    order = order[mass[order] > 0.0]
    need = int(1 + np.searchsorted(np.cumsum(mass[order]), 0.999 * mass[order].sum()))
    return label, mass, order[:need]


def measure(s, eligible, adjacency, parts):
    ref, area, core = parts
    if np.any(eligible & ~s.ok):
        raise ValueError("New quads in candidate")
    grouped, n = ndi.label(eligible, neighborhood(adjacency))
    now = np.bincount(grouped[eligible], weights=s.area[eligible], minlength=n + 1)
    best = np.zeros_like(area)
    np.maximum.at(best, ref[eligible], now[grouped[eligible]])
    frac = best[core] / area[core]
    return dict(
        components=len(core),
        failed=core[frac < 0.9].tolist(),
        minimum=float(frac.min()),
        largest=float(best.sum() / area.sum()),
    )


def bound(s, parts, k, q):
    """Integer capacity inequalities, conditional on the measured conflict graph."""
    ref, area, core = parts
    if k not in core:
        raise ValueError("Outside area core")
    pairs = q[(ref.ravel()[q] == k).all(1)]
    if not len(pairs):
        return None
    # Skip implausible large checks. This can only miss a certificate.
    if s.area.ravel()[pairs].min(1).sum() < 0.099 * area[k]:
        return None
    lo, hi, _ = enclose(s, ref == k)
    charge, method = dual(pairs, lo)
    lower = check_integer_dual(pairs, charge, lo)
    return dict(
        label=int(k),
        method=method,
        internal_pairs=len(pairs),
        charged=int((charge > 0).sum()),
        loss_lower=lower,
        area_upper=hi,
        upper=1.0 - lower / hi,
        excludes_ninety=10 * lower > hi,
    )


def obstruction(s, parts, report, pairs):
    ref, area, core = parts
    # Try the most stressed components first. Only one witness is needed.
    a, b = ref.ravel()[pairs].T
    common = a == b
    weight = np.bincount(
        a[common], weights=s.area.ravel()[pairs[common]].min(1), minlength=len(area)
    )
    rank = sorted(report["failed"], key=lambda k: -weight[k] / area[k])
    for k in rank:
        t = bound(s, parts, k, pairs)
        if t and t["excludes_ninety"]:
            return t
    return None


def local_solution(s, indices, internal, adjacency, limit_seconds=8.0, max_calls=60):
    """Optimize lost support in one component. Add bridge constraints on demand."""
    value = s.area.ravel()[indices]
    summary = dict(size=len(indices), pairs=len(internal), attempts=[])
    if not len(internal):
        return np.ones(len(indices), bool), dict(summary, status="all")
    if len(indices) > 20000 or len(internal) > 12000:
        return None, dict(summary, status="oversize")
    # Each missing face must lose at least one corner. Variables are
    # omitted quads first, then omitted vertices, restricted to endpoints
    # of internal conflicts. Off-component support is not charged here.
    h, w = s.ok.shape
    sides = indices + indices // w
    corners = sides[:, None] + np.array([0, 1, w + 1, w + 2])
    a = np.searchsorted(indices, internal)
    sites = np.unique(corners[a].ravel())
    marked = np.isin(corners, sites)
    m = len(indices)
    n = m + len(sites)
    rows, cols = np.nonzero(marked)
    active = np.unique(rows)
    hit = m + np.searchsorted(sites, corners[rows, cols])
    # y_q >= x_v
    i1 = np.repeat(np.arange(len(rows)), 2)
    j1 = np.column_stack((rows, hit)).ravel()
    c1 = np.tile([1.0, -1.0], len(rows))
    off = len(rows)
    # y_q <= sum x_v
    i2 = off + np.r_[np.searchsorted(active, rows), np.arange(len(active))]
    j2 = np.r_[hit, active]
    c2 = np.r_[np.ones(len(hit)), -np.ones(len(active))]
    off += len(active)
    # Every conflicting pair of quads loses a member
    i3 = off + np.repeat(np.arange(len(internal)), 2)
    j3 = a.ravel()
    c3 = np.ones(len(i3))
    off += len(internal)
    # At most ten percent of the input component may be lost
    p = value / value.sum()
    scale = 10000.0
    i4 = np.full(m, off, int)
    j4 = np.arange(m)
    c4 = -scale * p
    ii = np.r_[i1, i2, i3, i4]
    jj = np.r_[j1, j2, j3, j4]
    cc = np.r_[c1, c2, c3, c4]
    rhs = np.r_[np.zeros(len(rows) + len(active)), np.ones(len(internal)), -scale * 0.1]
    obj = np.r_[scale * p, np.full(len(sites), 0.00001)]
    bounds = np.ones(n)
    bounds[:m] = 0.0
    bounds[active] = 1.0
    if m > 1 and not len(rows):
        return None, dict(summary, status="no active position")
    start = time.monotonic()
    x, y = np.divmod(indices, w)
    x -= x.min()
    y -= y.min()
    shape = (x.max() + 1, y.max() + 1)
    if shape[0] * shape[1] > 9000000:
        return None, dict(summary, status="large extent")
    footprint = np.zeros(shape, bool)
    footprint[x, y] = True
    structure = neighborhood(adjacency)
    last = set()
    for count in range(max_calls):
        remaining = limit_seconds - (time.monotonic() - start)
        if remaining < 0.03:
            break
        mat = coo_matrix((cc, (ii, jj)), shape=(len(rhs), n)).tocsc()
        answer = milp(
            obj,
            integrality=np.ones(n),
            bounds=Bounds(np.zeros(n), bounds),
            constraints=LinearConstraint(mat, rhs, np.full(len(rhs), np.inf)),
            options=dict(time_limit=remaining, mip_rel_gap=0.02),
        )
        if answer.x is None:
            return None, dict(
                summary,
                status="solver infeasible" if answer.status == 2 else "no solution before limit",
            )
        lost = answer.x[:m] > 0.5
        if np.any((~lost)[a].all(1)) or p[lost].sum() > 0.1 + 1.0e-10:
            return None, dict(summary, status="numerical check failed")
        face = footprint.copy()
        face[x[lost], y[lost]] = False
        component, ncomp = ndi.label(face, structure)
        labels = component[x, y]
        part = np.bincount(labels, weights=p, minlength=ncomp + 1)
        part[0] = 0.0
        ratio = float(part.max())
        summary["attempts"].append(
            dict(
                total_kept=float(p[~lost].sum()),
                main=ratio,
                seconds=round(time.monotonic() - start, 2),
            )
        )
        if ratio >= 0.9:
            return ~lost, dict(summary, status="solution")
        # An isolated union of islands with more than 10% of area but
        # less than 90% cannot remain isolated. Restore a boundary quad.
        seeds = []
        for t in [np.argsort(-part), np.argsort(part)]:
            select = []
            mass = 0.0
            for k in t:
                if k == 0 or part[k] == 0.0:
                    continue
                select.append(k)
                mass += part[k]
                if mass > 0.100000000001:
                    if mass < 0.899999999999:
                        seeds.append(select)
                    select = []
                    mass = 0.0
        added = 0
        for seed in seeds:
            patch = np.isin(component, seed)
            boundary = ndi.binary_dilation(patch, structure)
            cut = np.flatnonzero(lost & boundary[x, y])
            sig = tuple(cut.tolist())
            if not len(cut) or sig in last:
                continue
            last.add(sig)
            ii = np.r_[ii, np.full(len(cut), len(rhs), int)]
            jj = np.r_[jj, cut]
            cc = np.r_[cc, -np.ones(len(cut))]
            rhs = np.r_[rhs, float(1 - len(cut))]
            added += 1
        if not added:
            break
    return None, dict(summary, status="incomplete")


def protect_parts(s, parts, records, pairs, adjacency, operator, seconds):
    ref, area, _ = parts
    missed = records["failed"]
    proposed = operator.copy()
    indices = np.flatnonzero(np.isin(ref, missed))
    labels = ref.ravel()[indices]
    a, b = ref.ravel()[pairs].T
    logs = []
    until = time.monotonic() + seconds
    for k in sorted(missed, key=lambda c: -area[c]):
        budget = until - time.monotonic()
        if budget <= 0.0:
            logs.append(dict(label=int(k), status="budget exhausted"))
            break
        local = indices[labels == k]
        inside = pairs[(a == k) & (b == k)]
        keep, record = local_solution(s, local, inside, adjacency, budget)
        logs.append(dict(label=int(k), **record))
        if keep is None:
            continue
        q = local[keep]
        nodes = q + q // s.ok.shape[1]
        m = proposed.copy()
        for dy, dx in np.ndindex(2, 2):
            m.ravel()[nodes + dy * s.valid.shape[1] + dx] = True
        forced = retained(s, s.valid & ~m)
        if forced.ravel()[pairs].all(1).any():
            logs[-1]["blocked"] = True
            continue
        proposed = m
    return proposed, logs


def alternatives(s, prior, pairs, protected, profile):
    """Try a small update around the original cut, then reroute with the new locks."""
    old = prior & ~protected
    keep = retained(s, old)
    conflicts = pairs[keep.ravel()[pairs].all(1)]
    if len(conflicts):
        price = weight(s, 0.35) * keep
        old |= priced(s, build(s, conflicts), price, lock=protected)
    yield "amend", old
    graph = build(s, pairs)
    for exp in (0.0, 0.35, 0.7, 1.0):
        cost = weight(s, exp)
        cut = priced(s, graph, cost, lock=protected)
        yield f"reprice {exp}", improve(s, graph, cut, protected, cost)
    new, _ = solve(s, pairs, protected, profile)
    yield "replan", new


def retry(s, pairs, prior, adjacency=4, operator=None, seconds=15.0, profile="strip"):
    if not np.isfinite(seconds) or not 0.0 < seconds <= 600.0:
        raise ValueError("Set 0 < seconds <= 600")
    if operator is None:
        operator = np.zeros_like(s.valid)
    if operator.dtype != bool or operator.shape != s.valid.shape or (operator & ~s.valid).any():
        raise ValueError("Invalid lock mask")
    if (operator & prior).any():
        raise ValueError("Prior cut violates locks")
    if profile not in ("area", "strip"):
        raise ValueError("Choose area or strip")
    parts = original(s, adjacency)
    log = dict(adjacency=adjacency, operator_locks=int(operator.sum()), attempts=[])

    def score(name, cut):
        a = describe(s, cut, pairs)
        if (operator & cut).any() or a["unresolved_pairs"] or not a["quads"]:
            raise ValueError("Cut is incompatible with contacts or locks")
        b = measure(s, retained(s, cut), adjacency, parts)
        info = dict(method=name, corner=a, selected_adjacency=b)
        log["attempts"].append(info)
        return info

    previous = score("prior", prior)
    core = previous["selected_adjacency"]
    log["choice"] = previous
    if not core["failed"]:
        return prior, dict(log, status="already passes")
    witness = obstruction(s, parts, core, pairs)
    if witness:
        return prior, dict(log, status="fixed support obstruction", bound=witness)
    protected, trial = protect_parts(s, parts, core, pairs, adjacency, operator, seconds)
    log.update(targets=trial, extra_locks=int((protected & ~operator).sum()))
    if not log["extra_locks"]:
        return prior, dict(log, status="no proposal")
    chosen = prior
    old = previous["corner"]
    best = None
    for tag, m in alternatives(s, prior, pairs, protected, profile):
        if (m & protected).any():
            raise ArithmeticError("Lost proposal lock")
        record = score(tag, m)
        b = record["selected_adjacency"]
        a = record["corner"]
        # A retry is optional. Demand a complete rescue under the selected
        # adjacency and no regression on the original eight-neighbor gate.
        if b["failed"] or not a["core_pass"]:
            continue
        if a["retained"] < old["retained"] - 0.001:
            continue
        rank = (a["retained"], b["largest"], b["minimum"], -a["removed_vertices"])
        if best is None or rank > best:
            best = rank
            chosen = m
            log["choice"] = record
    return chosen, dict(log, status="rescued" if best is not None else "no accepted rescue")


def execute(
    src,
    dest,
    kernel,
    prior=None,
    adjacency=4,
    mode="strip",
    lock=None,
    workers=2,
    historical=False,
    seconds=15.0,
):
    start = time.monotonic()
    if dest.exists() or any(
        dest.resolve().is_relative_to(v.resolve()) for v in (src, prior) if v is not None
    ):
        raise FileExistsError("Use a new destination outside the inputs")
    g = read(src)
    fixed = load_locks(lock, g)
    union, original_pairs, _, before = census(g, kernel, workers)
    pairs = original_pairs if historical else union
    if prior is None:
        initial, _ = solve(g, pairs, fixed, mode)
    else:
        initial = check_parent(g, read(prior))
    mask, log = retry(g, pairs, initial, adjacency, fixed, seconds, mode)
    log.update(operator_supplied_prior=prior is not None, historical_only=historical)
    written = export(src, dest, g, mask, log)
    check = check_written(g, written, mask, pairs, None, workers)
    _, _, _, after = census(read(written), kernel, workers)
    if (
        after["historical_pairs"]
        or (not historical and after["union_pairs"])
        or not after["positive"]
    ):
        raise ArithmeticError("Final geometric check failed")
    record = dict(
        before=before,
        after=after,
        decision=log,
        check=dict(check, geometric_recheck=True),
        elapsed_seconds=time.monotonic() - start,
    )
    dump(dest / "verification.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--kernel", type=Path, required=True, help="Executable from build_sweep.py --extended"
    )
    p.add_argument("--mode", choices=["area", "strip"], default="strip")
    p.add_argument("--adjacency", type=int, choices=[4, 8], default=4)
    p.add_argument(
        "--historical",
        action="store_true",
        help="Cover the historical rule only. Still measure depth violations.",
    )
    p.add_argument(
        "--prior", type=Path, help="Existing cut's tifxyz directory, with unchanged coordinates"
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lock", type=Path)
    p.add_argument(
        "--seconds",
        type=float,
        default=15.0,
        help="Budget for local proposals, including solver calls",
    )
    z = execute(**vars(p.parse_args()))
    log = z["decision"]
    print(log["status"], "using", log["adjacency"], "neighbors")
    for rec in (log["attempts"][0], log["choice"]):
        print(
            rec["method"],
            rec["selected_adjacency"]["minimum"],
            "retained",
            rec["corner"]["retained"],
        )
    if "bound" in log:
        print("Upper bound on one required component", log["bound"]["upper"])
    print(
        "Historical pairs",
        z["after"]["historical_pairs"],
        "depth pairs",
        z["after"]["positive_depth_pairs"],
    )


if __name__ == "__main__":
    main()
