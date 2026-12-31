"""Generate a one-voxel area obstruction on the dense example in a fresh directory."""

from pathlib import Path
import time, itertools, json, argparse
from fractions import Fraction
from motion_bound import best_pairs, verify
from acquire import get_case
from grid import read, conflicts
import numpy as np
import highspy


def patterns():
    star = [[-11, -1, -10], [-10, 1, -9], [10, -1, 9], [10, 1, 11]]
    all_sets = set(frozenset(a) for a in itertools.product(*star))
    return sorted(
        [sorted(v) for v in all_sets if not any(u < v for u in all_sets)], key=lambda r: (len(r), r)
    )


def neighbors(indices, width, height, pattern):
    r, c = np.divmod(indices, width)
    out = []
    for k in pattern:
        h = (k + 5) // 10
        y, x = r + h, c + k - 10 * h
        valid = (y >= 0) & (x >= 0) & (y < height) & (x < width)
        out.append(np.where(valid, y * width + x, height * width))
    return np.stack(out, axis=1)


def generate(cache, out, fetch=False, limit=1):
    """The search may vary with solver version. Only verified charges are used."""
    budget = Fraction(str(limit))
    if budget <= 0 or budget > 1:
        raise ValueError("Expected a limit in (0,1]")
    if out.exists() or out.resolve().is_relative_to(cache.resolve()):
        raise FileExistsError("Choose a fresh directory outside the input cache")
    if fetch:
        print("Only access and retain these data in the permitted environment.")
    src, trace = get_case(cache, "dense", fetch)
    g = read(src, trace)
    member = g.labels == 1
    edges = conflicts(trace, g)
    subset = edges[member.ravel()[edges].all(axis=1)]
    threshold = float(2 * budget) + 1.0e-6
    # Keep records only for deeply penetrating witnesses in the area core.
    robust = []
    st = time.monotonic()
    for ids, d, idx in best_pairs(g, subset):
        accept = d > threshold
        robust.append(np.column_stack((ids[accept], idx[accept])))
    marked = np.vstack(robust).astype(np.int64)
    marked = marked[np.lexsort((marked[:, 1], marked[:, 0]))]
    q = marked[:, :2].copy()
    if not len(q):
        raise ValueError("No applicable conflicts")
    out.mkdir(parents=True)
    origin = np.unique(q.ravel())
    size = g.area.size
    nbh = neighbors(origin, g.ok.shape[1], g.ok.shape[0], [-11, -10, -9, -1, 0, 1, 9, 10, 11])
    active = np.unique(nbh.ravel())
    lookup = np.full(size + 1, -1, np.int64)
    lookup[active] = np.arange(len(active))
    prices = np.r_[(member * g.area).ravel(), 0.0]
    total = prices.sum()
    cost = prices[active] / 400.0
    n = len(cost)
    h = highspy.Highs()
    for k, v in dict(
        threads=1,
        presolve="on",
        solver="simplex",
        time_limit=900.0,
        output_flag=False,
        simplex_strategy=1,
        random_seed=13,
    ).items():
        check = h.setOptionValue(k, v)
        if check != highspy.HighsStatus.kOk:
            raise RuntimeError("Solver option " + k)
    if (
        h.addCols(
            n,
            cost,
            np.zeros(n),
            np.ones(n),
            0,
            np.zeros(n + 1, np.int32),
            np.array([], np.int32),
            np.array([], float),
        )
        != highspy.HighsStatus.kOk
    ):
        raise RuntimeError("Solver initialization")
    data = []

    def rows(key, idx, weights, rhs):
        N, t = idx.shape
        if not N:
            return
        cols = lookup[idx]
        if cols.min() < 0:
            raise ValueError("Missing neighbor")
        if (np.diff(np.sort(cols, axis=1), axis=1) == 0).any():
            raise ValueError("Repeating neighbor")
        stat = h.addRows(
            N,
            np.full(N, rhs, float),
            np.full(N, highspy.kHighsInf),
            N * t,
            np.arange(0, N * t + 1, t, dtype=np.int32),
            cols.ravel().astype(np.int32),
            np.tile(np.array(weights, float), N),
        )
        if stat != highspy.HighsStatus.kOk:
            raise RuntimeError("Solver constraint setup")
        data.append([key, idx.copy()])

    rows("contact", q, [1.0, 1.0], 1.0)
    if len(q):
        import scipy.sparse as sp

        mat = sp.csr_matrix((np.ones(len(q), np.int32), tuple(lookup[q].T)), shape=(n, n))
        tri = []
        for i, j in lookup[q]:
            others = np.intersect1d(
                mat.indices[mat.indptr[i] : mat.indptr[i + 1]],
                mat.indices[mat.indptr[j] : mat.indptr[j + 1]],
                assume_unique=True,
            )
            for t in others:
                tri.append([i, j, t])
        if tri:
            rows("triangle", active[np.asarray(tri, int)], [1.0, 1.0, 1.0], 2.0)
        print("triangles", len(tri), flush=True)
    pool = []
    for pattern in patterns():
        nbr = neighbors(origin, g.ok.shape[1], g.ok.shape[0], pattern)
        test = (prices[nbr] > 0.0).all(1)
        pool.append((pattern, origin[test], nbr[test]))
    print("capacity", len(q), len(origin), n, len(pool), flush=True)
    for iteration in range(12):
        h.run()
        obj = h.getObjectiveValue()
        state = h.getModelStatus()
        sol = h.getSolution()
        print(
            iteration,
            state,
            round(obj * 400.0 / total, 9),
            len(sol.row_dual),
            round(time.monotonic() - st, 2),
            flush=True,
        )
        if not sol.dual_valid:
            raise ValueError("No dual")
        vec = np.zeros(size + 1)
        vec[active] = np.asarray(sol.col_value)
        count = 0
        y = np.maximum(0.0, np.asarray(sol.row_dual)) * 400.0
        dual = []
        val = 0
        num = np.floor(y * 1.0e6).astype(np.int64)
        fill = np.zeros(size + 1, np.int64)
        for key, idx in data:
            direction = -1 if isinstance(key, list) else 1
            chosen = num[count : count + len(idx)]
            nonzero = chosen > 0
            count += len(idx)
            if not nonzero.any():
                continue
            seen = idx[nonzero]
            charge = chosen[nonzero]
            if direction == 1:
                val += int(charge.sum()) * (2 if key == "triangle" else 1)
            for j in range(idx.shape[1]):
                np.add.at(fill, seen[:, j], charge * (direction if j == 0 else 1))
            dual.append((key, seen, charge))
        if count != len(y):
            raise ValueError("Missing dual entries")
        val -= int(np.maximum(0, fill - np.floor(prices * 1.0e6).astype(np.int64) + 1).sum())
        bound = val / 1.0e6 / total
        print("rounded", round(bound, 10), flush=True)
        if bound > 0.1 or state != highspy.HighsModelStatus.kOptimal:
            break
        add = 0
        for pattern, center, b in pool:
            need = vec[center] - vec[b].sum(1) > 1.0e-6
            if need.any():
                rows(
                    pattern,
                    np.column_stack([center[need], b[need]]),
                    [-1] + [1] * len(pattern),
                    0.0,
                )
                add += int(need.sum())
        print("violations", add, flush=True)
        if not add:
            break
        h.setOptionValue("presolve", "off")

    active_edges = []
    for key, items, charge in dual:
        if key in ("contact", "triangle"):
            for a, b in itertools.combinations(items.T, 2):
                active_edges.append(np.sort(np.column_stack((a, b)), axis=1))
    required = np.unique(np.vstack(active_edges), axis=0)
    location = np.searchsorted(q[:, 0] * size + q[:, 1], required[:, 0] * size + required[:, 1])
    chosen = marked[location]
    if not np.array_equal(chosen[:, :2], required):
        raise ValueError("Unknown edge in packing")
    with (out / "witness.npz").open("xb") as f:
        np.savez_compressed(f, witness=chosen)
    with (out / "terms.npz").open("xb") as f:
        desc = json.dumps([key for key, _, _ in dual])
        np.savez_compressed(
            f,
            desc=desc,
            threshold=threshold,
            **{
                str(i): np.column_stack((items, charge))
                for i, (_, items, charge) in enumerate(dual)
            },
        )
    with np.load(out / "witness.npz", allow_pickle=False) as f:
        selected = f["witness"]
    with np.load(out / "terms.npz", allow_pickle=False) as f:
        terms = [(key, f[str(i)]) for i, key in enumerate(json.loads(str(f["desc"])))]
    result = verify(g, 1, selected, terms, budget)
    result["solver_version"] = h.version()
    result["candidate_edges"] = len(q)
    result["wall_seconds"] = time.monotonic() - st
    with (out / "certificate.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fetch", action="store_true", help="Access licensed data if authorized")
    p.add_argument(
        "--limit", default="1", help="Maximum L2 motion in voxels, as a rational or decimal"
    )
    result = generate(**vars(p.parse_args()))
    print("Exact check", json.dumps(result, indent=2))
    if not result["excludes_ninety_percent"]:
        print("Inconclusive. A weak bound is not evidence of feasibility.")
