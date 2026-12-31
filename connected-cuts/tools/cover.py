"""Cut conflicts on a sampled grid while charging damage to each component."""

from __future__ import annotations
from dataclasses import dataclass
from heapq import heappop, heappush
import numpy as np
from numba import njit


def index(rows, size):
    counts = np.bincount(rows.ravel(), minlength=size)
    ptr = np.concatenate((np.array([0], np.int64), np.cumsum(counts, dtype=np.int64)))
    ids = np.argsort(rows.ravel(), kind="stable") // rows.shape[1]
    return ptr, ids


@dataclass
class Incidence:
    vertices: np.ndarray
    touch: np.ndarray
    covers: np.ndarray
    cover_ptr: np.ndarray
    cover_edges: np.ndarray
    price_ptr: np.ndarray
    price_ids: np.ndarray


def build(grid, pairs):
    h, w = grid.valid.shape
    corner = pairs + pairs // (w - 1)
    edge_vertices = (corner[:, :, None] + np.array([0, 1, w, w + 1])).reshape(-1, 8)
    nodes, ix = np.unique(edge_vertices.ravel(), return_inverse=True)
    ix = ix.reshape(-1, 8).astype(np.int64, copy=False)
    i, j = np.divmod(nodes, w)
    y = i[:, None] + np.array([-1, -1, 0, 0])
    x = j[:, None] + np.array([-1, 0, -1, 0])
    # Sentinel has zero area and no effect on incremental costs.
    touch = np.where((y >= 0) & (y < h - 1) & (x >= 0) & (x < w - 1), y * (w - 1) + x, grid.ok.size)
    return Incidence(nodes, touch, ix, *index(ix, len(nodes)), *index(touch, grid.ok.size + 1))


@njit
def select(price, touch, edges, cptr, eids, qptr, vids, allow, bias):
    n = len(touch)
    gains = cptr[1:] - cptr[:-1]
    cut = np.zeros(n, np.bool_)
    used = np.zeros(len(edges), np.int64)
    fees = np.zeros(n, np.float64)
    marked = np.zeros(len(price), np.bool_)
    clock = np.zeros(n, np.int64)
    todo = np.empty(n, np.int64)
    order = np.empty(n, np.int64)
    queue = [(1.0e300, np.int64(-1), np.int64(-1))]
    count = 0
    for i in range(n):
        for q in touch[i]:
            fees[i] += price[q]
        if allow[i] and gains[i]:
            heappush(queue, ((fees[i] + bias) / gains[i], np.int64(i), np.int64(0)))
    remaining = len(edges)
    while remaining:
        prior, key, stamp = heappop(queue)
        if key < 0:
            raise ValueError("Locked vertices prevent covering a conflict")
        if clock[key] != stamp or cut[key] or not gains[key]:
            continue
        cut[key] = True
        order[count] = key
        count += 1
        seen = 0
        for q in touch[key]:
            if marked[q] or price[q] == 0.0:
                continue
            marked[q] = True
            for k in range(qptr[q], qptr[q + 1]):
                j = vids[k]
                fees[j] = max(0.0, fees[j] - price[q])
                if clock[j] != count:
                    clock[j] = count
                    todo[seen] = j
                    seen += 1
        for k in range(cptr[key], cptr[key + 1]):
            edge = eids[k]
            used[edge] += 1
            if used[edge] > 1:
                continue
            remaining -= 1
            for j in edges[edge]:
                gains[j] -= 1
                if clock[j] != count:
                    clock[j] = count
                    todo[seen] = j
                    seen += 1
        for i in range(seen):
            j = todo[i]
            if not cut[j] and gains[j] and allow[j]:
                heappush(queue, ((fees[j] + bias) / gains[j], np.int64(j), np.int64(count)))
    for k in range(count - 1, -1, -1):
        i = order[k]
        needed = False
        for j in range(cptr[i], cptr[i + 1]):
            if used[eids[j]] <= 1:
                needed = True
                break
        if not needed:
            cut[i] = False
            for j in range(cptr[i], cptr[i + 1]):
                used[eids[j]] -= 1
    return cut


def priced(grid, links, price, lock=None, penalty=1.0e-7):
    if price.shape != grid.ok.shape or np.any(price < 0) or not np.isfinite(price).all():
        raise ValueError("Invalid quad price")
    allowed = np.ones(links.vertices.shape, bool)
    if lock is not None:
        if lock.dtype != bool or lock.shape != grid.valid.shape:
            raise ValueError("Invalid lock mask")
        allowed &= ~lock.ravel()[links.vertices]
    fees = np.concatenate((price.ravel().astype(np.float64), np.array([0.0])))
    choice = select(
        fees,
        links.touch,
        links.covers,
        links.cover_ptr,
        links.cover_edges,
        links.price_ptr,
        links.price_ids,
        allowed,
        float(penalty),
    )
    m = np.zeros(grid.valid.shape, bool)
    m.ravel()[links.vertices[choice]] = True
    if not choice[links.covers].any(axis=1).all():
        raise ArithmeticError("Failed conflict cover")
    return m


def weight(grid, exponent):
    scale = np.ones(len(grid.total), float)
    scale[grid.core] = (grid.total.max() / grid.total[grid.core]) ** exponent
    return grid.area * scale[grid.labels]
