"""Fixed-anchor and reassigned-geometry support summaries for ordered traces."""

import numpy as np
from fiber_paths import longest, RADII


def counts(a, b, eps=1.0e-6):
    d = b - a
    return [int((d > eps).sum()), int((np.abs(d) <= eps).sum()), int((d < -eps).sum())]


class Totals:
    def __init__(self, step, index, tags):
        self.step = step
        self.index = index
        self.tags = tags
        self.ids = np.repeat(np.arange(len(index) - 1, dtype=np.int32), np.diff(index))
        self.observed = {}
        self.runs = {}
        self.vectors = {}
        self.rows = 0

    def add(self, arms):
        if self.rows and set(arms) != set(self.observed):
            raise ValueError("Unpaired input")
        self.rows += 1
        for name, entries in arms.items():
            if name not in self.observed:
                self.observed[name] = np.zeros((len(RADII), len(self.step)), bool)
                self.runs[name] = np.zeros((len(RADII), len(self.tags)), float)
                self.vectors[name] = []
            parts = []
            for k, ids in enumerate(entries):
                if ids.size and (
                    ids.min() < 0
                    or ids.max() >= len(self.step)
                    or np.any(np.diff(ids) <= 0)
                    or np.any(self.step[ids] <= 0)
                ):
                    raise ValueError("Malformed links")
                if k and len(entries[k - 1]):
                    positions = np.searchsorted(ids, entries[k - 1])
                    if np.any(positions >= len(ids)) or not np.array_equal(
                        ids[positions], entries[k - 1]
                    ):
                        raise ValueError("A smaller radius must be a subset of the next one")
                self.observed[name][k, ids] = True
                runs = longest(ids, self.step, self.index)
                self.runs[name][k] = np.maximum(self.runs[name][k], runs)
                parts.append(float(self.step[ids].sum()))
            self.vectors[name].append(parts)

    def links_per_fiber(self, name, k):
        obs = self.observed[name][k]
        return np.bincount(self.ids[obs], weights=self.step[obs], minlength=len(self.tags))

    def stats(self, contrasts):
        out = {}
        for k, r in enumerate(RADII):
            fibers = {name: self.links_per_fiber(name, k) for name in self.observed}
            totals = {}
            for name, v in fibers.items():
                flags = self.observed[name][k]
                if k and np.any(self.observed[name][k - 1] & ~flags):
                    raise ValueError("Non-monotone support")
                runs = self.runs[name][k]
                vector = np.array(self.vectors[name])[:, k]
                if np.any(runs > v + 1.0e-6):
                    raise ArithmeticError("Single-chart run exceeds pooled length")
                totals[name] = dict(
                    steps=int(flags.sum()),
                    fibers=int((v > 0).sum()),
                    exports=int((vector > 0).sum()),
                    length_mm=float(v.sum() / 1000),
                    sum_with_repeats_mm=float(vector.sum() / 1000),
                    explicit_mm=float(v[self.tags == 1].sum() / 1000),
                    at_least_one_mm=int((runs >= 1000.0).sum()),
                    longest_sum_mm=float(runs.sum() / 1000),
                )
            results = {}
            for ref, candidate in contrasts:
                a, b = self.observed[ref][k], self.observed[candidate][k]
                x, y = self.runs[ref][k], self.runs[candidate][k]
                va, vb = np.array(self.vectors[ref])[:, k], np.array(self.vectors[candidate])[:, k]
                added = b & ~a
                lost = a & ~b
                gain = float(self.step[added].sum() / 1000)
                cost = float(self.step[lost].sum() / 1000)
                diff = fibers[candidate] - fibers[ref]
                if abs(gain - cost - diff.sum() / 1000) > 1.0e-6:
                    raise ArithmeticError("Different step totals")
                results[candidate + "_vs_" + ref] = dict(
                    gained_mm=gain,
                    lost_mm=cost,
                    net_mm=gain - cost,
                    gained_steps=int(added.sum()),
                    lost_steps=int(lost.sum()),
                    exports=counts(va, vb),
                    fibers=counts(fibers[ref], fibers[candidate]),
                    longest_run_per_fiber=counts(x, y),
                    net_longest_mm=float((y - x).sum() / 1000),
                    explicit_net_mm=float(diff[self.tags == 1].sum() / 1000),
                    shape_tag_net_mm=float(diff[self.tags == 2].sum() / 1000),
                    other_net_mm=float(diff[self.tags == 0].sum() / 1000),
                    max_added_mm_per_fiber=float(max(0.0, diff.max()) / 1000),
                    max_lost_mm_per_fiber=float(max(0.0, -diff.min()) / 1000),
                )
            out[str(int(r))] = dict(totals=totals, changes=results)
        return dict(
            n=self.rows,
            traces=len(self.tags),
            explicit_frame=int((self.tags == 1).sum()),
            shape_tag=int((self.tags == 2).sum()),
            eligible_steps=int((self.step > 0).sum()),
            total_length_mm=float(self.step.sum() / 1000),
            radius_um=out,
        )
