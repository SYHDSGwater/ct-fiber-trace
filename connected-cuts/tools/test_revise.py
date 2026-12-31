"""Brute-force and round-trip checks for directed recombination."""

import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import numpy as np
from scipy import ndimage as ndi

from component_cut import export
from example_geometry import bridge, save_surface
from grid import from_arrays, retained
from merge_graph import maximize, graph, offer
from revise import revise, execute, exposure, status, record
from strip_cost import cells, CROSS


def grid():
    y, x = np.indices((19, 27))
    xyz = np.stack([x + 12, y + 24, x * 0 + 9], axis=2).astype(np.float32)
    return from_arrays(xyz, np.ones(x.shape, bool))


def case():
    g = grid()
    pos = lambda r, c: r * g.ok.shape[1] + c
    pairs = np.array([[pos(1, 1), pos(5, 8)], [pos(10, 2), pos(16, 22)]], dtype=np.int64)
    prior = np.zeros_like(g.valid)
    prior[5, 8] = True
    prior[17, 23] = True
    rival = np.zeros_like(prior)
    rival[1, 1] = True
    rival[10, 3] = True
    return g, pairs, prior, rival


def exact(g, v, rate):
    a = retained(g, v)
    t = ndi.binary_erosion(g.valid & ~v, CROSS, iterations=3)
    b = g.ok & cells(t)
    return g.area[a].sum() + rate * g.area[b].sum()


class Recombine(unittest.TestCase):
    def test_integer_closure(self):
        rng = np.random.default_rng(22089)
        for n in range(2, 10):
            choices = np.array(list(product([False, True], repeat=n)))
            for _ in range(5):
                weights = rng.uniform(-2.0, 2.0, n)
                arcs = np.argwhere(rng.random((n, n)) < 0.18)
                arcs = arcs[arcs[:, 0] != arcs[:, 1]]
                arcs = np.repeat(arcs, 6, axis=0)
                fixed = np.flatnonzero(rng.random(n) < 0.07)
                y, r = maximize(weights, arcs, fixed)
                legal = ~(choices[:, arcs[:, 0]] & ~choices[:, arcs[:, 1]]).any(1) & ~choices[
                    :, fixed
                ].any(1)
                m = np.floor(np.abs(weights) * r["units_per_area"]).astype(np.int64) * np.sign(
                    weights
                )
                self.assertEqual(r["profit"], max(choices[legal] @ m))
                self.assertEqual(r["profit"], y @ m)
                self.assertEqual(r["profit"] + r["flow"], r["upper"])

    def test_protected_conflicts(self):
        g, p, a, b = case()
        t = graph(g, p, a, b)
        for ratio in [0.0, 0.05, 0.25, 1.0]:
            q, r = offer(a, t, ratio)
            self.assertFalse(exposure(retained(g, q), p).any())
            self.assertGreaterEqual(exact(g, q, ratio), exact(g, a, ratio) - 1.0e-6)
            self.assertGreaterEqual(exact(g, q, ratio), exact(g, b, ratio) - 1.0e-6)
            self.assertEqual(r["variables"], 4)
        with self.assertRaises(ValueError):
            offer(a, t, -0.1)

    def test_linear_surrogate_bounds_real_change(self):
        rng = np.random.default_rng(415)
        g, p, a, b = case()
        rate = 0.25
        for _ in range(8):
            a = a | (rng.random(a.shape) < 0.003)
            b = b | (rng.random(b.shape) < 0.004)
            t = graph(g, p, a, b)
            m = len(t.variables)
            if m > 11:
                break
            w = t.weights.copy()
            w[t.raw_end :] *= rate
            e = t.edges
            for bits in product([False, True], repeat=m):
                cut = a.copy()
                cut.flat[t.variables] = np.logical_xor(cut.flat[t.variables], bits)
                switch = np.zeros(len(w), bool)
                switch[:m] = bits
                gains = e[e[:, 0] >= m]
                costs = e[e[:, 1] >= m]
                switch[w > 0] = True
                switch[gains[~switch[gains[:, 1]], 0]] = False
                switch[costs[switch[costs[:, 0]], 1]] = True
                bound = w[switch].sum()
                change = exact(g, cut, rate) - exact(g, a, rate)
                self.assertLessEqual(bound, change + 1.0e-9)
                if not any(bits) or all(bits):
                    self.assertAlmostEqual(change, bound)

    def test_extra_witness_can_block_one_change(self):
        g, p, a, b = case()
        more = np.array([[p[0, 1], p[1, 0] + 8]])
        union = np.concatenate([p, more])
        t = graph(g, union, a, b)
        self.assertEqual(len(t.forbidden), 1)
        m, whole, z = revise(g, a, [b], p, union)
        np.testing.assert_array_equal(whole, a)
        self.assertTrue(m[5, 8])
        self.assertEqual(z["offers"][0]["status"], "new depth exposure")
        self.assertEqual(z["new_pairs"], 0)
        locked = b & ~a
        with self.assertRaises(ValueError):
            revise(g, a, [b], p, union, locked)

    def test_global_guard_beats_a_full_swap(self):
        g = grid()
        a = np.zeros_like(g.valid)
        b = a.copy()
        a[6, 6] = True
        b[12, 20] = True
        p = np.empty((0, 2), dtype=np.int64)
        cut, whole, result = revise(g, a, [b], p, p)
        self.assertFalse(cut.any())
        np.testing.assert_array_equal(whole, a)
        self.assertTrue(result["choice"].startswith("local"))
        self.assertEqual(status(result["baseline"], result["selection"]), "improves")
        self.assertEqual(result["restored"], 1)
        self.assertEqual(result["newly_omitted"], 0)
        same = record(g, a, retained(g, a))
        self.assertEqual(status(same, same), "tie")
        self.assertEqual(status(same, dict(same, raw=same["raw"] - 0.0001)), "coverage loss")
        self.assertEqual(status(same, dict(same, fallback=True)), "empty strip")
        with self.assertRaises(ValueError):
            revise(g, a, [], p, p)

    @unittest.skipUnless(os.environ.get("CC_TEST_EXTENDED"), "Requires the extended binary")
    def test_cli_delivery(self):
        g, _ = bridge()
        a = np.zeros_like(g.valid)
        a[:, 80] = g.valid[:, 80]
        b = np.zeros_like(g.valid)
        b[:, 201] = g.valid[:, 201]
        with TemporaryDirectory() as d:
            root = Path(d)
            src = save_surface(root / "source", g)
            prior = export(src, root / "a", g, a, {})
            other = export(src, root / "b", g, b, {})
            info = execute(src, prior, [other], root / "out", os.environ["CC_TEST_EXTENDED"])
            self.assertTrue(info["checked"])
            self.assertEqual(info["after"]["union_pairs"], 0)
            with self.assertRaises(ValueError):
                execute(src, prior, [other], root / "out", os.environ["CC_TEST_EXTENDED"])


if __name__ == "__main__":
    unittest.main()
