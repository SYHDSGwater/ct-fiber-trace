"""Exercise both component conventions and nearest-face fiber assignments."""

from __future__ import annotations
import unittest
import numpy as np
import component_retry as cr
from example_geometry import bridge
from fiber_paths import TraceIndex, to_high, links, longest, trace_steps, keep_steps, PITCH
from fiber_score import Totals
from grid import from_arrays, retained
from overlap import distance2
from strip_solver import solve


def plane(h, w):
    r, c = np.indices((h, w))
    xyz = np.stack((c, r, np.ones_like(r)), axis=2).astype(np.float32)
    return from_arrays(xyz, np.ones((h, w), bool))


class Retry(unittest.TestCase):
    def test_corner_changes_denominator(self):
        x = plane(3, 3)
        v = x.valid.copy()
        v[0, 2] = v[2, 0] = False
        g = from_arrays(x.xyz, v)
        self.assertEqual(len(cr.original(g, 4)[2]), 2)
        self.assertEqual(len(cr.original(g, 8)[2]), 1)
        for t in [4, 8]:
            self.assertEqual(cr.measure(g, g.ok, t, cr.original(g, t))["minimum"], 1.0)
        with self.assertRaises(ValueError):
            cr.original(g, 6)

    def test_accounting(self):
        x = plane(3, 5)
        pairs = np.array([[0, 7]], np.int64)
        for t in [4, 8]:
            parts = cr.original(x, t)
            obstruction = cr.bound(x, parts, 1, pairs)
            self.assertTrue(obstruction["excludes_ninety"])
            self.assertGreaterEqual(obstruction["upper"], 0.875)
            self.assertLess(obstruction["upper"], 0.876)
            mask = np.zeros_like(x.valid)
            mask[0, 0] = True
            reused, log = cr.retry(x, pairs, mask, t)
            self.assertIn("bound", log)
            np.testing.assert_array_equal(mask, reused)
            with self.assertRaises(ValueError):
                cr.retry(x, pairs, mask, t, mask)

    def test_small_cover(self):
        x = plane(13, 14)
        ids = np.flatnonzero(x.ok)
        for t in [4, 8]:
            sol, record = cr.local_solution(x, ids, np.array([[0, 155]], np.int64), t)
            self.assertEqual(record["status"], "solution")
            self.assertEqual(sol.sum(), len(ids) - 1)
            self.assertFalse(sol[0] and sol[-1])
            with self.assertRaises(ValueError):
                cr.retry(x, np.array([[0, 155]], np.int64), np.zeros_like(x.valid), t)

    def test_corner_cut(self):
        s, pairs = bridge()
        prior, info = solve(s, pairs)
        again, record = cr.retry(s, pairs, prior, 8)
        self.assertEqual(record["status"], "already passes")
        np.testing.assert_array_equal(again, prior)
        active = retained(s, again)
        with self.assertRaises(ValueError):
            cr.retry(s, pairs, prior, 4, seconds=np.nan)
        self.assertTrue(active.any())


class Fibers(unittest.TestCase):
    def test_inverse_axes(self):
        a = np.array([[0, 2, 0, 10], [-3, 0, 0, 30], [0, 0, 4, -50]], float)
        g = plane(12, 15)
        target = g.xyz @ a[:, :3].T + a[:, 3]
        np.testing.assert_allclose(to_high(target, a), g.xyz, atol=1.0e-11)
        with self.assertRaises(ValueError):
            to_high(target, np.eye(4))

    def test_brute(self):
        rng = np.random.default_rng(1181)
        grid = plane(8, 9)
        xyz = grid.xyz.astype(float) * 49.0 - 147.0
        xyz[:, :, 2] += rng.random(xyz.shape[:2]) * 20.0
        xyz[3, 4] = xyz[2, 4]
        points = rng.random((340, 3)) * [460.0, 500.0, 130.0] + [-210.0, -230.0, -145.0]
        points[:2] = xyz[3, 4]
        ok = rng.random(grid.ok.shape) > 0.16
        ok[2, 3] = True
        r = 35.0
        ids, faces, dist = TraceIndex(points).assign(xyz, ok, r)
        best = np.full((len(points), 2), np.inf)
        tag = np.full((len(points), 2), -1)
        for u, v in zip(*np.nonzero(ok)):
            i = u * ok.shape[1] + v
            a, b, c, d = xyz[u : u + 2, v : v + 2].reshape(-1, 3)
            for k, p in enumerate(points):
                for t, cost in enumerate(
                    [
                        min(distance2(p, a, b, d), distance2(p, a, d, c)),
                        min(distance2(p, a, b, c), distance2(p, b, d, c)),
                    ]
                ):
                    if cost < best[k, t]:
                        best[k, t] = cost
                        tag[k, t] = i
        keep = np.flatnonzero(best.max(1) <= r * r)
        np.testing.assert_array_equal(ids, keep)
        np.testing.assert_array_equal(faces, tag[ids])
        np.testing.assert_allclose(dist, np.sqrt(best[ids]) * PITCH, atol=1.0e-10)

    def test_fixed_witnesses(self):
        x = plane(2, 5)
        pts = np.array(
            [
                [0.1, 0.0, 1.0],
                [0.9, 0.0, 1.0],
                [1.4, 0.0, 1.0],
                [2.4, 0.0, 1.0],
                [2.5, 0.0, 1.0],
                [3.4, 0.0, 1.0],
            ]
        )
        keys = np.array([0, 4, 6])
        tags = np.array([0, 1])
        assignment = TraceIndex(pts).assign(x.xyz.astype(float), x.ok)
        step = links(pts, keys)
        after = x.ok.copy()
        after[0, 1] = False
        now = keep_steps(assignment, step, dict(fresh=x.ok, trim=after))
        np.testing.assert_array_equal(now["fresh"][1], [1, 2, 3, 5])
        np.testing.assert_array_equal(now["trim"][1], [1, 5])
        np.testing.assert_allclose(
            longest(now["fresh"][1], step, keys), PITCH * np.array([2.3, 0.9])
        )
        acc = Totals(step, keys, tags)
        acc.add(now)
        acc.add(now)
        stats = acc.stats([("fresh", "trim")])["radius_um"]["40"]
        self.assertEqual(stats["totals"]["fresh"]["steps"], 4)
        self.assertAlmostEqual(stats["changes"]["trim_vs_fresh"]["lost_mm"], 1.5 * PITCH / 1000)
        with self.assertRaises(ValueError):
            trace_steps(assignment[0][::-1], *assignment[1:], step, x.ok.shape)

    def test_chart_break(self):
        x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [108.0, 0.0, 0.0]])
        step = links(x, np.array([0, 4]))
        q = np.array([[0, 0], [1, 1], [2, 5], [3, 6]])
        part = trace_steps(np.arange(4), q, np.zeros((4, 2)), step, (1, 8))
        np.testing.assert_array_equal(part[0], [1])
        self.assertEqual(step[-1], 0.0)


if __name__ == "__main__":
    unittest.main()
