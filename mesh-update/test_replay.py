"""Independent small exercises for the local repair and window lists."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
import numpy as np
import update
from paired_io import Pair, locks, read_pair, write_new
from fixed_search import propose, snap
from dual_guard import strict_update, edge_support
from survey import windows


def incident():
    a = np.full((4, 10, 3), -1.0, np.float32)
    # Two nearly parallel isolated input rectangles. One crosses the other
    # in a small region. The limit on an extra correction is one working voxel.
    y, x = np.indices((4, 4))
    a[:, :4] = np.stack([10 + 0.0 * y, 20.0 + 4 * y, 30.0 + 4 * x], axis=2)
    a[:, 6:] = np.stack(
        [10.16 - 0.13 * (x == 0) - 0.16 * (y == 1), 20.0 + 4 * y + 0.7, 30.0 + 4 * x + 0.6], axis=2
    )
    v = a[:, :, 0] >= 0
    return Pair(a, a.copy(), v, 4.0, 2, "example")


class Fixed(unittest.TestCase):
    def test_quadratic(self):
        x = np.array([-3.0, -0.3, 0.125, 4.0, 8.0])
        m = np.array([1.0, 1.8, 12.0, 0.5, 0.7])
        p = np.array([0.125, 1.5, 0.0, -1.0, 2.5])

        def objective(u):
            z = u - p
            return 0.5 * np.dot(z, m * z), m * z

        q = propose(objective, x)
        np.testing.assert_allclose(q.x, p, atol=1.0e-6)
        np.testing.assert_array_equal(q.x, snap(q.x))
        np.testing.assert_array_equal(q.x, propose(objective, x).x)
        for k in (0, -2, True):
            with self.assertRaises(ValueError):
                propose(objective, x, memory=k)

    def test_locked_incident(self):
        p = incident()
        original, added = strict_update(p, p.valid.copy(), repair=True, solver="fixed")
        self.assertGreater(original.report["baseline"]["intersections"], 0)
        self.assertEqual(original.report["repair"]["status"], "declined")
        np.testing.assert_array_equal(p.a, original.points)
        self.assertFalse(added.any())

    def test_recheck_and_serialize(self):
        p = incident()
        frozen = locks(p, spots=[(3, 3, 1)])
        x, t = strict_update(p, frozen, repair=True, solver="fixed")
        z = x.report
        self.assertGreater(z["baseline"]["intersections"], 0)
        self.assertTrue(t.any())
        self.assertLessEqual(t.max(), p.spacing / 4)
        self.assertEqual(z["output"]["by_diagonal"], [0, 0])
        self.assertEqual(z["output"]["added_close"], 0)
        np.testing.assert_array_equal(
            edge_support(p.a, p.valid, 15.0), edge_support(x.points, p.valid, 15.0)
        )
        np.testing.assert_array_equal(x.points[frozen], p.a[frozen])
        with TemporaryDirectory() as where:
            d = Path(where) / "delivery"
            r = write_new(p, x, d, viewer=False, repair_motion=t)
            meta = json.loads((d / "report.json").read_bytes())
            self.assertEqual(r["output_sha256"], meta["output_sha256"])
            grid = d / r["edit_folder"]
            reread = read_pair(grid, grid, 2)
            np.testing.assert_array_equal(reread.a[p.valid], x.points[p.valid])

    def test_budget_and_invalid_solver(self):
        p = incident()
        with self.assertRaises(ValueError):
            strict_update(p, locks(p), repair=True, solver="other")
        old, _ = strict_update(p, locks(p), 1.0e-6, repair=True, solver="fixed")
        self.assertEqual(old.report["repair"]["status"], "declined")
        np.testing.assert_array_equal(old.points, p.a)
        args = update.cli().parse_args(["demo", "unused", "--solver", "fixed"])
        with self.assertRaises(ValueError):
            update.run(args)

    def test_window_plan(self):
        rows = windows("near") + windows("far")
        self.assertEqual(len(rows), 53)
        self.assertEqual(windows("far", "regular", (7050, 20)), [("regular", 7050, 20, 65)])
        self.assertEqual(len(windows("near", "fresh")), 8)
        self.assertEqual(len(windows("far", "fresh")), 16)
        old = {item[1] + i for item in rows if item[0] == "regular" for i in range(0, 257)}
        self.assertTrue(
            all(item[1] + i not in old for item in rows if item[0] == "fresh" for i in range(257))
        )
        with self.assertRaises(ValueError):
            windows("near", "targeted")


if __name__ == "__main__":
    unittest.main()
