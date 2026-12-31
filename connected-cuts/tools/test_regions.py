"""Local markers, input extension guards and post-resampling invariants."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import numpy as np

from grid import from_arrays
from extend_input import expand, alignment
from fine_register import translated
from fine_guard import same_components, close_sites, bad_bends, guarded
from fine_strip import deliver
from label_space import selected, deform, checked
from stos_points import locations
from resampled_traces import same_chart
from fiber_paths import TraceIndex
from point_windows import codes, summary, context
from ink_site import project
from test_chart import grid


class Marks(unittest.TestCase):
    def test_closest_point(self):
        x = np.array([[0, 0, 1], [2, 0, 1], [0, 2, 1], [2, 2, 1]], float)
        for p in ([0.8, 1.2, 0.1], [3.0, 4.0, 1.0], [1.5, 0.5, 3.0], [-1.0, 0.2, 5.0]):
            d, q, hit, n = project(np.array(p), x)
            target = np.clip(p, [0.0, 0.0, 1.0], [2.0, 2.0, 1.0])
            np.testing.assert_allclose(n, [0.0, 0.0, 1.0])
            np.testing.assert_allclose(hit, target)
            np.testing.assert_allclose(q * 2, target[:2])
            self.assertAlmostEqual(d, np.linalg.norm(target - p))

    def test_reference_groups(self):
        rows, position = selected(
            np.array([1, 2, 3, 5, 17]), np.array([False, False, False, True, False])
        )
        self.assertEqual(rows.tolist(), [0, 1, 3, 4, 6, 7, 8, 9, 10, 15, 19, 23])
        np.testing.assert_array_equal(position, [0, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4])
        s = np.eye(3, dtype=float)
        loc, cat, m = locations([("one", 0, s), ("one", 0, s[:2]), ("two", 1, s[2:])])
        self.assertEqual(m["ambiguous"], 1)
        self.assertEqual(len(cat), 2)
        self.assertEqual(len(loc), m["used"])
        with self.assertRaises(ValueError):
            locations([("one", 0, s), ("one", 1, s[:1])])

    def test_bad_file_and_tps(self):
        with TemporaryDirectory() as root:
            file = Path(root) / "not-registration.txt"
            file.write_bytes(b"new input")
            with self.assertRaises(ValueError):
                checked(file, "a" * 64)
        identity = np.c_[np.eye(3), [3.0, 2.0, -1.0]]
        control = dict(
            centre=[1.0, 0.0, 0.0],
            scale=2.0,
            control_points=[[1.0, 0.0, 0.0]],
            affine=[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            weights=[[1.0, 0.0, 0.0]],
        )
        p = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 4.0]])
        np.testing.assert_allclose(deform(p, identity, control), [[5.0, 3.0, 0.0], [3.0, 3.0, 4.0]])

    def test_superset_and_rematching(self):
        xyz = grid(16, 16)
        raw = xyz[1:-1, 1:-1].reshape(-1, 3)
        index = TraceIndex(np.vstack([raw, [[90.0, 106.0, 33.0]]]))
        final = np.ones((15, 15), bool)
        old = final.copy()
        old[:, 7] = False
        old[6, 6] = False
        a, b = same_chart(index, xyz, old, final, verify=True)
        q = len(raw) + 1
        before = codes(a, old, q)
        anchored = codes(a, final, q)
        after = codes(b, final, q)
        self.assertTrue(np.all(before <= anchored))
        self.assertTrue(np.all(before[:, 0] <= after[:, 0]))
        info = summary({"a": before, "b": after}, np.zeros(q, dtype=np.int8), ["ink"], [("a", "b")])
        self.assertGreater(
            info["classes"]["ink"]["thresholds"]["40"]["pairs"]["b_vs_a"]["gained"][2], 0
        )
        with self.assertRaises(ValueError):
            same_chart(index, xyz, final, old)
        i, z, d = b
        with self.assertRaises(ValueError):
            codes((i[::-1], z, d), final, q)
        with self.assertRaises(ValueError):
            codes((i, z, np.full_like(d, np.inf)), final, q)

    def test_context_both_diagonals(self):
        x = np.ones((19, 19), bool)
        p = 19 * 9 + 9
        cells = np.array([[p, p], [p, p + 3], [0, p], [p, np.prod(x.shape) - 1]], np.int64)
        self.assertEqual(context(x, cells).tolist(), [8, 6, 0, 0])
        x[9, 14] = False
        self.assertEqual(context(x, cells).tolist(), [4, 1, 0, 0])
        x[9, 9] = False
        self.assertEqual(context(x, cells).tolist(), [-1, -1, -1, -1])


class Expansion(unittest.TestCase):
    def test_erosion_at_fixed_phase(self):
        xyz = grid(24, 32)
        g = from_arrays(xyz, np.ones(xyz.shape[:2], bool))
        cut = np.zeros_like(g.valid)
        cut[12, 15] = True
        a, b, q = expand(g, cut, np.empty((0, 2), np.int64))
        np.testing.assert_array_equal(a[::4, ::4], b[::4, ::4])
        self.assertFalse((b & cut).any())
        self.assertTrue(q["added_quads"] > 0)
        self.assertTrue(np.all(b[a]))
        with self.assertRaises(ValueError):
            expand(g, cut.astype(float), np.empty((0, 2), np.int64))

    def test_registration(self):
        xyz = grid(18, 16)
        a = np.ones(xyz.shape[:2], bool)
        a[:, 12:] = False
        v = from_arrays(xyz, a)
        bigger = grid(21, 22)
        bigger.fill(-1.0)
        bigger[1:19, 3:19] = xyz
        u = from_arrays(bigger, bigger[:, :, 0] >= 0)
        s = [1.0, 1.0]
        self.assertFalse(alignment(v, u, s, s)["ok"])
        ids, pts, log = translated(v, u, s, s)
        self.assertEqual((log["row_shift"], log["col_shift"]), (1, 3))
        self.assertTrue(log["ok"])
        np.testing.assert_array_equal(ids, np.flatnonzero(~a))
        np.testing.assert_array_equal(pts, xyz[~a])
        self.assertFalse(translated(v, u, s, [2.0, 2.0])[2]["ok"])
        bigger[1:19, 3:19, :] += 500.0
        shifted = from_arrays(bigger, bigger[:, :, 0] >= 0)
        self.assertFalse(translated(v, shifted, s, s)[2]["ok"])

    def test_bends_and_disconnected_vertices(self):
        x = grid(5, 8)
        a = np.ones(x.shape[:2], bool)
        b = np.zeros_like(a)
        b[:, -1] = True
        self.assertFalse(close_sites(x, a, b, 1.0).any())
        x[:, -1] = x[:, 0]
        self.assertTrue(close_sites(x, a, b, 1.0)[:, -1].all())
        q = np.ones((4, 7), bool)
        y = np.zeros_like(q)
        y[:, -1] = True
        self.assertTrue(bad_bends(x, q, y)[:, -1].all())
        first = q.copy()
        first[:, 3] = False
        with self.assertRaises(ArithmeticError):
            same_components(first, q)

    @unittest.skipUnless(os.environ.get("CC_TEST_EXTENDED"), "Requires the extended binary")
    def test_no_extra_island_or_join(self):
        kernel = os.environ["CC_TEST_EXTENDED"]
        x = grid(10, 16)
        a = np.ones(x.shape[:2], bool)
        a[:, 8] = False
        old = from_arrays(x, a)
        ids = np.flatnonzero(~a)
        u, v, report = guarded(old, ids, x[~a], [1.0, 1.0], kernel)
        self.assertEqual(report["new_quads"], 0)
        self.assertTrue(report["topology_pruned"] > 0)
        np.testing.assert_array_equal(v, a)
        np.testing.assert_array_equal(u[a], x[a])
        with self.assertRaises(ValueError):
            guarded(old, ids[::-1], x[~a], [1.0, 1.0], kernel)
        with self.assertRaises(ValueError):
            guarded(old, ids, x[~a], [1.0, 0.0], kernel)
        a[:, :] = False
        a[:, :4] = True
        old = from_arrays(x, a)
        pos = np.zeros_like(a)
        pos[:, 4] = True
        pos[:, 12:] = True
        with TemporaryDirectory() as root:
            folder = Path(root) / "test"
            r, g = deliver(old, folder, np.flatnonzero(pos), x[pos], [1.0, 1.0], kernel)
            self.assertTrue(r["checked"])
            self.assertEqual(r["new_quads"], 9)
            self.assertEqual(r["surviving_vertices"], 10)
            self.assertTrue(g.valid[:, 4].all())
            self.assertFalse(g.valid[:, 12:].any())
            with self.assertRaises(FileExistsError):
                deliver(old, folder, np.flatnonzero(pos), x[pos], [1.0, 1.0], kernel)


if __name__ == "__main__":
    unittest.main()
