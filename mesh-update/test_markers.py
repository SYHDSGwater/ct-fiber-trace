"""Check observation indexing, assignment identity and paired score semantics."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from markers import put, rows_of, summarize


class Markers(unittest.TestCase):
    def test_rows_and_assignments(self):
        lattice = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        index = np.array([[0, 1], [1, 3], [0, 2], [2, 3]])
        tag = np.array([100, 300, 100, 300])
        pts = np.arange(12, dtype=float).reshape(-1, 3)
        data = SimpleNamespace(weights=np.ones((4, 2)) * 0.5, lattice=lattice, index=index)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            put(root / "fibers.npz", data, pts, tag)
            left = rows_of(root, "fibers", False)
            right = rows_of(root, "fibers", True)
            np.testing.assert_array_equal(left[0], lattice[index[:2]])
            np.testing.assert_array_equal(right[2], pts[2:])
            np.testing.assert_array_equal(left[3], right[3])
            malformed = dict(ij=lattice[index], weights=data.weights * 2, truth=pts, tag=tag)
            with (root / "patches.npz").open("xb") as f:
                np.savez(f, **malformed)
            with self.assertRaises(ValueError):
                rows_of(root, "patches", False)
            with self.assertRaises(ArithmeticError):
                put(root / "wrong.npz", data, pts[1:], tag)

    def test_paired_and_capped(self):
        x = np.array([1, 1, 2, 3])
        j = np.array([0, 1, 2, -1])
        k = np.array([0, 1, 3, -1])
        a = np.array(
            [
                [1.0, 28.0, 3.0, 0.0],
                [7.0, 7.0, 7.0, 0.0],
                [6.0, 6.0, 7.0, 0.0],
                [5.0, 5.0, 5.0, 0.0],
            ]
        )
        b = a.copy()
        b[0, 0] = 3.0
        t = summarize((x, j, a), (x, k, b))
        self.assertEqual(t["sites"], 2)
        self.assertEqual(t["groups"], 1)
        self.assertEqual(t["windows"], 2)
        self.assertEqual(t["original"]["mean_cap24"], 13.0)
        self.assertEqual(t["original"]["fraction_6_pct"], 50.0)
        self.assertEqual(t["checked"]["fraction_6_pct"], 100.0)
        self.assertEqual(summarize((x, j, a), (x, k * 0 - 1, b))["sites"], 0)
        with self.assertRaises(ValueError):
            summarize((x, j, a), (x + 1, k, b))
        b[2, 2] = np.nan
        with self.assertRaises(ValueError):
            summarize((x, j, a), (x, k, b))


if __name__ == "__main__":
    unittest.main()
