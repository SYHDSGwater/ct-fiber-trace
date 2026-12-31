"""Localized piece checks agree with an independent global correspondence."""

from __future__ import annotations
import os
import unittest
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

from component_cut import export
from example_geometry import save_surface, bridge
from grid import retained
from test_revise import grid
from piece_guard import defects, protect, verify
from revise import execute, exposure


class Components(unittest.TestCase):
    def comparable(self, a, b, no_joins):
        loss, gain, details = defects(a, b, no_joins)
        self.assertTrue(np.all(~loss | (a & ~b)))
        self.assertTrue(np.all(~gain | (b & ~a)))
        self.assertEqual(not (loss.any() or gain.any()), verify(a, b, no_joins))
        self.assertEqual(set(details), {"edge", "corner"})

    def test_exhaustive_two_by_two(self):
        masks = [((i >> np.arange(4)) & 1).reshape(2, 2) > 0 for i in range(16)]
        for old in masks:
            for new in masks:
                for separate in [False, True]:
                    self.comparable(old, new, separate)

    def test_random_changes(self):
        rng = np.random.default_rng(43006)
        for _ in range(220):
            shape = tuple(rng.integers(2, 21, 2))
            a = rng.random(shape) < rng.uniform(0.03, 0.97)
            b = a ^ (rng.random(shape) < rng.uniform(0, 0.4))
            for separate in [False, True]:
                self.comparable(a, b, separate)

    def test_edge_and_corner(self):
        a = np.eye(2, dtype=bool)
        b = np.ones_like(a)
        self.assertTrue(verify(a, b, False))
        self.assertFalse(verify(a, b, True))
        self.assertFalse(verify(b, a, False))
        self.assertFalse(verify(a, ~a, False))
        self.assertFalse(verify(a, np.zeros_like(a)))
        self.assertFalse(verify(np.zeros_like(a), a))

    def test_undoing_removal_reinstates_witness(self):
        g = grid()
        a = np.zeros_like(g.valid)
        a[8, 4] = a[4, 3] = True
        b = np.zeros_like(a)
        b[:, 15] = True
        w = g.ok.shape[1]
        p = np.array([[8 * w + 4, 8 * w + 15]], np.int64)
        result, log = protect(g, a, b, p, p, np.zeros_like(a), True)
        self.assertTrue(result[8, 4])
        self.assertEqual(int(result.sum()), 1)
        self.assertFalse(exposure(retained(g, result), p).any())
        self.assertTrue(verify(retained(g, a), retained(g, result), True))
        self.assertTrue(log["accepted"])
        self.assertEqual(len(log["rollback"]), 1)
        self.assertGreater(log["rollback"][0]["including_witnesses"], log["rollback"][0]["local"])

    def test_join_is_optional(self):
        g = grid()
        b = np.zeros_like(g.valid)
        a = b.copy()
        a[:, 13] = True
        p = np.empty((0, 2), np.int64)
        joined, j = protect(g, a, b, p, p, b)
        self.assertTrue(j["accepted"])
        self.assertFalse(joined.any())
        separate, f = protect(g, a, b, p, p, b, True)
        self.assertFalse(f["accepted"])
        np.testing.assert_array_equal(separate, a)
        with self.assertRaises(ValueError):
            protect(g, a, b, p, p, a)

    @unittest.skipUnless(os.environ.get("CC_TEST_EXTENDED"), "Requires the extended binary")
    def test_revise_with_guard(self):
        g, _ = bridge()
        a = np.zeros_like(g.valid)
        a[:, 80] = g.valid[:, 80]
        b = np.zeros_like(a)
        b[:, 201] = g.valid[:, 201]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src = save_surface(root / "input", g)
            first = export(src, root / "left", g, a, {})
            second = export(src, root / "right", g, b, {})
            for flag in (False, True):
                result = execute(
                    src,
                    first,
                    [second],
                    root / str(flag),
                    os.environ["CC_TEST_EXTENDED"],
                    keep_pieces=True,
                    no_joins=flag,
                )
                self.assertTrue(result["checked"])
                self.assertEqual(result["revision"]["pieces"]["no_joins"], flag)
                self.assertEqual(result["after"]["union_pairs"], 0)


if __name__ == "__main__":
    unittest.main()
