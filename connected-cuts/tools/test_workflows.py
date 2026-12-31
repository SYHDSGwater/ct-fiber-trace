"""Controlled revisions, frame union distance and refined local geometry."""

import os
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import numpy as np

from frame_union import changed, Cloud, integrate
from chart_certificate import UNIT
from chart_patch import boundary_is_simple, interpolate, planar, pull, run
from patch_relax import scale_penalty, refine, adjustment_ok
from fine_strip import write_surface
from grid import from_arrays, retained
from test_chart import grid
from upgrade import strict_starts, propose, guarded, execute
from revise import exposure


class Clean(unittest.TestCase):
    def test_discharge_extra(self):
        x = grid(23, 22)
        src = from_arrays(x, np.ones(x.shape[:2], bool))
        prior = np.zeros_like(src.valid)
        prior[9, 9] = True
        alternative = np.zeros_like(prior)
        alternative[0, 0] = True
        empty = np.empty((0, 2), np.int64)
        union = np.array([[0, 15 * 21 + 12]], np.int64)
        locks = np.zeros_like(prior)
        best, whole, report = propose(src, prior, dict(area=alternative), empty, union, locks)
        self.assertTrue(report["whole"]["accepted"])
        self.assertEqual(report["original_pairs"], 1)
        np.testing.assert_array_equal(whole, alternative)
        self.assertFalse(exposure(retained(src, best), union).any())
        result, rec = guarded(src, prior, best, empty, union, locks, True)
        self.assertTrue(rec["accepted"])
        np.testing.assert_array_equal(result, alternative)
        locks[0, 0] = True
        with self.assertRaises(ValueError):
            propose(src, prior, dict(area=alternative), empty, union, locks)
        with self.assertRaises(ValueError):
            propose(src, prior, dict(area=prior), empty, union, prior & False)

    def test_shared_witness(self):
        s = grid(18, 18)
        g = from_arrays(s, np.ones(s.shape[:2], bool))
        p = np.zeros_like(g.valid)
        q = p.copy()
        q[0, 0] = True
        q[0, 5] = True
        q[13, 13] = True
        w = g.ok.shape[1]
        obligations = np.array([[0, w * 13 + 13], [5, w * 12 + 12]])
        options = list(strict_starts(g, p, q, obligations))
        self.assertEqual(sorted(int(t.sum()) for _, t in options), [1, 2])
        for _, t in options:
            self.assertFalse(exposure(retained(g, t), obligations).any())

    @unittest.skipUnless(os.environ.get("CC_TEST_EXTENDED"), "Requires the extended binary")
    def test_guarded_writer_and_decline(self):
        x = grid(25, 26)
        full = np.ones(x.shape[:2], bool)
        mask = full.copy()
        mask[11, 11] = False
        with TemporaryDirectory() as f:
            folder = Path(f)
            a, b = folder / "full", folder / "old"
            write_surface(a, x, full, [1.0, 1.0])
            write_surface(b, x, mask, [1.0, 1.0])
            ker = Path(os.environ["CC_TEST_EXTENDED"])
            record = execute(a, b, folder / "amend", ker)
            self.assertTrue(record["accepted"])
            self.assertEqual(record["checked"]["union_pairs"], 0)
            same = execute(a, a, folder / "decline", ker)
            self.assertFalse(same["accepted"])
            self.assertFalse((folder / "decline" / "review-cut.tifxyz").exists())
            with self.assertRaises(FileExistsError):
                execute(a, b, folder / "amend", ker)


class Pooled(unittest.TestCase):
    def test_other_chart_and_other_additions(self):
        x = grid(4, 4)
        a = from_arrays(x, np.ones(x.shape[:2], bool))
        before = a.ok.copy()
        before[0, 0] = False
        shape = (80, 80, 80)
        ids, cost, area = changed(a, before, shape)
        self.assertEqual(ids.tolist(), [0])
        b = x.copy()
        b[:, :, 2] += 0.5
        back = from_arrays(b, a.valid)
        cloud = Cloud([cost, cost], [10, 80], 100.0, 32)
        cloud.old(back, 0, shape)
        counts = cloud.finish()
        for i, ct in enumerate(counts):
            result = integrate(area, ct, 100.0, 32)
            self.assertEqual(result["outside_other_new_too_cm2"], [0.0, 0.0, 0.0, 0.0])
            self.assertEqual(result["outside_prior_cm2"], [0.0001, 0.0001, 0.0001, 0.0])
            self.assertEqual(result["same_split_cm2"][-1], 0.0 if i == 0 else 0.0001)
        self.assertTrue(np.array_equal(counts[0][:, :, 1:], counts[1][:, :, 1:]))

    def test_empty_outside(self):
        x = grid(4, 4)
        g = from_arrays(x, np.ones(x.shape[:2], bool))
        ids, x, a = changed(g, ~g.ok, (10, 50, 50))
        self.assertFalse(len(ids))
        with self.assertRaises(ValueError):
            Cloud([x], [123], 7.91)
        with self.assertRaises(ValueError):
            integrate(a, np.zeros((1, 4, 3, 4)), 7.91)


class Patch(unittest.TestCase):
    def test_penalty_gradient(self):
        rng = np.random.default_rng(8300)
        x = grid(6, 5).astype(float) + rng.normal(0.0, 0.21, (6, 5, 3))
        value, gradient = scale_penalty(x, 1.15)
        self.assertGreater(value, 0.0)
        for _ in range(4):
            move = rng.normal(size=x.shape)
            h = 1.0e-6
            check = (
                scale_penalty(x + h * move, 1.15)[0] - scale_penalty(x - h * move, 1.15)[0]
            ) / (2 * h)
            self.assertAlmostEqual(check, float((gradient * move).sum()), places=6)

    def test_boundary_and_locks(self):
        a = np.indices((5, 4))[::-1].transpose(1, 2, 0).copy().astype(np.int64) * UNIT
        self.assertTrue(boundary_is_simple(a))
        b = a.copy()
        b[0, 0] = a[-1, -1]
        self.assertFalse(boundary_is_simple(b))
        b = a.copy()
        b[0, 0], b[0, 1] = a[0, 1], a[0, 0]
        self.assertFalse(boundary_is_simple(b))
        g = grid(5, 4)
        u = interpolate(a, 4)
        samples = pull(g, u, g, 4)
        np.testing.assert_array_equal(samples, planar(g, 4))
        ok = np.ones((4, 3), bool)
        out, _ = refine(g, ok, samples, u, 4, 1.0)
        self.assertEqual(adjustment_ok(ok, out, u, samples, samples, 4, 1.0), 0.0)
        for i, j, v in [(0, 1, 1), (4, 4, 1), (3, 3, 3000)]:
            q = u.copy()
            q[i, j, 0] += v
            with self.assertRaises(ValueError):
                adjustment_ok(ok, q, u, samples, samples, 4, 1.0)

    @unittest.skipUnless(os.environ.get("CC_TEST_EXTENDED"), "Requires the extended binary")
    def test_crest_refinement(self):
        # Smooth enough at this density, but coarse chords miss a crest.
        y, x = np.indices((12, 12))
        p = grid(12, 12) * 25
        p[:, :, 2] += (np.abs(x - y) == 1) * 2.0
        q = np.ones(x.shape, bool)
        prior = q.copy()
        prior[:, 11] = False
        old = q.copy()
        old[:, 11] = False
        with TemporaryDirectory() as f:
            root = Path(f)
            paired = root / "pair"
            for name, mask in [
                ("original/input", prior),
                ("variant/input", q),
                ("strict/review-cut", old),
                ("delivery/margin", q),
            ]:
                write_surface(paired / (name + ".tifxyz"), p, mask, [0.04, 0.04])
            ker = Path(os.environ["CC_TEST_EXTENDED"])
            check = run("make", paired, root / "patch", 6, 6, ker)
            self.assertTrue(check["ok"])
            self.assertGreater(check["eligible"], 81)
            self.assertEqual(run("check", paired, root / "patch", 6, 6, ker), check)
            with self.assertRaises(FileExistsError):
                run("make", paired, root / "patch", 6, 6, ker)


if __name__ == "__main__":
    unittest.main()
