"""Small synthetic tests. No downloaded data is required."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

import update
from dual_guard import strict_update, edge_support, two_splits, REASONS
from edge_project import restore_projected
from motion_limit import limit_motion, travel
from paired_io import Pair, read_pair, locks, write_new, check_output
from separate import separation
from local_view import LocalVolume
from gaps import tifxyz


def pair(height=16, width=29, step=4.0, level=0):
    i, j = np.indices((height, width))
    x = np.stack([30.0 + 0.0 * i, 10.0 + step * i, 20.0 + step * j], axis=-1).astype(np.float32)
    y = x.copy()
    y[..., 0] += 1.0
    return Pair(x, y, np.ones((height, width), bool), step, level, "example")


def store(root, name, p, array):
    tifxyz.store(root / name, array, p.valid, p.spacing, level=p.level, name=name, volume=p.volume)


class Screens(unittest.TestCase):
    def test_gap_gradient(self):
        rng = np.random.default_rng(316)
        x = rng.normal(size=(110, 2, 3, 3))
        u = rng.normal(size=x.shape)
        h = 1.0e-6
        val, g = separation(x)
        np.testing.assert_allclose(g.sum((1, 2)), 0.0, atol=1.0e-10)
        np.testing.assert_allclose(val, separation(x[:, ::-1])[0], atol=1.0e-12)
        measured = (separation(x + h * u)[0] - separation(x - h * u)[0]) / (2.0 * h)
        np.testing.assert_allclose(measured, (g * u).sum((1, 2, 3)), atol=2.0e-7)

    def test_plain(self):
        p = pair()
        x, w = strict_update(p, locks(p), repair=True)
        np.testing.assert_array_equal(x.points, p.b)
        self.assertFalse(w.any())
        self.assertEqual(x.report["output"]["by_diagonal"], [0, 0])
        self.assertEqual(x.report["repair"]["status"], "unneeded")

    def test_anchor(self):
        p = pair()
        fixed = locks(p, spots=[(8, 8, 3)])
        self.assertEqual(fixed.sum(), 29)
        x, w = strict_update(p, fixed, repair=True)
        np.testing.assert_array_equal(x.points[fixed], p.a[fixed])
        self.assertTrue(np.all(x.reasons[fixed] & REASONS["operator"]))
        self.assertFalse(w[fixed].any())
        self.assertTrue((x.points[:, -1] == p.b[:, -1]).all())

    def test_projection(self):
        rng = np.random.default_rng(9283)
        for it in range(14):
            p = pair(10, 12, 10.5, level=2)
            if it > 0:
                p.a += rng.normal(0.0, 0.4, p.a.shape).astype(np.float32)
            p.b += rng.normal(0.0, 3.0, p.a.shape).astype(np.float32)
            a = p.a.copy()
            b = p.b.copy()
            old = edge_support(p.a, p.valid, 15.0)
            x, w, log = restore_projected(p.a, p.b, p.valid, old, 15.0)
            self.assertTrue(((w >= 0) & (w <= 1)).all())
            np.testing.assert_array_equal(edge_support(x, p.valid, 15.0), old)
            np.testing.assert_array_equal(p.a, a)
            np.testing.assert_array_equal(p.b, b)
            self.assertTrue((travel(a, x) <= travel(a, b) + 1.0e-4).all())

    def test_bound(self):
        g = pair(24, 42)
        g.b[8:12, 8:12, 0] += 50.0
        g.b[7, 6] = g.a[5, 17]
        y, w = strict_update(g, locks(g), limit=0.381, repair=True)
        self.assertLessEqual(travel(g.a, y.points).max(), 0.381)
        self.assertEqual(y.report["output"]["added_intersections"], 0)
        self.assertEqual(y.report["output_support"]["added"], 0)
        self.assertEqual(y.report["output_support"]["lost"], 0)
        for r in (-0.1, True, float("nan"), 0.0):
            with self.assertRaises(ValueError):
                limit_motion(g.a, g.b, r)

    def test_holes(self):
        p = pair()
        p.valid[1::4, 1::3] = False
        p.a[~p.valid] = p.b[~p.valid] = -1.0
        first, pivot = two_splits(p.valid)
        self.assertGreater(pivot, 0)
        self.assertTrue(p.valid.ravel()[first].all())
        y, _ = strict_update(p, locks(p))
        np.testing.assert_array_equal(y.points, p.b)
        np.testing.assert_array_equal(
            edge_support(p.a, p.valid, 60.0), edge_support(y.points, p.valid, 60.0)
        )

    def test_unsafe_step(self):
        g = pair()
        g.b[2, 8] = g.b[2, 9]
        g.b[4, 4] = g.b[8, 16]
        y, _ = strict_update(g, locks(g))
        self.assertFalse(np.array_equal(g.b, y.points))
        self.assertGreater(y.report["proposal"]["degenerate"], 0)
        self.assertEqual(y.report["output"]["degenerate"], 0)
        self.assertEqual(y.report["output"]["added_intersections"], 0)
        g.a[6, 6] = g.a[6, 7]
        with self.assertRaises(ValueError):
            strict_update(g, locks(g))


class Files(unittest.TestCase):
    def test_cli(self):
        a = update.cli().parse_args(
            ["apply", "fresh", "--original", "before", "--proposal", "new", "--level", "2"]
        )
        self.assertFalse(a.primary_only)
        self.assertFalse(a.repair)
        self.assertEqual(a.level, 2)
        b = update.cli().parse_args(["demo", "fresh", "--primary-only", "--repair"])
        with self.assertRaises(ValueError):
            update.run(b)

    def test_store_reload(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = pair(level=2)
            store(root, "x", p, p.a)
            store(root, "y", p, p.b)
            a = read_pair(root / "x", root / "y", 2)
            self.assertEqual(a.fingerprint(), p.fingerprint())
            with self.assertRaises(ValueError):
                read_pair(root / "x", root / "y", 1)
            with self.assertRaises(ValueError):
                check_output(root / "x" / "inside", [root / "x"])
            self.assertRaises(FileExistsError, check_output, root / "y", [])
            m = locks(a, [(7, 8, 2)])
            result, extra = strict_update(a, m, repair=True)
            report = write_new(a, result, root / "out", repair_motion=extra)
            self.assertTrue((root / "out" / "review.html").is_file())
            stored = tifxyz.load(root / "out" / report["edit_folder"], level=2)
            np.testing.assert_array_equal(stored.points, result.points)
            np.testing.assert_array_equal(stored.valid, p.valid)
            with self.assertRaises(FileExistsError):
                write_new(a, result, root / "out")

    def test_wrong_plan(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = pair()
            path = root / "lock.json"
            path.write_text(
                json.dumps(
                    dict(
                        pair_sha256=p.fingerprint(),
                        version=1,
                        shape=list(p.valid.shape),
                        circles=[[4, 5, 2]],
                    )
                )
            )
            self.assertEqual(locks(p, plan=path).sum(), 13)
            p.b[0, 0, 0] += 0.01
            self.assertRaises(ValueError, locks, p, plan=path)
            for bad in [(1, -1, 2), (100, 0, 2), (1, 1, 2.0), (0, 0, True)]:
                self.assertRaises(ValueError, locks, p, [bad])

    def test_bad_coordinates(self):
        p = pair(4, 5)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store(root, "x", p, p.a)
            for k, bad in enumerate([np.nan, -2.0, -1.0, np.inf]):
                f = root / str(k)
                f.mkdir()
                a = p.b.copy()
                a[0, 2, 2] = bad
                for key, plane in zip("zyx", a.transpose(2, 0, 1)):
                    tifffile.imwrite(f / (key + ".tif"), plane)
                (f / "meta.json").write_bytes((root / "x" / "meta.json").read_bytes())
                with self.assertRaises(ValueError):
                    read_pair(root / "x", f, 0)

    def test_ambiguous_masks(self):
        p = pair(4, 5)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store(root, "x", p, p.a)
            store(root, "png", p, p.b)
            (root / "png" / "mask.png").write_bytes(b"not an image")
            with self.assertRaises(ValueError):
                read_pair(root / "x", root / "png", 0)
            f = root / "bad"
            f.mkdir()
            for k in ["meta.json", "x.tif", "y.tif", "z.tif"]:
                (f / k).write_bytes((root / "x" / k).read_bytes())
            tifffile.imwrite(f / "mask.tif", p.valid.astype("u1"))
            with self.assertRaises(ValueError):
                read_pair(root / "x", f, 0)
            with self.assertRaises(ValueError):
                locks(p, mask=root / "x" / "x.tif")

    def test_local_volume(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.npy"
            v = np.arange(60, dtype=np.uint8).reshape(3, 4, 5)
            np.save(path, v)
            with LocalVolume(path, (5, 6, 7)) as block:
                z = block.sample(np.array([[5.0, 6.0, 7.0], [6.0, 7.0, 8.5]]))
                np.testing.assert_allclose(z, [0.0, 26.5])
                with self.assertRaises(ValueError):
                    block.sample(np.array([[2.0, 6.0, 7.0]]))
                self.assertEqual(len(block.sample(np.empty((0, 3)))), 0)
            with self.assertRaises(ValueError):
                block.sample(np.array([[5.0, 6.0, 7.0]]))


if __name__ == "__main__":
    unittest.main()
