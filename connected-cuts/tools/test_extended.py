"""Regression tests for the extended geometry, chart and certificate paths."""

from __future__ import annotations
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import additional
from depth_cut import decode, census, execute
from example_geometry import bridge, save_surface
from grid import from_arrays, retained, read
from inspect_bound import all_facets
from late_cut import compare, check_parent
from motion_bound import robust, valid_pattern, constraints, verify
from motion_guard import depth, penetrate, face_changes
from one_voxel import canonical, shift, make_offset
from scale_check import _metrics, measure_output
import wide_view
import return_view


def flat(h=10, w=11):
    r, c = np.indices((h, w))
    x = np.stack([20.0 + c, 40.0 + r, r * 0.0 + 60.0], axis=2).astype(np.float32)
    return from_arrays(x, np.ones((h, w), bool))


def crossed_corner():
    # Paired grids on distinct islands. One vertex is exactly on the
    # other face's plane, with the two remaining vertices on either side.
    x = np.full((2, 6, 3), -1.0, np.float32)
    x[:, :2] = np.array([[[1, 1, 5], [9, 1, 5]], [[1, 9, 5], [9, 9, 5]]])
    x[:, 4:] = np.array([[[3, 2, 3], [3, 4, 7]], [[3, 7, 3], [3, 6, 5]]])
    return from_arrays(x, np.any(x != -1.0, axis=2))


class Penetration(unittest.TestCase):
    def test_positive_depth(self):
        a = np.array([[[-2, -2, 0], [2, -2, 0], [0, 2, 0]]], float)
        b = np.array([[[0, -1, -2], [0, -1, 2], [0, 2, 0]]], float)
        self.assertGreater(float(depth(a, b)[0]), 0.1)
        self.assertLessEqual(float(depth(a, a)[0]), 0.0)
        self.assertLess(float(depth(a, b + 8.0)[0]), 0.0)
        np.testing.assert_allclose(depth(a, b), depth(b, a))
        np.testing.assert_allclose(depth(a, b), depth(a + 1500, b + 1500))

    def test_alternative_contact(self):
        g = crossed_corner()
        pairs, log = penetrate(g.xyz, g.ok)
        self.assertEqual(log["pairs"], 1)
        self.assertGreater(sum(log["positive_penetration"]), 0)
        np.testing.assert_array_equal(pairs, [[0, 4]])
        self.assertEqual(len(penetrate(g.xyz, g.ok & False)[0]), 0)

    def test_exact_hull_agree(self):
        a = [[-100, -100, 0], [100, -100, 0], [0, 100, 0]]
        b = [[0, -50, -100], [0, -50, 100], [0, 100, 0]]
        self.assertTrue(robust(a, b, 4, 1))
        self.assertFalse(robust(a, b, 1000, 1))
        self.assertFalse(robust(a, a, 0, 1))
        # all_facets expects a radius of 2 * 4096.
        all_facets([[i * 4096 for i in p] for p in a], [[i * 4096 for i in p] for p in b])
        with self.assertRaises(ValueError):
            all_facets(a, b)
        with self.assertRaises(ValueError):
            all_facets(a, a)

    def test_randomized_margin(self):
        rng = np.random.default_rng(7281)
        for _ in range(120):
            a, b = rng.integers(-8, 9, (2, 3, 3))
            x = robust(a.tolist(), b.tolist(), 2, 1)
            y = depth(a[None].astype(float), b[None].astype(float))[0]
            if abs(y - 2.0) > 1.0e-8:
                self.assertEqual(x, y > 2.0)
            with self.subTest(solid=x):
                if x:
                    all_facets((a * 4096).tolist(), (b * 4096).tolist())
                else:
                    with self.assertRaises(ValueError):
                        all_facets((a * 4096).tolist(), (b * 4096).tolist())

    def test_invalid_pair_rejected(self):
        g = flat()
        x = np.array([[0, 1, 0]], np.int64)
        with self.assertRaises(ValueError):
            verify(g, 1, x, [], "1")
        with self.assertRaises(ValueError):
            verify(g, 1, np.array([[0, -1, 1]], np.int64), [], "1")

    def test_neighbor_cover(self):
        self.assertTrue(valid_pattern([-10, 10]))
        self.assertTrue(valid_pattern([-9, -1, 10]))
        self.assertFalse(valid_pattern([-11, 1]))
        self.assertFalse(valid_pattern([0]))
        np.testing.assert_array_equal(
            constraints(np.array([0, 5]), 4, 4, [-1, 1]), [[16, 1], [4, 6]]
        )

    def test_bad_extra_stream(self):
        g = flat()
        d = dict(
            pairs=0,
            minimum_depth=1.0e-7,
            quads=90,
            positive=90,
            both=[dict(transverse=0)] * 2,
            above=[dict(transverse=0)] * 2,
            positive_penetration=[0, 0],
        )
        with self.assertRaises(ValueError):
            decode(g, b"", dict(d, minimum_depth=0.1))
        with self.assertRaises(ValueError):
            decode(g, b"", dict(d, positive_penetration=[1, 0]))
        self.assertFalse(len(decode(g, b"", d)[0]))


class OriginalIntersection(unittest.TestCase):
    def test_original_interior(self):
        a = np.array([[-2, -2, 0], [2, -2, 0], [0, 2, 0]], float)
        b = np.array([[0, -1, -2], [0, -1, 2], [0, 2, 0]], float)
        u, v = return_view.midpoint(a, b)
        self.assertGreater(min(u.min(), v.min()), 0.0)
        np.testing.assert_allclose([u.sum(), v.sum()], 1.0)
        np.testing.assert_allclose(u @ a, v @ b, atol=1.0e-11)
        with self.assertRaises(ValueError):
            return_view.midpoint(a, b + 9.0)
        with self.assertRaises(ValueError):
            return_view.midpoint(a, a)
        np.testing.assert_allclose(return_view.section([b], 0.0), [[[0.0, -1.0], [0.0, 2.0]]])
        self.assertFalse(return_view.section([b], 3.0))

    def test_registered_motion(self):
        g = crossed_corner()
        moved = g.xyz.copy()
        moved[:, :2, 2] += 0.25
        moved[:, 4:, 2] -= 0.25
        h = from_arrays(moved, g.valid)
        (record,) = return_view.locations(g, h, np.array([[0, 4]], np.int64), (0, 0))
        self.assertAlmostEqual(record["distance"], 0.5)
        self.assertEqual(record["pair"], [0, 4])
        self.assertAlmostEqual(record["height"], 5.0)
        self.assertTrue(0.0 < record["uv"][0][0] < 1.0)
        self.assertTrue(4.0 < record["uv"][1][0] < 5.0)
        np.testing.assert_allclose(np.mean(record["offset"], axis=0), record["center"])
        row, leader = return_view.components(g, g.ok)
        self.assertEqual(row["focus"], 1.0)
        np.testing.assert_array_equal(leader, g.labels == 2)


class Edits(unittest.TestCase):
    def test_clipped_step(self):
        g = flat()
        field = np.zeros_like(g.xyz, dtype=float)
        field[:, :, 2] = 1.0
        for a in [0.25, -0.25, 0.5, -0.5, 0.999, 1.0]:
            x, move = shift(g, field, a)
            self.assertLessEqual(abs(move), abs(a))
            self.assertLessEqual(
                float(np.linalg.norm(x.astype(float) - g.xyz, axis=2).max()), abs(a)
            )
        for a in [0.0, -1.1, np.nan]:
            with self.assertRaises(ValueError):
                shift(g, field, a)

    def test_changed_faces(self):
        g = flat(8, 14)
        m = face_changes(g.xyz, g.xyz, g.ok)
        self.assertEqual(m["maximum_normal_degrees"], [0.0, 0.0])
        x = g.xyz.copy()
        x[3, 7, 2] += 1.0
        t = face_changes(g.xyz, x, g.ok)
        self.assertEqual(t["affected_quads"], 4)
        with self.assertRaises(ValueError):
            face_changes(g.xyz, g.xyz, g.ok & False)

    def test_parallel_return(self):
        g = flat(8, 20)
        f = np.array([[20, 34]], np.int64)
        field, detail = make_offset(g, f, 1, padding=1)
        self.assertEqual(detail["contact_vertices"], [4, 4])
        self.assertEqual(field[1, 1, 2], 1.0)
        self.assertEqual(field[1, 15, 2], -1.0)
        with self.assertRaises(ValueError):
            make_offset(g, f, 1, axis=0)
        with self.assertRaises(ValueError):
            make_offset(g, f, 4)

    def test_canonical_mask(self):
        g = flat(17, 20)
        rng = np.random.default_rng(193)
        for _ in range(20):
            cut = rng.random(g.valid.shape) < 0.15
            m = canonical(g, cut)
            np.testing.assert_array_equal(retained(g, m), retained(g, cut))
            np.testing.assert_array_equal(canonical(g, m), m)
        mask = np.zeros_like(g.valid)
        np.testing.assert_array_equal(canonical(g, mask), mask)

    def test_late_omission(self):
        g = flat(24, 32)
        h = g.valid.copy()
        h[12, 15] = False
        t = from_arrays(g.xyz.copy(), h)
        missing = check_parent(g, t)
        out, report = compare(g, missing)
        self.assertGreater(report["late"]["quads"], report["early"]["quads"])
        self.assertTrue(out[12, 15])
        self.assertFalse(out[12, 14])
        x = t.xyz.copy()
        x[1, 1, 0] += 0.1
        with self.assertRaises(ValueError):
            check_parent(g, from_arrays(x, h))


class OutputScale(unittest.TestCase):
    def test_scale(self):
        g = flat()
        v = measure_output(g, [1.0, 1.0])
        self.assertEqual(v["within_scale_ratio"]["1.05"]["quads"], int(g.ok.sum()))
        v = measure_output(g, [2.0, 2.0])
        self.assertEqual(v["within_scale_ratio"]["1.5"]["quads"], 0)
        self.assertEqual(v["within_scale_ratio"]["2.0"]["quads"], int(g.ok.sum()))
        with self.assertRaises(ValueError):
            measure_output(g, [0.2, 0.4])

    def test_direct_svd(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(9, 11, 3)).astype("f")
        ok = np.ones((8, 10), bool)
        cost, normal = _metrics(x, ok, 0.6, 0.6)
        for i, j in np.ndindex(ok.shape):
            p = x[i : i + 2, j : j + 2].astype(float) * 0.6
            ratios = []
            normals = []
            for r, c in np.ndindex(2, 2):
                two = np.stack((p[r, 1] - p[r, 0], p[1, c] - p[0, c]))
                s = np.linalg.svd(two, compute_uv=False)
                ratios.extend([s[0], 1.0 / s[1]])
                normals.append(np.cross(*two))
            self.assertAlmostEqual(cost[i, j], max(ratios), places=7)
            self.assertEqual(
                normal[i, j], all(np.dot(normals[k], normals[3 - k]) > 0 for k in (0, 1))
            )

    def test_surface_mapping(self):
        p = flat(3, 4)
        with (
            patch.object(wide_view, "NY", 2),
            patch.object(wide_view, "NX", 3),
            patch.object(wide_view, "PPQ", 4),
        ):
            good, x, n = wide_view.surface_points(p.xyz, p.ok)
            self.assertEqual(good.shape, (8, 12))
            np.testing.assert_allclose(x[[0, -1]], [[20.125, 40.125, 60.0], [22.875, 41.875, 60.0]])
            np.testing.assert_allclose(n, np.tile([0.0, 0.0, 1.0], (len(n), 1)))
            p.xyz[:, :, 2] += np.arange(3)[:, None].astype(np.float32)
            lines = wide_view.section_lines(p.xyz, p.ok.astype("u1"), 60.5, np.array([20.0, 40.0]))
            self.assertEqual(len(lines), 6)
            for entry in lines:
                self.assertEqual(entry[0], 1)
                np.testing.assert_allclose([entry[2], entry[4]], [1.0, 1.0])
                np.testing.assert_allclose([entry[6], entry[8]], [2.0, 2.0])

    def test_registry(self):
        book = additional.index()
        self.assertEqual(len(book), 42)
        for name, row in book.items():
            self.assertIn("/" + name + "/", row["source"])
            self.assertTrue(all(len(h) == 64 for h in row["digests"].values()))


EXT = os.environ.get("CC_TEST_EXTENDED")


@unittest.skipUnless(EXT, "Set CC_TEST_EXTENDED to the extended executable")
class Binary(unittest.TestCase):
    def test_oracle(self):
        for s in [bridge()[0], flat(), crossed_corner()]:
            combined, old, positive, details = census(s, EXT, 1)
            other, stat = penetrate(s.xyz, s.ok)
            order = np.lexsort((other[:, 1], other[:, 0]))
            np.testing.assert_array_equal(positive, other[order])
            self.assertEqual(details["positive_penetration"], stat["positive_penetration"])
            np.testing.assert_array_equal(combined, np.unique(np.vstack([old, positive]), axis=0))

    def test_final_raster(self):
        from final_cut import execute as final

        with TemporaryDirectory() as tmp:
            g, _ = bridge()
            src = save_surface(Path(tmp) / "unfiltered", g)
            target = Path(tmp) / "final"
            result = final(src, target, Path(EXT), workers=1)
            self.assertEqual(result["after"]["union_pairs"], 0)
            self.assertGreater(result["before"]["historical_pairs"], 0)
            self.assertEqual(result["after"]["quads"], result["quality"]["original"]["quads"])
            again = final(
                src,
                Path(tmp) / "comparison",
                Path(EXT),
                prior=target / "review-cut.tifxyz",
                workers=1,
            )
            self.assertEqual(again["selection"]["comparison"]["remaining_union_pairs"], 0)
            self.assertTrue(again["verification"]["unchanged_coordinates"])

    def test_write_checked(self):
        with TemporaryDirectory() as tmp:
            g, _ = bridge()
            inp = save_surface(Path(tmp) / "input", g)
            out = Path(tmp) / "derivative"
            result = execute(inp, out, Path(EXT), workers=2)
            r = read(out / "review-cut.tifxyz")
            self.assertEqual(result["after"]["union_pairs"], 0)
            self.assertTrue(result["choice"]["core_pass"])
            np.testing.assert_array_equal(r.xyz[r.valid], g.xyz[r.valid])


if __name__ == "__main__":
    unittest.main()
