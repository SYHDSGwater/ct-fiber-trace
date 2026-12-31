"""Offline tests. Optional cross-language checks use CC_TEST_SWEEP."""

from __future__ import annotations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

from area_bound import enclose, dual, check_integer_dual, UNIT
from cover import build, priced
from component_cut import export
from example_geometry import bridge, save_surface
from fast_census import pairs_for, run, unpack
from grid import read, from_arrays, retained, describe, unique_pairs, folder_check
from large_grid import sparse, solve_sparse
from neighborhood import polish, loss
from overlap import distance2, contrast
from strip_cost import footprint, cleanup, measure, cells, prepare
from strip_solver import choose, plan
from run_cut import load_locks, check_written

KERNEL = os.environ.get("CC_TEST_SWEEP")


def regular(shape=(10, 12)):
    a, b = np.indices(shape)
    return from_arrays(
        np.stack([b + 5.0, a + 4.0, a * 0.0 + 23.0], axis=2).astype(np.float32),
        np.ones(shape, bool),
    )


class SurfaceRules(unittest.TestCase):
    def test_area_boundary(self):
        g = regular()
        self.assertEqual(g.area.sum(), 99)
        p = g.xyz.copy()
        p[0, 0, 2] += np.float32(60.0)
        s = from_arrays(p, g.valid)
        self.assertEqual(int(s.ok.sum()), 98)
        m = np.zeros_like(g.valid)
        m[2, 3] = True
        self.assertEqual(retained(g, m).sum(), 95)
        with self.assertRaises(ValueError):
            retained(g, m.astype(np.uint8))

    def test_pair_symmetry(self):
        g = regular()
        pairs = unique_pairs(g, *np.asarray([[0, 1, 2, 1], [2, 1, 0, 1], [0, 1, 2, 1]]).T)
        self.assertEqual(len(pairs), 1)
        np.testing.assert_array_equal(pairs[0], [1, 23])
        for q in [[0, 1, 1, 2], [4, 1, 3, 1], [0, 0, 12, 0], [-3, 4, 2, 0]]:
            with self.assertRaises(ValueError):
                unique_pairs(g, *np.asarray([q]).T)

    def test_missing_corner(self):
        g = regular()
        valid = g.valid.copy()
        valid[4, 4] = False
        s = from_arrays(g.xyz, valid)
        self.assertEqual(int(s.ok.sum()), 95)
        with self.assertRaises(ValueError):
            unique_pairs(s, *np.asarray([[4, 4, 1, 1]]).T)

    def test_limits(self):
        g = regular((3, 6))
        p = unique_pairs(g, *np.asarray([[0, 0, 0, 3], [0, 0, 0, 4], [1, 1, 1, 3]]).T)
        low, upper, _ = enclose(g, g.ok)
        self.assertEqual(int(low.sum()), 10 * UNIT)
        self.assertGreaterEqual(upper, low.sum())
        charge, _ = dual(p, low)
        bound = check_integer_dual(p, charge, low)
        self.assertEqual(bound, 2 * UNIT)
        self.assertGreater(10 * bound, upper)
        with self.assertRaises(ArithmeticError):
            check_integer_dual(p, charge + 1, low)

    def test_tied_lock(self):
        g, p = bridge()
        with self.assertRaises(ValueError):
            plan(g, p, g.valid)
        bad = np.ones_like(g.valid, dtype=np.float64)
        with self.assertRaises(ValueError):
            plan(g, p, bad)

    def test_empty_case(self):
        g = regular()
        masks, record = plan(g, np.empty((0, 2), np.int64))
        self.assertFalse(masks["strip"].any())
        self.assertEqual(record["candidates"][0]["retained"], 1.0)
        self.assertTrue(cleanup(np.zeros_like(g.valid))[1])

    def test_roundtrip(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            g, p = bridge()
            src = save_surface(path / "start", g)
            m = priced(g, build(g, p), g.area)
            rec = describe(g, m, p)
            out = export(src, path / "new", g, m, dict(choice=rec))
            old = read(src)
            new = read(out)
            self.assertTrue(check_written(old, out, m, p, None, 1)["unchanged_coordinates"])
            self.assertEqual(np.sum(old.valid) - np.sum(new.valid), m.sum())
            np.testing.assert_array_equal(new.xyz[new.valid], old.xyz[new.valid])
            self.assertEqual(set(np.unique(tifffile.imread(out / "mask.tif"))), {0, 255})
            with self.assertRaises(ValueError):
                export(src, path / "new", g, m, dict(choice=rec))
            with self.assertRaises(ValueError):
                export(src, src / "sub", g, m, dict(choice=rec))
            with self.assertRaises(ValueError):
                load_locks(out / "mask.tif", regular())
            with self.assertRaises(ArithmeticError):
                check_written(old, out, np.zeros_like(m), p, None, 1)
            check = path / "provenance.json"
            check.write_text(json.dumps({"input": {"hashes": dict.fromkeys("xyz", "wrong")}}))
            with self.assertRaises(ValueError):
                folder_check(src, check)


class Planning(unittest.TestCase):
    def test_bridge(self):
        g, p = bridge()
        plain = priced(g, build(g, p), g.area)
        self.assertFalse(describe(g, plain, p)["core_pass"])
        auto, stats = plan(g, p)
        lock = np.zeros_like(g.valid)
        lock[57:64, 76:86] = True
        by_hand, _ = plan(g, p, lock)
        for m in [auto["area"], auto["strip"], by_hand["strip"]]:
            row = describe(g, m, p)
            self.assertTrue(row["core_pass"])
            self.assertFalse(row["unresolved_pairs"])
        self.assertFalse((by_hand["strip"] & lock).any())
        self.assertGreater(
            measure(g, by_hand["strip"])["area"], 1.8 * measure(g, auto["strip"])["area"]
        )
        self.assertTrue(stats["candidates"])

    def test_incidence(self):
        g, p = bridge(9, 4.0, 0.29)
        x, q = sparse(g, p)
        y = build(g, p)
        np.testing.assert_array_equal(x.covers, y.covers)
        np.testing.assert_array_equal(x.vertices, y.vertices)
        np.testing.assert_array_equal(q[x.touch], y.touch)
        m, s = solve_sparse(g, p)
        self.assertEqual(describe(g, m, p)["unresolved_pairs"], 0)

    def test_footprint_is_union(self):
        g, p = bridge()
        a, q = sparse(g, p)
        k, price, parent, idx = prepare(g, a, q, 3)
        original = cleanup(g.valid, 3)[0]
        original_area = float(g.area[cells(original)].sum())
        m = priced(g, build(g, p), g.area)
        actual = loss(m.ravel()[k.vertices], k, price)
        eroded = cleanup(g.valid & ~m, 3, False)[0]
        objective = (
            g.area[~retained(g, m)].sum() + original_area - g.area[cells(eroded & original)].sum()
        )
        self.assertAlmostEqual(actual, objective, places=7)
        self.assertEqual(len(footprint(3)), 40)

    def test_ensemble(self):
        rng = np.random.default_rng(271)
        g = regular((9, 11))
        for _ in range(8):
            x = np.asarray(
                [
                    [
                        rng.integers(0, 8),
                        rng.integers(0, 4),
                        rng.integers(0, 8),
                        rng.integers(6, 10),
                    ]
                    for _ in range(10)
                ]
            )
            p = unique_pairs(g, *x.T)
            a, q = sparse(g, p)
            base = priced(g, build(g, p), g.area)
            locked = np.zeros_like(base)
            spare = a.vertices[~base.ravel()[a.vertices]]
            locked.ravel()[spare[::3]] = True
            charges = np.r_[g.area.ravel(), 0.0][q]
            mask, log = polish(g, a, charges, base, locked)
            self.assertFalse((mask & locked).any())
            self.assertLessEqual(g.area[~retained(g, mask)].sum(), g.area[~retained(g, base)].sum())
            self.assertEqual(describe(g, mask, p)["unresolved_pairs"], 0)
            self.assertTrue(all(x["before"] + 1.0e-8 >= x["after"] for x in log))

    def test_no_regression_by_rank(self):
        atom = dict(
            retained=0.99,
            core_pass=True,
            core_failed=0,
            min_core=0.97,
            edge_min_core=0.96,
            edge_largest=0.98,
            largest_retained=0.985,
            strip=dict(fallback=False, fraction=0.90, area=90),
        )
        # A cut that fails the raw gate always loses to a passing candidate.
        worse = dict(atom, core_pass=False, min_core=0.50, retained=0.999)
        improved = dict(
            atom, retained=0.9898, strip=dict(fallback=False, fraction=0.905, area=90.5)
        )
        too_far = dict(atom, retained=0.988, strip=dict(fallback=False, fraction=0.95, area=95))
        self.assertEqual(choose([atom, worse, improved, too_far]), {"area": 0, "strip": 2})


class SpatialTests(unittest.TestCase):
    def test_triangle_distance(self):
        rng = np.random.default_rng(27)
        # Independent nearest point using least squares and three segments.
        for i in range(100):
            q, a, b, c = rng.normal(size=(4, 3))
            if i < 10:
                c = a
            if i == 0:
                b = a
            M = np.stack((b - a, c - a)).T
            z = np.linalg.lstsq(M, q - a, rcond=None)[0]
            targets = []
            if z.min() >= 0 and z.sum() <= 1:
                targets.append(a + M @ z)
            for s, v in ((a, b), (b, c), (c, a)):
                d = v - s
                t = np.clip(np.dot(q - s, d) / np.dot(d, d), 0, 1) if np.any(d) else 0.0
                targets.append(s + t * d)
            expected = min(np.dot(q - y, q - y) for y in targets)
            self.assertAlmostEqual(expected, distance2(q, a, b, c), places=10)

    def test_distance_sides(self):
        g = regular()
        same = contrast(g, g.ok, g.ok, (40, 40, 40), 1.0)
        self.assertEqual(same["net_cm2"], 0.0)
        a = g.ok.copy()
        a[:, 5:] = False
        b = g.ok.copy()
        less = contrast(g, b, a, (40, 40, 40), 1.0, radii_um=(0.1, 3, 9), draws=16, seed=56)
        more = contrast(g, a, b, (40, 40, 40), 1.0, radii_um=(0.1, 3, 9), draws=16, seed=56)
        self.assertAlmostEqual(less["net_cm2"], -54.0e-8)
        np.testing.assert_allclose(more["net_beyond_cm2"], -np.array(less["net_beyond_cm2"]))
        self.assertEqual(more["net_beyond_cm2"][-1], 0.0)
        self.assertTrue(np.all(np.diff(more["net_beyond_cm2"]) <= 0.0))
        with self.assertRaises(ValueError):
            contrast(g, a, b, (40, 40, 40), 1.0, radii_um=(0, 1))


@unittest.skipUnless(KERNEL, "Set CC_TEST_SWEEP to your sweep executable")
class GeometryTests(unittest.TestCase):
    def test_analytic_pair_lists(self):
        for span in (5, 11, 15, 28):
            g, truth = bridge(span)
            pairs, stat = pairs_for(g, 3, KERNEL)
            np.testing.assert_array_equal(truth, pairs)
            self.assertEqual(stat["pairs"], span * 2)
            self.assertTrue(all(t["transverse"] > 0 for t in stat["both"]))
            mask = priced(g, build(g, pairs), g.area)
            a = g.xyz.copy()
            a[mask] = -1
            result, data = run(a, 2, KERNEL)
            self.assertEqual(len(data), 0)
            self.assertEqual(result["quads"], int(retained(g, mask).sum()))

    def test_slab_boundaries(self):
        g, pairs = bridge()
        for origin in (40.0, -40.0, 79.999, 80.001):
            a = g.xyz.copy()
            a[g.valid, 2] += origin - 150.0
            one, data = run(a, 1, KERNEL)
            multi, again = run(a, 4, KERNEL)
            self.assertDictEqual(one, multi)
            np.testing.assert_array_equal(data, again)
            self.assertEqual(one["pairs"], len(pairs))
            rows = unpack(data, g.valid.shape)
            self.assertEqual(len(rows), sum(t["transverse"] for t in one["both"]))
            if origin < 0:
                self.assertTrue(all(t["transverse"] == 0 for t in one["above"]))


if __name__ == "__main__":
    unittest.main()
