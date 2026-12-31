"""Synthetic protection, optimization, input, and comparison tests."""

import json
import itertools
import numpy as np
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from test_traces import plane
from fiber_io import read_own
from fiber_paths import links, to_high
from trace_locks import reroute, marked, incidence, at_risk, choose_vertices
from review_plate import visible_rows, line_path


class TestRequests(unittest.TestCase):
    def test_marked_demo(self):
        import line_demo
        import xml.etree.ElementTree as ET

        with TemporaryDirectory() as root:
            output = Path(root) / "toy"
            out = line_demo.make(output)
            self.assertEqual(out["prior"], 42)
            self.assertEqual(out["restored"], 9)
            self.assertEqual(out["compact_status"], "raw area limit")
            ET.parse(output / "trace.svg")
            with self.assertRaises(FileExistsError):
                line_demo.make(output)

    def test_projected_site(self):
        from trace_site import closest, sample_uv, masked_run

        tri = np.array([[1.0, 2.0, 3.0], [5.0, 2.0, 3.0], [1.0, 6.0, 3.0]])
        for pos, w in [
            ([2.0, 3.0, 8.0], [0.5, 0.25, 0.25]),
            ([9.0, 2.0, 3.0], [0.0, 1.0, 0.0]),
            ([5.0, 6.0, 3.0], [0.0, 0.5, 0.5]),
        ]:
            np.testing.assert_allclose(closest(np.array(pos), tri), w)
        g = plane(12, 19)
        for i in (0, 1):
            dist, uv, world = sample_uv(
                np.array([8.7, 2.4, 2.5]), 2 * 18 + 8, i, g.xyz.astype(float)
            )
            self.assertAlmostEqual(dist, 3.6)
            np.testing.assert_allclose(uv, [8.7, 2.4])
            np.testing.assert_allclose(world, [8.7, 2.4, 1.0])
        self.assertEqual(masked_run(np.array([1, 2, 4, 5, 6]), np.ones(7)), (3, 6))

    def test_direct_incidence(self):
        rng = np.random.default_rng(777)
        shape = (30, 40)
        faces = rng.integers([5, 5], [22, 30], (200, 4, 2))
        q = faces[..., 0] * (shape[1] - 1) + faces[..., 1]
        vertices = rng.choice(np.prod(shape), 100, replace=False)
        for k in [0, 3]:
            matrix = np.zeros((len(q), len(vertices)), bool)
            i, j = incidence(q, vertices, shape, k)
            matrix[i, j] = True
            for n, v in enumerate(vertices):
                m = np.zeros(shape, bool)
                m.ravel()[v] = True
                np.testing.assert_array_equal(matrix[:, n], at_risk(q, m, k))
            support = marked(shape, q, k)
            np.testing.assert_array_equal(matrix.any(0), support.ravel()[vertices])

    def test_dense_optimization(self):
        rng = np.random.default_rng(914)
        for m in range(12):
            a = rng.random((5, 7)) < 0.4
            b = rng.random((8, 7)) < 0.45
            a[0] = True
            a[:, 0] = True
            b[0] = True
            price = rng.integers(1, 10, len(b)).astype(float)
            x, msg = choose_vertices(np.nonzero(b), np.nonzero(a), price, 10.0)
            self.assertTrue(a[:, x].any(1).all())

            def loss(k):
                return price[b[:, k].any(1)].sum()

            exact = min(
                loss(y)
                for y in map(np.asarray, itertools.product([False, True], repeat=a.shape[1]))
                if a[:, y].any(1).all()
            )
            self.assertEqual(exact, loss(x))
            self.assertEqual(msg, "optimal status")

    def test_shift_omission(self):
        g = plane(35, 60)
        w = g.ok.shape[1]
        a, b = 11 * w + 12, 22 * w + 42
        pairs = np.array([[a, b]], np.int64)
        prior = np.zeros_like(g.valid)
        prior[11, 12] = True
        left = np.full((1, 4), a, np.int64)
        right = np.full((1, 4), b, np.int64)
        for phase in ("early", "late"):
            out, log = reroute(g, pairs, prior, left, np.array([8.0]), phase)
            self.assertEqual(log["status"], "added")
            self.assertEqual(log["restored"], 1)
            self.assertFalse(out[11, 12])
            self.assertTrue(out[22:24, 42:44].any())
            both = np.vstack([left, right])
            reused, record = reroute(g, pairs, prior, both, np.array([25.0, 1.0]), phase)
            self.assertEqual(record["restored"], 0)
            self.assertEqual(record["search"]["forced_conflicts"], 1)
            np.testing.assert_array_equal(prior, reused)
            protected = marked(g.valid.shape, right, 0)
            out, log = reroute(g, pairs, prior, left, np.array([8.0]), phase, protected)
            self.assertFalse((protected & out).any())
            self.assertEqual(log["restored"], 0)
        with self.assertRaises(ValueError):
            reroute(g, pairs, prior, left, np.array([0.0]), "late")
        with self.assertRaises(ValueError):
            reroute(g, pairs, prior, left, np.array([1.0]), "early", prior)
        with self.assertRaises(ValueError):
            reroute(g, pairs, prior, left * 0, np.array([8.0]), "early")

    def test_custom_lines(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "trace.json"
            f.write_text(
                json.dumps(
                    dict(voxel_um=7.91, lines=[[[0, 1, 2], [1, 1, 2]], [[3, 4, 6], [4, 4, 6]]])
                )
            )
            pos, index, _, t = read_own(f)
            np.testing.assert_allclose(links(pos, index), [0, 7.91, 0, 7.91])
            np.testing.assert_allclose(to_high(np.array([[[0, 1, 2]]]), t)[0, 0], pos[0])

    def test_masks_in_plate(self):
        flags = [[0, 2, 2, 0, 3], [0, 0, 0, 0, 0]]
        self.assertEqual(visible_rows(flags, 2, 16), "M16 0h32v16H16ZM64 0h16v16H64Z")
        self.assertEqual(line_path([[2, 8, 3, 9, 3, 15, 6, 16, 6]], 2, 1), "M8 3L9 3")
        self.assertFalse(line_path([[2, 8, 3, 9, 3, 15, 6, 16, 6]], 1, 1))


if __name__ == "__main__":
    unittest.main()
