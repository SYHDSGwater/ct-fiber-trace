"""Independent checks on the support selector and coordinate-preserving prefix."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import numpy as np
import tifffile

from example_geometry import save_surface
from grid import from_arrays, read
from origin import compare, rank
from sample_origin import support, changes, choose, padded, quads, reader_mask, offset_score


def brute(v, rows, cols):
    # Work in the translated frame. Enumerate distances to every supported
    # coarse square with no spatial pruning.
    m = np.pad(v, ((rows, 0), (cols, 0)))
    coarse = m[::4, ::4]
    if min(coarse.shape) < 2:
        return None
    cells = []
    for r, c in np.ndindex(coarse.shape[0] - 1, coarse.shape[1] - 1):
        if coarse[r : r + 2, c : c + 2].all():
            cells.append((4 * r, 4 * c))
    if not cells:
        return None
    y, x = np.indices(m.shape)
    shortest = np.full(m.shape, 1 << 25, dtype=int)
    for r, c in cells:
        d2 = (y - np.clip(y, r, r + 4)) ** 2 + (x - np.clip(x, c, c + 4)) ** 2
        shortest = np.minimum(shortest, d2)
    exposed = shortest[rows:, cols:]
    hits = []
    for limit in [64, 0]:
        available = (exposed <= limit) & v
        faces = np.zeros((v.shape[0] - 1, v.shape[1] - 1, 2), bool)
        for r, c in np.ndindex(faces.shape[:2]):
            if v[r : r + 2, c : c + 2].all():
                ul, ur, ll, lr = available[r : r + 2, c : c + 2].ravel()
                faces[r, c] = [ul and ll and ur, lr and ll and ur]
        hits.append(faces)
    return len(cells), hits[0], int(hits[1].sum())


def islands():
    v = np.zeros((27, 34), bool)
    v[:10, :10] = 1
    v[17:22, 23:28] = 1
    r, c = np.indices(v.shape)
    xyz = np.stack((c + 15, r + 23, np.full_like(r, 27)), axis=2).astype("f4")
    xyz[~v] = -1.0
    return from_arrays(xyz, v)


class Sampling(unittest.TestCase):
    def test_exact_against_brute_force(self):
        rng = np.random.default_rng(613)
        for v in [islands().valid, rng.random((23, 27)) < 0.66, rng.random((37, 29)) < 0.54]:
            fine = quads(v)
            for i, j in np.ndindex(4, 4):
                estimate = offset_score(v, fine, i, j)
                independent = brute(v, i, j)
                if independent is None:
                    self.assertIsNone(estimate["missing"])
                    self.assertFalse(support(v, estimate).any())
                    continue
                count, ref, interior = independent
                np.testing.assert_array_equal(support(v, estimate), ref)
                self.assertEqual(estimate["complete_coarse"], count)
                self.assertEqual(estimate["missing"], 2 * int(fine.sum()) - int(ref.sum()))
                self.assertEqual(estimate["direct_support"], interior)

    def test_inserts_only_invalid_sites(self):
        g = islands()
        plan = choose(g.valid)
        for q in plan["candidates"]:
            x, v = padded(g.xyz, g.valid, q)
            z = offset_score(v, quads(v), 0, 0)
            self.assertEqual(q["missing"], z["missing"])
            self.assertTrue((x[~v] == -1.0).all())
            np.testing.assert_array_equal(x[v], g.xyz[g.valid])
        self.assertGreater(plan["baseline"]["missing"], 0)
        self.assertEqual(plan["choice"]["missing"], 0)

    def test_strict_preservation_can_keep_original(self):
        v = np.zeros((30, 30), bool)
        v[:5, :5] = True
        v[17:22, 17:22] = True
        v[24:29, 17:22] = True
        v[21:25, 17:22] = True
        a = choose(v)
        best, _, z = rank(a, v, False)
        self.assertGreater(z["gained"], z["lost"])
        self.assertGreater(z["lost"], 0)
        p, _, t = rank(a, v, True)
        self.assertEqual(p, a["baseline"])
        self.assertEqual(t, dict(gained=0, lost=0))
        d = changes(v, a["baseline"], best)
        self.assertEqual(d["newly_supported"], z["gained"])
        self.assertEqual(d["newly_missing"], z["lost"])
        self.assertEqual(sum(d.values()), a["fine_triangles"])

    def test_invalid_and_tie(self):
        v = np.ones((13, 15), bool)
        q = choose(v)
        self.assertEqual(q["choice"], q["baseline"])
        for m in [np.ones((2, 3), bool), np.zeros((3, 5), bool), np.ones((9, 8), np.uint8)]:
            with self.assertRaises(ValueError):
                choose(m)
        g = islands()
        with self.assertRaises(ValueError):
            padded(g.xyz, g.valid, dict(rows=-1, cols=0))
        with self.assertRaises(ValueError):
            padded(g.xyz, g.valid, dict(rows=0, cols=4))
        with self.assertRaises(ValueError):
            padded(g.xyz, g.valid, dict(rows=True, cols=0))
        v = np.ones((7, 7), bool)
        v[0, 0] = False
        v[0, 4] = False
        v[4, 0] = False
        v[4, 4] = False
        p = choose(v)
        with self.assertRaises(ValueError):
            rank(p, v)

    def test_round_trip_and_local_map(self):
        with TemporaryDirectory() as d:
            d = Path(d)
            g = islands()
            g.xyz[0, 1, 0] = -9
            g.xyz[0, 2, 1] = -3
            g.xyz[0, 3, 2] = 0
            self.assertEqual(int(reader_mask(g.xyz, g.valid).sum()), int(g.valid.sum()) - 3)
            src = save_surface(d / "input", g)
            res = compare(src, d / "job", keep_supported=True)
            self.assertEqual(res["excluded_from_reader"], 3)
            self.assertEqual(res["turnover"]["lost"], 0)
            self.assertEqual(res, json.loads((d / "job" / "plan.json").read_bytes()))
            for label, item in res["arms"].items():
                y = read(d / "job" / label / "input.tifxyz")
                r, c = item["rows"], item["cols"]
                np.testing.assert_array_equal(y.valid[r:, c:], g.valid)
                np.testing.assert_array_equal(y.xyz[y.valid], g.xyz[g.valid])
            t = tifffile.imread(d / "job" / "changes.tif")
            self.assertEqual(t.shape, g.ok.shape)
            self.assertFalse((t & 12).any())
            self.assertEqual(int((t & 1).sum() + ((t >> 1) & 1).sum()), res["turnover"]["gained"])
            with self.assertRaises(FileExistsError):
                compare(src, d / "job")
            with self.assertRaises(FileExistsError):
                compare(src, src / "other")
            with self.assertRaises(ValueError):
                compare(src, d / "other", flatboi=d / "flatboi")
            np.testing.assert_array_equal(read(src).xyz, g.xyz)


if __name__ == "__main__":
    unittest.main()
