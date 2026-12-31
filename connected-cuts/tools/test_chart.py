"""Independent replay via exact rational polygon clipping, plus deliberate failures."""

from fractions import Fraction as Rat
from math import isqrt
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from chart_certificate import UNIT, MICRO, check_cells
from chart_lift import match
from fine_strip import write_surface
from source_margin import run


def orient(p, a, b):
    x, y = p
    u, v = a
    r, s = b
    return (r - u) * (y - v) - (s - v) * (x - u)


def cut(polygon, a, b):
    result = []
    for start, end in zip(polygon[-1:] + polygon[:-1], polygon):
        d = orient(start, a, b)
        e = orient(end, a, b)
        if (d < 0) != (e < 0):
            result.append(tuple((d * y - e * x) / (d - e) for x, y in zip(start, end)))
        if e >= 0:
            result.append(end)
    return result


def triangle(p, uv, vertices):
    w = [orient(p, uv[i - 2], uv[i - 1]) for i in range(3)]
    return tuple(sum(k * Rat(float(a)) for k, a in zip(w, x)) / sum(w) for x in zip(*vertices))


def twice(points):
    return sum(x * v - y * u for (x, y), (u, v) in zip(points, points[1:] + points[:1]))


def slow(xyz, ok, raster, uv):
    """Clip every output triangle against each supported input face exactly."""
    peak = Rat(0)
    q = [tuple(Rat(int(v), UNIT) for v in r) for r in uv]
    for tri in ((0, 1, 3), (0, 3, 2), (0, 1, 2), (1, 3, 2)):
        output = [q[k] for k in tri]
        pos = [raster.reshape(-1, 3)[k] for k in tri]
        if twice(output) <= 0:
            return -2
        area = 0
        for y, x in np.argwhere(ok).tolist():
            for key in (((0, 0), (1, 0), (0, 1)), ((0, 1), (1, 0), (1, 1))):
                face = [(Rat(x + u), Rat(y + v)) for u, v in key]
                piece = output
                for u, v in zip(face, face[1:] + face[:1]):
                    piece = cut(piece, u, v)
                if not piece or twice(piece) == 0:
                    continue
                area += twice(piece)
                src = [xyz[y + v, x + u] for u, v in key]
                for p in piece:
                    a, b = triangle(p, output, pos), triangle(p, face, src)
                    peak = max(peak, sum((i - j) ** 2 for i, j in zip(a, b)))
        if area != twice(output):
            return -4
    n = isqrt(peak.numerator * MICRO**2 // peak.denominator)
    return n + int(Rat(n**2, MICRO**2) < peak)


def grid(rows, cols):
    v, u = np.indices((rows, cols))
    return np.stack([u + 10, v + 20, v * 0 + 10], axis=2).astype(np.float32)


def make_points(source, uv):
    arr = []
    for u, v in uv:
        x, y = map(int, (u, v))
        f = u - x
        g = v - y
        if f + g <= 1:
            keys = ((x, y, 1 - f - g), (x + 1, y, f), (x, y + 1, g))
        else:
            keys = ((x + 1, y + 1, f + g - 1), (x + 1, y, 1 - g), (x, y + 1, 1 - f))
        arr.append(sum(k * source[j, i].astype(float) for i, j, k in keys if k))
    return np.array(arr, np.float32).reshape(2, 2, 3)


def check(s, ok, q, p):
    pts = np.arange(4, dtype=np.int32)
    scores, _ = check_cells(s, ok, ok, p, np.zeros((2, 2), bool), pts, q, np.ones((1, 1), bool))
    return int(scores[0])


class Support(unittest.TestCase):
    def test_fraction_clipping(self):
        s = grid(4, 4)
        rng = np.random.default_rng(405902)
        ok = np.ones((3, 3), bool)
        whole = np.array([[0, 0], [3, 0], [0, 3], [3, 3]], int)
        cases = [whole * UNIT]
        for _ in range(22):
            delta = rng.integers(0, 48000, size=(4, 2))
            cases.append(whole * UNIT + np.where(whole == 0, delta, -delta))
        for i, q in enumerate(cases):
            s[:, :, 2] = rng.uniform(8.5, 11.0, s.shape[:2])
            ok[1, 1] = i % 5 != 1
            p = make_points(s, q.astype(float) / UNIT)
            self.assertEqual(check(s, ok, q, p), slow(s, ok, p, q))

    def test_same_corners_different_interior(self):
        s = grid(3, 3)
        q = UNIT * np.array([[0, 0], [2, 0], [0, 2], [2, 2]])
        ok = np.ones((2, 2), bool)
        away = make_points(s, q / UNIT)
        self.assertEqual(check(s, ok, q, away), 0)
        s[1, 1, 2] += 1
        self.assertEqual(check(s, ok, q, away), MICRO)
        s[1, 1, 2] = np.nextafter(s[1, 1, 2], np.float32(20))
        self.assertGreater(check(s, ok, q, away), MICRO)
        p = away.copy()
        p[1, 0, 2] += 0.02
        self.assertEqual(check(s, ok, q, p), -1)
        self.assertEqual(check(s, ok, q[[1, 0, 3, 2]], away[:, ::-1].copy()), -2)

    def test_shared_edge_and_outside(self):
        s = grid(4, 4)
        q = UNIT * np.array([[0, 0], [3, 0], [0, 3], [3, 3]])
        ok = np.ones((3, 3), bool)
        ok[1, 1] = False
        self.assertEqual(check(s, ok, q, make_points(s, q / UNIT)), -4)
        q[[2, 3], 1] = UNIT
        self.assertEqual(check(s, ok, q, make_points(s, q / UNIT)), 0)
        q[[2, 3], 1] += 1
        self.assertEqual(check(s, ok, q, make_points(s, q / UNIT)), -4)
        q = UNIT * np.array([[0, 0], [3, 0], [0, 1], [3, 1]])
        a = make_points(s, q / UNIT)
        np.testing.assert_array_equal(match(s, ok, a.reshape(-1, 3)), q)
        with self.assertRaises(ValueError):
            check(s, ok, q.astype(float), a)

    def test_diagonal_changes_surface(self):
        s = grid(2, 2)
        s[1, 1, 2] += 1.0
        q = UNIT * np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        ok = np.ones((1, 1), bool)
        self.assertEqual(check(s, ok, q, s), 500000)
        self.assertEqual(check(s, ok, q, s), slow(s, ok, s, q))

    @unittest.skipUnless(os.environ.get("CC_TEST_EXTENDED"), "Requires the extended binary")
    def test_write_and_replay(self):
        s = grid(11, 15)
        a = np.ones(s.shape[:2], bool)
        a[:, 14] = False
        b = np.ones_like(a)
        with TemporaryDirectory() as d:
            p = Path(d) / "candidate"
            q = Path(d) / "checked"
            for name, m in [
                ("original/input", a),
                ("variant/input", b),
                ("strict/review-cut", a),
                ("delivery/margin", b),
            ]:
                write_surface(p / (name + ".tifxyz"), s, m, [1.0, 1.0])
            ker = Path(os.environ["CC_TEST_EXTENDED"])
            report = run("make", p, q, ker)
            self.assertEqual(report["verified_cells"], 10)
            self.assertEqual(report["max_error_millionths"], 0)
            self.assertEqual(report, run("check", p, q, ker))
            with self.assertRaises(FileExistsError):
                run("make", p, q, ker)
            with np.load(q / "witness.npz", allow_pickle=False) as f:
                ids, uv = f["ids"], f["uv"]
            uv[4, 1] += UNIT
            with self.assertRaises(ValueError):
                check_cells(
                    s,
                    np.ones((10, 14), bool),
                    np.ones((10, 14), bool),
                    s,
                    a,
                    ids[::-1],
                    uv,
                    ~a[1:, 1:],
                )


if __name__ == "__main__":
    unittest.main()
