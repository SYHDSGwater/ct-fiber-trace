from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose

from ctfiber.api import trace, trace_chain
from ctfiber.learned import crop, portable, bundled
from ctfiber.portable import conv
from ctfiber.registration import Settings
from ctfiber.geometry import review_section


def demo():
    z, y, x = np.ogrid[:104, :48, :58]
    cy = 22 + 6 * np.sin(np.pi * (z - 4) / 95)
    return (175 * np.exp(-((y - cy) ** 2 + (x - 22) ** 2) / 10)).astype(np.uint8)


class Lazy:
    def __init__(self, arr):
        self.arr = arr
        self.shape = arr.shape
        self.dtype = arr.dtype
        self.boxes = []

    def __getitem__(self, key):
        self.boxes.append(key)
        return self.arr[key]


class Model(unittest.TestCase):
    def test_local(self):
        arr = demo()
        source = Lazy(arr)
        p = np.array([4.0, 22.0, 22.0])
        q = np.array([65.0, 22.0, 22.0])
        clip, base, axes = crop(source, p, q)
        self.assertEqual(clip.shape, (40, 24, 24))
        self.assertEqual(len(source.boxes), 1)
        self.assertLess(source.boxes[0][0].stop, len(arr))
        assert_allclose(base[[0, -1]], [p, q])
        self.assertEqual(axes.shape, (2, 3))

    def test_convolution(self):
        x = np.arange(8 * 7 * 6 * 2, dtype=np.float32).reshape(1, 8, 7, 6, 2) / 250
        w = np.arange(3 * 2 * 27, dtype=np.float32).reshape(3, 2, 3, 3, 3) / 100
        b = np.array([0.5, 1.0, 1.5], dtype=np.float32)
        out = conv(x, w, b, stride=(2, 1, 2), activation=False)
        expected = np.zeros((1, 4, 7, 3, 3))
        padded = np.pad(x, [(0, 0), (1, 1), (1, 1), (1, 1), (0, 0)])
        for z, y, a in np.ndindex((4, 7, 3)):
            patch = padded[0, 2 * z : 2 * z + 3, y : y + 3, 2 * a : 2 * a + 3]
            expected[0, z, y, a] = np.einsum("zyxi,oizyx->o", patch, w) + b
        assert_allclose(out, expected, atol=1e-4)

    def test_model_and_reverse(self):
        p, q = np.array([[4.0, 22.0, 22.0], [99.0, 22.0, 22.0]])
        im = demo()
        forward = trace(im, p, q, learned=True)
        reverse = trace(im, q, p, learned=True)
        self.assertEqual(len(forward.points), 32)
        self.assertIsNotNone(forward.learned_score)
        self.assertTrue(np.isfinite(forward.score))
        assert_allclose(forward.points[[0, -1]], [p, q], atol=0.0)
        assert_allclose(forward.points, reverse.points[::-1], atol=1e-6)
        assert_allclose(forward.review, reverse.review[::-1], atol=2e-5)
        assert_allclose(forward.score, reverse.score, atol=2e-4)
        i, n = review_section(forward.points, [forward])
        self.assertTrue(0 < i < n - 1)
        self.assertIs(bundled(), bundled())

    def test_short_and_flat(self):
        im = demo()
        controls = np.array([[4.0, 22.0, 22.0], [14.0, 23.0, 22.0], [71.0, 24.0, 21.0]])
        path, spans = trace_chain(im, controls, learned=True)
        self.assertIsNone(spans[0].learned_score)
        self.assertIsNotNone(spans[1].learned_score)
        assert_allclose(path[[0, len(spans[0].points) - 1, -1]], controls)
        z = trace(np.zeros_like(im), *controls[[0, 2]], learned=True)
        self.assertIsNone(z.score)
        self.assertTrue(z.fallback)

    def test_limits_and_archive(self):
        for cfg in (dict(pitch=0.0), dict(flow=np.nan), dict(radius=0), dict(blur=-0.1)):
            with self.assertRaises(ValueError):
                Settings(**cfg)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "object.npz"
            np.savez(path, array=np.array({"x": 1}, dtype=object))
            with self.assertRaises(ValueError):
                portable(path)


if __name__ == "__main__":
    unittest.main()
