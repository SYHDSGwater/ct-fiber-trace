"""Public tracing API over chunked and file-backed arrays."""

from __future__ import annotations

import hashlib
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose
import tifffile

from ctfiber.api import trace
from ctfiber.io import open_volume


def digest(folder):
    return {
        p.relative_to(folder): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file()
    }


class Formats(unittest.TestCase):
    def setUp(self):
        z, y, x = np.ogrid[:80, :60, :51]
        self.image = (
            100 * np.exp(-((x - 22) ** 2 + (y - 30 - 4 * np.sin(z * 0.09)) ** 2) / 6)
        ).astype("uint8")
        self.p = [6, 32, 22]
        self.q = [70, 28, 22]

    def check(self, folder, path):
        before = digest(folder)
        expected = trace(self.image, self.p, self.q, learned=True)
        test = trace(open_volume(path), self.p, self.q, learned=True)
        assert_allclose(test.points, expected.points, rtol=0, atol=1e-5)
        self.assertAlmostEqual(test.score, expected.score, places=5)
        self.assertEqual(digest(folder), before)

    def test_npy_and_tiff(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            np.save(root / "im.npy", self.image, allow_pickle=False)
            tifffile.imwrite(root / "cube.tiff", self.image, photometric="minisblack")
            tifffile.imwrite(
                root / "z.tif", self.image, photometric="minisblack", compression="deflate"
            )
            for name in ("im.npy", "cube.tiff", "z.tif"):
                with self.subTest(name):
                    self.check(root, root / name)

    @unittest.skipUnless(find_spec("zarr"), "Optional zarr dependency")
    def test_chunked_array(self):
        import zarr

        major = int(zarr.__version__.split(".")[0])
        for v in [2, 3] if major >= 3 else [2]:
            with self.subTest(v), TemporaryDirectory() as td:
                root = Path(td)
                path = root / "pyramid.zarr" / "2"
                array = zarr.open_array(
                    str(path),
                    mode="w-",
                    shape=self.image.shape,
                    dtype=self.image.dtype,
                    chunks=(21, 21, 21),
                    **({"zarr_format": v} if major >= 3 else {}),
                )
                array[:] = self.image
                del array
                self.check(root, path)
                with self.assertRaises(ValueError):
                    open_volume(path.parent)


if __name__ == "__main__":
    unittest.main()
