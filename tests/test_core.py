from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree as ET

import numpy as np
from numpy.testing import assert_allclose
import tifffile

from ctfiber.api import trace, trace_chain
from ctfiber.dataset import path_from_tree, longest_inside, DEV, TEST
from ctfiber.geometry import resample, distances
from ctfiber.io import open_volume, vc3d, write_new_json, read_control_points
from ctfiber.metrics import errors
from ctfiber.registration import graph, smooth_chain


def tube():
    # Unit-test phantom only. All reported results use the real scans.
    z, y, x = np.ogrid[:72, :44, :48]
    track = 19 + 5 * np.sin((z - 4) * np.pi / 63)
    return (200 * np.exp(-((y - track) ** 2 + (x - 23) ** 2) / 12)).astype(np.uint8)


class Geometry(unittest.TestCase):
    def test_symmetry(self):
        im = tube()
        a, b = [4, 19, 23], [67, 19, 23]
        ab = trace(im, a, b)
        ba = trace(im, b, a)
        assert_allclose(ab.points, ba.points[::-1], atol=1e-4)
        assert_allclose(ab.spread, ba.spread[::-1], atol=1e-4)
        assert_allclose(ab.log_support, ba.log_support, atol=1e-4)
        assert_allclose(ab.points[[0, -1]], [a, b], atol=0)
        self.assertGreater(ab.points[:, 1].max(), 22)
        self.assertTrue(np.all(ab.spread >= 0))

    def test_equivariance(self):
        im = tube()
        a, b = [4, 19, 23], [67, 19, 23]
        pred = trace(im, a, b)
        flipped = trace(im.transpose(2, 1, 0), a[::-1], b[::-1])
        assert_allclose(pred.points, flipped.points[:, ::-1], atol=1e-4)
        scaled = trace((im.astype(float) + 10) * 2, a, b)
        assert_allclose(pred.points, scaled.points, atol=1e-4)

    def test_near_edge(self):
        im = tube()
        points = trace(im, [0, 0, 0], [56.2, 0.1, 3.6]).points
        self.assertTrue(np.isfinite(points).all())
        self.assertTrue(np.all((points >= 0) & (points <= np.array(im.shape) - 1)))

    def test_flat_and_multiclick(self):
        clicks = np.array([[2, 3.5, 1], [21, 28, 23], [29, 16, 18]])
        im = np.ones((30, 34, 35))
        line, spans = trace_chain(im, clicks)
        self.assertTrue(all(s.fallback for s in spans))
        self.assertEqual(len(spans), 2)
        assert_allclose(line[[0, len(spans[0].points) - 1, -1]], clicks)
        self.assertTrue(np.all(np.diff(distances(line)) > 0))

    def test_bad_arguments(self):
        im = tube()
        for q in ([4, 19, 23], [np.nan, 0, 3], [-1, 2, 3], [10, 4, 48], [7, 2]):
            with self.assertRaises(ValueError):
                trace(im, [4, 19, 23], q)
        with self.assertRaises(ValueError):
            trace(im[1], [0, 0, 0], [2, 3, 4])
        with self.assertRaises(ValueError):
            trace(np.zeros((300, 2, 2)), [0, 0, 0], [280, 0, 0])
        im = im.astype(float)
        im[15] = np.nan
        with self.assertRaises(ValueError):
            trace(im, [4, 19, 23], [60, 19, 23])

    def test_metrics(self):
        x = np.array([[0, 0, 0], [0.1, 0.5, 0.1], [5, 10, 5]])
        assert_allclose(resample(x, 3)[[0, -1]], x[[0, -1]])
        self.assertEqual(errors(x, x)["symmetric"], 0.0)
        self.assertEqual(errors(x, x)["error"], 0.0)


class Chain(unittest.TestCase):
    def test_matches_all_paths(self):
        # Enumerate exact tiny posterior with an invalid cell and both ends pinned.
        _, g = graph(3, 1)
        rng = np.random.default_rng(24)
        edge = rng.random((3, 9, 9)).astype(np.float32)
        node = rng.random((4, 9)).astype(np.float32)
        offset = np.column_stack((np.zeros(9), np.mgrid[-1:2, -1:2].reshape(2, -1).T))
        valid = np.ones((4, 9), bool)
        valid[1, 2] = False
        for alpha in (0.0, 0.8, 1.0):
            info = {}
            shift, std, mass = smooth_chain(edge, node, g, offset, valid, alpha, info)
            cost = np.full((3, 9, 9), np.inf)
            for d in range(9):
                for u, v in enumerate(g[d]):
                    if v < 9:
                        cost[:, u, v] = edge[:, d, u]
            for j in range(3):
                cost[j, ~valid[j], :] = np.inf
                cost[j, :, ~valid[j + 1]] = np.inf
            adj = np.zeros_like(node)
            for j in range(3):
                adj[j, valid[j]] += cost[j].min(1)[valid[j]]
                adj[j + 1, valid[j + 1]] += cost[j].min(0)[valid[j + 1]]
            unary = node - 0.5 * alpha * adj
            matrix = np.diag(np.exp(-unary[0].astype(float)))
            for step in range(3):
                matrix = matrix @ np.exp(-cost[step] - unary[step + 1, None, :])
            expected = np.log(matrix[4, 4] / np.sqrt(matrix[4, :].sum() * matrix[:, 4].sum()))
            assert_allclose(info["log_support"], expected, atol=5e-6)
            e = (
                cost[0, 4, :, None]
                + cost[1]
                + cost[2, None, :, 4].reshape(1, -1)
                + unary[1, :, None]
                + unary[2, None, :]
            )
            pr = np.exp(-e)
            pr /= pr.sum()
            for i, pp in [(1, pr.sum(1)), (2, pr.sum(0))]:
                m = pp @ offset
                assert_allclose(shift[i], m, atol=5e-6)
                assert_allclose(std[i], np.sqrt(pp @ ((offset - m) ** 2).sum(1)), atol=5e-6)
                assert_allclose(mass[i], 1 - pp[4], atol=5e-6)


class Inputs(unittest.TestCase):
    def test_reorder_xml(self):
        xml = (
            "<thing><nodes>"
            + "".join(f'<node id="{i}" x="0" y="1" z="{i}"/>' for i in [2, 1, 4, 3])
            + '</nodes><edges><edge source="2" target="3"/><edge source="1" target="2"/><edge source="4" target="3"/></edges></thing>'
        )
        assert_allclose(path_from_tree(ET.fromstring(xml))[:, 0], [1, 2, 3, 4])
        broken = xml.replace("</edges>", '<edge source="2" target="4"/></edges>')
        self.assertIsNone(path_from_tree(ET.fromstring(broken)))

    def test_disjoint_runs(self):
        x = np.array([[6, 6, 6], [8, 8, 8], [0, 2, 8], [12, 12, 12], [16, 10, 7]])
        assert_allclose(longest_inside(x, 24, 4), x[-2:])

    def test_split(self):
        self.assertEqual(len(set(DEV + TEST)), 11)
        for d in DEV:
            for t in TEST:
                if d[:2] != t[:2]:
                    continue
                a, b = (np.array(s.split("_")[1:], dtype=int) for s in (d, t))
                self.assertTrue(np.any((a[:3] + a[3] <= b[:3]) | (b[:3] + b[3] <= a[:3])))

    def test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            im = tube()
            np.save(root / "im.npy", im)
            tifffile.imwrite(root / "im.tif", im, photometric="minisblack")
            for file in (root / "im.npy", root / "im.tif"):
                assert_allclose(open_volume(file), im)
            clicks = np.array([[1, 2, 3], [4, 5, 6]])
            obj = vc3d(clicks, clicks, (100, 200, 300))
            assert_allclose(obj["line_points"], [[303, 202, 101], [306, 205, 104]])
            path = root / "curve.json"
            write_new_json(path, obj)
            with self.assertRaises(FileExistsError):
                write_new_json(path, {})
            assert_allclose(read_control_points(path, (100, 200, 300)), clicks)


if __name__ == "__main__":
    unittest.main()
