import base64
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from ctfiber.viewer import inspect, Inspector
from ctfiber.dataset import Case
from ctfiber.geometry import resample
from tools.alternatives import NearbyPaths


class Alternatives(unittest.TestCase):
    def test_equal_distance(self):
        p = np.array([10.0, 20.0, 20.0])
        q = np.array([74.0, 20.0, 20.0])

        def side(delta):
            return np.array([[2.0, 20.0 + delta, 20.0], [85.0, 20.0 + delta, 20.0]])

        paths = {
            "self": side(0),
            "same": side(3),
            "a": side(8),
            "far": side(23),
            "b": side(-10)[::-1],
            "short": side(-6) + np.array([59.0, 0.0, 0.0]),
            "cross": np.array([[74.0, -80.0, 20.0], [74.0, 110.0, 20.0]]),
        }
        ix = NearbyPaths(paths)
        results = ix.find("self", p, q)
        self.assertEqual([r.tree for r in results], ["a", "b"])
        for row in results:
            assert_allclose(np.linalg.norm(row.end - p), 64.0, atol=1e-10)
            assert_allclose(np.linalg.norm(row.end - q), row.separation, atol=1e-10)
        self.assertFalse(ix.find("self", p, p + np.array([31.0, 0.0, 0.0])))
        self.assertFalse(NearbyPaths({}).find("self", p, q))

    def test_chord_reversal_with_flipped_path(self):
        p = np.array([0.0, 0.0, 0.0])
        q = np.array([0.0, 0.0, 64.0])
        z = np.array([[6.0, 0.0, -1.0], [6.0, 0.0, 66.0]])
        self.assertEqual(len(NearbyPaths({"d": z}).find("x", p, q)), 1)
        self.assertEqual(len(NearbyPaths({"d": z[::-1]}).find("x", q, p)), 1)


class Viewer(unittest.TestCase):
    def setUp(self):
        self.vol = np.zeros((52, 55, 60), np.uint8)
        self.vol[16:19, 16:19, :] = 160
        self.origin = np.array([100, 200, 300])
        self.ends = np.array([[17.0, 17.0, 5.0], [17.0, 17.0, 50.0]])

    def test_stacks_and_corrections(self):
        base = inspect(self.vol, self.origin, self.ends)
        self.assertEqual(base["cols"], 46)
        self.assertEqual(base["spacing"], 1.0)
        self.assertLess(base["review"], 45)
        self.assertGreater(base["review"], 0)
        self.assertEqual(len(base64.b64decode(base["data"])), 46 * (2 * base["radius"] + 1) ** 2)
        obj = inspect(
            self.vol, self.origin, self.ends, [[10, 1.5, 2], [20, 0.0, 1]], with_scan=False
        )
        self.assertNotIn("data", obj)
        json.dumps(obj, allow_nan=False)
        geom = obj["geometry"]
        self.assertEqual(len(geom["control_points"]), 4)
        control = np.array([r["position"] for r in geom["control_points"]])
        line = np.array(geom["line_points"])
        for point in control:
            self.assertLess(np.linalg.norm(line - point, axis=1).min(), 1e-6)
        assert_allclose(control[[0, -1]], (self.ends + self.origin)[:, ::-1])
        assert_allclose(np.array(obj["uv"])[[10, 20]], [[1.5, 2.0], [0.0, 1.0]], atol=1e-6)

    def test_manual_reference_has_no_effect_on_solution(self):
        path = resample(self.ends, 9)
        path[4, :2] += 5
        case = Case("cube", "42", 45, path, np.zeros(3), np.zeros(3))
        session = Inspector(self.vol, self.origin, "cube", cases=[case])
        self.assertEqual(session.info()["cases"], ["42"])
        direct = session.query({"points": self.ends.tolist(), "scan": False})
        demo = session.query({"case": 0, "scan": False})
        self.assertIn("reference", demo)
        self.assertNotIn("reference", direct)
        assert_allclose(direct["geometry"]["line_points"], demo["geometry"]["line_points"])
        self.assertEqual(direct["review"], demo["review"])
        for key in (-1, 1, True, "0"):
            with self.assertRaises(ValueError):
                session.query({"case": key})

    def test_invalid_corrections(self):
        for v in (
            [[0, 0, 0]],
            [[10, 0, 0], [10, 0, 0]],
            [[2, 0, 0], [1, 0, 0]],
            [[4, 30, 80]],
            [[True, 0, 0]],
            [[45, 0, 0]],
            [[1, float("nan"), 0]],
        ):
            with self.assertRaises(ValueError):
                inspect(self.vol, self.origin, self.ends, v)

    def test_folded_reference_retains_every_crossing(self):
        path = resample(self.ends, 7)
        path[2, 2], path[3, 2] = path[3, 2], path[2, 2]
        path[2, 0] += 2
        r = inspect(self.vol, self.origin, self.ends, reference=path, with_scan=False)
        self.assertIsNone(r["reference"])
        folded = np.array(r["fold"])
        self.assertEqual(len(folded), len(path))
        self.assertGreater(folded[2, 0], folded[3, 0])
        assert_allclose(folded[[0, -1], 0], [0, r["cols"] - 1])

    def test_one_voxel(self):
        obj = inspect(self.vol, self.origin, [[1, 1, 1], [2, 1, 1]])
        self.assertEqual(obj["cols"], 3)
        self.assertEqual(obj["review"], 1)
        self.assertTrue(obj["warning"])
        self.assertEqual(len(base64.b64decode(obj["data"])), 3 * (2 * obj["radius"] + 1) ** 2)


if __name__ == "__main__":
    unittest.main()
