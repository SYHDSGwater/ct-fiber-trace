from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose

from ctfiber.audit import audit, inputs, report_html, read_queue
from ctfiber.io import read_controls, vc3d, write_new_json
from ctfiber.viewer import Inspector


class Audit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.im = np.zeros((32, 38, 44), np.uint8)
        self.im[12:16, 12:17, :] = 200
        self.clicks = np.array([[14, 14, 2], [14, 14, 17], [14, 14, 39]], float)
        self.origin = np.array([23, 37, 119])
        self.fiber = vc3d(self.clicks, self.clicks, self.origin)

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_only(self):
        first = self.root / "a.json"
        second = self.root / "b.json"
        write_new_json(first, self.fiber)
        write_new_json(second, {"type": "something_else"})
        contents = [p.read_bytes() for p in [first, second]]
        data = audit(self.im, inputs([self.root, first]), self.origin, "v.npy")
        self.assertEqual([p.read_bytes() for p in [first, second]], contents)
        self.assertEqual(len(data["issues"]), 1)
        rows = data["rows"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["traceable"] for r in rows))
        self.assertLessEqual(rows[0]["support"], rows[1]["support"])
        out = self.root / "review.json"
        write_new_json(out, data)
        queue, origin, learned = read_queue(out, self.im, "v.npy")
        self.assertFalse(learned)
        self.assertEqual(len(queue), 2)
        assert_allclose(origin, self.origin)
        session = Inspector(self.im, origin, "v.npy", cases=queue, queue=True)
        self.assertTrue(session.info()["queue"])
        s = session.query({"case": 0, "scan": False})
        self.assertNotIn("reference", s)
        self.assertAlmostEqual(s["support"], rows[0]["support"])
        for image, label in ((self.im, "wrong.npy"), (self.im[:-1], "v.npy")):
            with self.assertRaises(ValueError):
                read_queue(out, image, label)

    def test_queue_order(self):
        path = self.root / "p.json"
        write_new_json(path, self.fiber)
        data = audit(self.im, [path], self.origin, "v.npy", order="priority", learned=True)
        priorities = [r["priority"] for r in data["rows"]]
        self.assertTrue(all(v is not None and np.isfinite(v) for v in priorities))
        self.assertEqual(priorities, sorted(priorities, reverse=True))
        self.assertEqual(data["order"], "priority")
        self.assertIn("Highest path priority first", report_html(data))
        with self.assertRaises(ValueError):
            audit(self.im, [path], self.origin, "v.npy", order="other")

    def test_skipped(self):
        self.fiber["control_points"][0]["segment_to_next"] = {"tags": ["gap"]}
        path = self.root / "gaps.json"
        write_new_json(path, self.fiber)
        pos, tags = read_controls(path, self.origin)
        assert_allclose(pos, self.clicks)
        self.assertEqual(tags, [["gap"], []])
        data = audit(self.im, [path], self.origin, "v.npy")
        self.assertEqual(data["rows"][-1]["note"], "Tagged gap")
        self.assertFalse(data["rows"][-1]["traceable"])
        data = audit(self.im, [path], [0, 0, 0], "v.npy")
        self.assertFalse(any(r["traceable"] for r in data["rows"]))

    def test_escaping_and_flat_ct(self):
        p = self.root / "well & truly.json"
        write_new_json(p, self.fiber)
        data = audit(np.zeros_like(self.im), [p], self.origin, "<script>untrusted</script>")
        self.assertTrue(all(v["support"] is None for v in data["rows"]))
        out = report_html(data)
        self.assertNotIn("<script>", out)
        self.assertIn("well &amp; truly", out)
        self.assertIn("flat CT", out)

    def test_legacy(self):
        coords = self.fiber["line_points"]
        p = self.root / "v1.json"
        write_new_json(p, {"control_points": coords})
        pos, tags = read_controls(p, self.origin)
        assert_allclose(pos, self.clicks)
        self.assertEqual(tags, [[], []])
        for j, invalid in enumerate(
            [
                {},
                {"control_points": [[1, 2]]},
                {"version": True},
                {"control_points": [["nan", 1, 2]]},
            ]
        ):
            p = self.root / f"bad-{j}.json"
            write_new_json(p, invalid)
            with self.assertRaises(ValueError):
                read_controls(p, [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
