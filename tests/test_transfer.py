"""Coordinate, missing-control, sparse-cache and link tests with artificial data."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose

from ctfiber.audit import audit, read_queue
from ctfiber.frames import binding, Frame
from ctfiber.io import write_new_json
from ctfiber.viewer import Inspector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from transfer import distance, summaries
from transfer_data import (
    SIDE,
    SOURCES,
    LocalTiles,
    directory_names,
    sha,
    record_id,
    implicit_fill,
    choose,
    tile_path,
)


class NewFrames(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.origin = [31, 16, 77]
        self.p = np.array([[7, 12, 14], [7, 12, 64]], float)

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_scaling(self):
        frame = Frame(4, "20251211183505")
        doc = frame.export(self.p, self.p, self.origin)
        expected = (self.p + self.origin)[:, ::-1] * 4
        assert_allclose(doc["line_points"], expected)
        self.assertEqual(binding(doc), ("20251211183505", 1))
        path = self.root / "plain.json"
        write_new_json(path, doc)
        pts, tags = frame.controls(path, self.origin)
        assert_allclose(pts, self.p)
        self.assertEqual(tags, [[]])
        with self.assertRaisesRegex(ValueError, "Wrong volume"):
            Frame(4, "another").controls(path, self.origin)
        for cp in doc["control_points"]:
            cp["position"] = (np.array(cp["position"]) * 0.5).tolist()
            cp["tags"] = ["break"]
        doc["coordinates"]["scale_factor"] = 0.5
        other = self.root / "scaled.json"
        write_new_json(other, doc)
        pts, tags = frame.controls(other, self.origin)
        assert_allclose(pts, self.p)
        self.assertEqual(tags, [["gap"]])

    def test_explicit_v3_space(self):
        self.assertEqual(binding({"vc_open_data_coordinate_space": "P/0123@L0"}), ("0123", 1))
        self.assertEqual(binding({}), (None, None))
        for d in (
            {"vc_open_data_coordinate_space": "P/0123@L1"},
            {"coordinates": {"volume_uuid": "1"}, "volume_uuid": "2"},
            {"coordinates": {"scale_factor": 2}, "scale_factor": 3},
            {"coordinates": {"scale_factor": True}},
            {"vc_open_data_source_coordinate_scale_factor": 3},
        ):
            with self.assertRaises(ValueError):
                binding(d)
        for x in (0, -1, True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                Frame(x)

    def test_queue_frame(self):
        a = Frame(4, "dataset")
        path = self.root / "segment.json"
        write_new_json(path, a.export(self.p, self.p, self.origin))
        vol = np.zeros((32, 32, 90), np.uint8)
        data = audit(vol, [path], self.origin, "test", frame=a)
        out = self.root / "queue.json"
        write_new_json(out, data)
        cases, origin, learned, b = read_queue(out, vol, "test", with_frame=True)
        self.assertEqual(b, a)
        view = Inspector(vol, origin, "test", cases=cases, grid=b, queue=True)
        self.assertFalse(learned)
        v = view.query({"case": 0, "scan": False})
        assert_allclose(
            np.array(v["geometry"]["line_points"])[[0, -1]], (self.p + self.origin)[:, ::-1] * 4
        )
        self.assertEqual(v["geometry"]["coordinates"]["volume_uuid"], "dataset")

    def test_omission_and_marker(self):
        xyz = [[40, 40, 40], [232, 56, 40], [424, 40, 40], [552, 40, 40]]
        doc = {"control_points": [{"position": x} for x in xyz]}
        case = choose(doc, "sample")
        self.assertEqual(case.index, 1)
        assert_allclose(case.omitted, [10, 14, 58])
        vol = np.zeros((22, 24, 144), np.uint8)
        view = Inspector(vol, [0, 0, 0], "test", cases=[case], grid=Frame(4))
        result = view.query({"case": 0, "scan": False})
        self.assertNotIn("reference", result)
        self.assertAlmostEqual(result["omitted"][0], 48)
        self.assertAlmostEqual(result["control_error"], 4)
        self.assertEqual(len(result["geometry"]["control_points"]), 2)
        # Altering the hidden marker alone must not change the path.
        case.omitted += np.array([2.0, 0.0, 2.0])
        other = view.query({"case": 0, "scan": False})
        assert_allclose(result["geometry"]["line_points"], other["geometry"]["line_points"])
        self.assertNotEqual(result["control_error"], other["control_error"])
        doc["control_points"][1]["segment_to_next"] = {"tags": ["gap"]}
        self.assertIsNone(choose(doc, "skipgap"))
        doc["control_points"][1] = {"position": xyz[1], "tags": ["break"]}
        self.assertIsNone(choose(doc, "skipbreak"))

    def test_distance(self):
        x = np.array([[1, 2, 3], [1, 2, 3], [1, 4, 3], [4, 4, 3]], float)
        for pt, d in (
            ([3, 4, 4], 1),
            ([1, 6, 3], 2),
            ([1, 1, 3], 1),
            ([1, 3, 3], 0),
            ([4, 4, 3], 0),
        ):
            self.assertAlmostEqual(distance(np.array(pt), x), d)

    def test_summaries(self):
        item = dict(
            source="X",
            chord=4,
            brightness=1,
            plain_ssd=5,
            registration=2,
            combined=1.2,
            extra_tangents=2,
        )
        table = list(summaries([item, dict(item, extra_tangents=None, combined=8)]))
        self.assertEqual(len(table), 11)
        self.assertEqual([x["n"] for x in table], [2] * 5 + [1] * 6)
        self.assertAlmostEqual(table[4]["mean"], 4.6)
        self.assertEqual(table[4]["wins_vs_chord"], 1)


class SparseCT(unittest.TestCase):
    def test_zarr_fill_requires_both_listing_and_metadata(self):
        array = '{"zarr_format":2,"dtype":"|u1","chunks":[128,128,128],"shape":[8398,3941,3941],"fill_value":0}'
        base = SOURCES["0332"].volume + "48/23/"
        listing = (
            f"<Result><Prefix>{base}</Prefix><IsTruncated>false</IsTruncated>"
            f"<Contents><Key>{base}12</Key></Contents></Result>"
        )
        self.assertEqual(implicit_fill(array, listing), bytes(SIDE**3))
        for bad in (
            listing.replace("false", "true"),
            listing.replace("12</Key>", "11</Key>"),
            listing.replace("</Result>", f"<Key>{base}11</Key></Result>"),
        ):
            with self.assertRaises(ValueError):
                implicit_fill(array, bad)
        with self.assertRaises(ValueError):
            implicit_fill(array.replace('value":0', 'value":1'), listing)

    def test_directory(self):
        html = (
            b'<a href="ok_2.json">yes</a><a href="../a.json">ignore</a><a href="x.txt">ignored</a>'
        )
        self.assertEqual(directory_names(html), {record_id("ok_2.json"): "ok_2.json"})

    def test_lazy_read(self):
        with tempfile.TemporaryDirectory() as folder:
            src = SOURCES["0332"]
            hashes = {}
            for i in range(2):
                key = "z0_0_" + str(i)
                file = tile_path(folder, src, key)
                file.parent.mkdir(parents=True, exist_ok=True)
                data = np.full((SIDE,) * 3, 10 + i, dtype="u1").tobytes()
                hashes[key] = sha(data)
                with file.open("xb") as f:
                    f.write(data)
            vol = LocalTiles(folder, src, hashes)
            data = vol[4:7, 40:44, 120:135]
            self.assertEqual(data.shape, (3, 4, 15))
            assert_allclose(data[:, :, :8], 10)
            assert_allclose(data[:, :, 8:], 11)
            self.assertFalse(vol[3:2, 3:8, 1:4].size)
            with self.assertRaisesRegex(ValueError, "outside"):
                vol[128:135, 12:34, 123:125]
            with self.assertRaisesRegex(ValueError, "checksum"):
                LocalTiles(folder, src, {"z0_0_0": "bad"})[1:2, 1:2, 1:2]
            with self.assertRaises(ValueError):
                tile_path(folder, src, "../../file")


if __name__ == "__main__":
    unittest.main()
