"""Checks for the benchmark reductions and paired comparisons."""

from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

from ctfiber.dataset import Case, make_cases

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluate import plane_point
from summarize import curves, paired_check, pairwise, matches, coverage


class Study(unittest.TestCase):
    def test_plane_returns_first_forward_crossing(self):
        pts = np.array([[0.0, 0.0, 0.0], [6.0, 1.0, 0.0], [2.0, 2.0, 0.0], [10.0, 0.0, 0.0]])
        case = Case("example", "1", 10, pts, np.zeros(3), np.zeros(3))
        assert_allclose(plane_point(case, 0.5), [5, 5 / 6, 0])

    def test_centered_case(self):
        xml = '<things><thing id="8"><nodes>'
        coords = [3, 8, 10, 20, 80, 160, 244, 253]
        for i, v in enumerate(coords):
            xml += f'<node id="{i}" z="{v}" y="7" x="7"/>'
        xml += "</nodes><edges>"
        for i in range(len(coords) - 1):
            xml += f'<edge source="{i+1}" target="{i}"/>'
        xml += "</edges></thing></things>"
        cases, counts = make_cases(xml, "s1_00000_00000_00000_256")
        self.assertEqual(counts["included"], 1)
        assert_allclose(cases[0].endpoints[:, 0], [94.0, 158.0])
        assert_allclose(cases[0].left, [12.0, 0.0, 0.0])
        assert_allclose(cases[0].right, [12.0, 0.0, 0.0])

    def test_pairing_and_cube_weights(self):
        rows = []
        for method, err in [("chord", [2.0, 5.0, 9.0]), ("combined", [1.0, 4.0, 10.0])]:
            for j, k in enumerate("aab"):
                rows.append(
                    dict(
                        cube=k,
                        tree=str(j),
                        span="64",
                        method=method,
                        error=err[j],
                        uncertainty=[3, 1, 7][j],
                        fallback="",
                        ms=1.0,
                        symmetric=err[j],
                        max_error=err[j],
                    )
                )
        self.assertEqual(len(paired_check(rows)), 3)
        a = next(r for r in curves(rows) if r["cube"] == "pooled" and r["method"] == "combined")
        self.assertEqual(a["mean"], 5.0)
        self.assertEqual(a["macro"], 6.25)
        self.assertEqual(a["over4"], 1)
        result = next(pairwise(rows))
        self.assertAlmostEqual(result["mean_gain"], 1 / 3)
        self.assertEqual(result["macro_gain"], 0.0)
        self.assertEqual(result["wins"], 2)
        subset = next(r for r in coverage(rows) if r["coverage"] == 0.5 and r["cube"] == "pooled")
        self.assertEqual(subset["mean"], 2.5)
        with self.assertRaises(ValueError):
            paired_check(rows[:-1])
        with self.assertRaises(ValueError):
            paired_check(rows + [rows[1]])

    def test_paired_wins_and_auc_ties(self):
        rows = [
            dict(
                cube="x",
                tree=str(i),
                span="64",
                method="combined",
                separation=7.0,
                positive=p,
                negative=q,
                win=w,
            )
            for i, (p, q, w) in enumerate([(3, 3, 0.5), (4, 2, 1.0)])
        ]
        overall = next(matches(rows))
        self.assertEqual(overall["accuracy"], 0.75)
        self.assertEqual(overall["auc"], 0.875)
        self.assertEqual(overall["ties"], 1)


if __name__ == "__main__":
    unittest.main()
