"""The optional review study has to retain every unselected estimate."""

import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from review_budget import compute, combine
from replay import rank


def rows():
    data = []
    for i, (before, after) in enumerate(((3.0, 5.0), (7.0, 3.0), (4.0, 4.0), (1.0, 0.5))):
        data.append(
            dict(
                key=str(i),
                weakest=i,
                priority=-i,
                before=before,
                after=after,
                peak=before + 1,
                edited=after + 1,
            )
        )
    return data


class ReviewCurves(unittest.TestCase):
    def test_costs_count_both_sides(self):
        data = rows()
        result = compute(data, "weakest", 50)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["clicks"], 2)
        self.assertEqual(result["fixed"], 1)
        self.assertEqual(result["added"], 1)
        self.assertEqual(result["over4"], 1)
        self.assertEqual(result["touched"], 1)
        self.assertEqual(result["per_click"], 1)
        self.assertEqual(result["mean"], (5 + 3 + 4 + 1) / 4)
        self.assertEqual(compute(data, "priority", 25)["mean"], (3 + 7 + 4 + 0.5) / 4)
        self.assertEqual(compute(data, "priority", 0)["per_click"], None)
        self.assertEqual(
            compute(data, "priority", 100)["mean"], compute(data, "uniform", 100)["mean"]
        )

    def test_expectation_by_enumeration(self):
        data = rows()
        estimates = []
        for pair in itertools.combinations(data, 2):
            new = [dict(r, weakest=int(r not in pair)) for r in data]
            estimates.append(compute(new, "weakest", 50))
        avg = compute(data, "uniform", 50)
        for key, value in avg.items():
            self.assertAlmostEqual(value, sum(q[key] for q in estimates) / len(estimates))

    def test_fail_if_one_condition_missing(self):
        row = dict(
            cube="a",
            tree="1",
            method="combined",
            span="128",
            fallback="",
            score="-5",
            uncertainty="1.5",
            error="1",
            max_error="3",
        )
        review = dict(row, location="center", prior_error="1")
        with self.assertRaises(ValueError):
            combine([row], [review])
        with self.assertRaises(ValueError):
            combine([row], [review, review])
        both = combine([row], [review, dict(review, location="review")])
        self.assertEqual(len(both), 4)

    def test_ranking(self):
        items = dict(a=100, b=200, c=300)
        scores = dict(a=1, b=4, c=6)
        self.assertEqual(rank(items, scores, "tail"), [300])
        self.assertEqual(rank(items, scores, "median")[0], 200)
        with self.assertRaises(ValueError):
            rank(items, dict(a=7), "worst")


if __name__ == "__main__":
    unittest.main()
