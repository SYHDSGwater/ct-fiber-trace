"""The display order must not turn a weak preference into an endorsement."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from unittest import TestCase
import numpy as np

from ctfiber.screen import Evidence, select
from ctfiber.choose import Option, screen_hint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from alternatives import Competitor
from screen_study import second, summarize


class TwoChoices(TestCase):
    def setUp(self):
        self.a = Evidence(64, -5, 1)
        self.b = Evidence(64, -8, 0.5)

    def test_inclusive_and_order(self):
        self.assertEqual(self.a.combined, -3.5)
        self.assertEqual(select([self.a, self.b]).index, 0)
        self.assertEqual(select([self.b, self.a]).index, 1)
        self.assertIsNone(select([self.a, self.a]).index)
        self.assertIsNone(select([self.b, self.b]).index)

    def test_invalid(self):
        for x in (None, np.nan, np.inf):
            self.assertIsNone(select([self.a, replace(self.b, model=x)]).index)
        self.assertIsNone(select([self.a]).index)
        self.assertIsNone(select([self.a, self.b, self.b]).index)
        self.assertIsNone(select([self.a, replace(self.b, chord=68)]).index)
        self.assertIsNone(select([replace(link, chord=31) for link in (self.a, self.b)]).index)
        self.assertIsNone(select([replace(link, chord=155) for link in (self.a, self.b)]).index)
        with self.assertRaises(ValueError):
            select([self.a, self.b], "first")

    def test_cutoff_switch(self):
        a, b = Evidence(96, -7, 1), Evidence(96, -10, 0)
        self.assertIsNone(select([a, b]).index)
        self.assertEqual(select([replace(x, chord=97) for x in (a, b)]).index, 0)
        self.assertEqual(select([a, b], "rank").index, 0)

    def test_component_disagreement(self):
        for alt in (Evidence(64, -10, 2), Evidence(64, -6, -1)):
            self.assertEqual(select([self.a, alt], "unique").index, 0)
            self.assertIsNone(select([self.a, alt]).index)
        self.assertIsNone(select([self.a, Evidence(64, -3, 2)], "unique").index)

    def test_two_other_paths(self):
        opts = [Competitor(str(i), np.array([0, 0, z]), float(z)) for i, z in enumerate((6, 9, 11))]
        self.assertIsNone(second([]))
        self.assertIsNone(second(opts[:2]))
        self.assertEqual(second(opts).tree, "2")
        rows = list(summarize([("s1", 64, "neither", (self.a, self.b))]))
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual((row["correct"], row["wrong"]), (0, 1))

    def test_hint_preserves_input_index(self):
        def option(i, r):
            return Option(
                i,
                np.zeros((2, 3)),
                r.chord,
                r.combined,
                "combined",
                registration=r.registration,
                model=r.model,
            )

        u, v = option(2, self.a), option(1, self.b)
        self.assertIn("End 2", screen_hint([u, v]))
        self.assertIn("End 2", screen_hint([v, u]))
        self.assertIn("No preferred", screen_hint([v, v]))
        self.assertEqual(screen_hint([u, v, v]), "")
        self.assertEqual(screen_hint([u, replace(v, mode="registration")]), "")
