"""Coordinate invariants at the boundary with the VC3D geometry reader."""

from __future__ import annotations

from copy import deepcopy
import json
from unittest import TestCase
from uuid import UUID

import numpy as np

from ctfiber.api import trace_chain
from ctfiber.export import control_indices, proposal
from ctfiber.frames import Frame


class OrderedControls(TestCase):
    def setUp(self):
        self.line = np.array([[0, 1.25, 3.5], [2, 3, 5], [4, 4, 6], [8, 5, 7]])
        self.points = self.line[[0, 2, 3]]
        self.grid = Frame(4, "example")
        self.doc = proposal(self.line, self.points, [1, 5, 4], grid=self.grid)

    def test_exact_indices(self):
        result = json.loads(json.dumps(self.doc, allow_nan=False))
        self.assertEqual(control_indices(result), [0, 2, 3])
        self.assertEqual(result["line_points"][0], [30.0, 25.0, 4.0])
        self.assertEqual(result["coordinates"], {"volume_uuid": "example", "scale_factor": 1})
        self.assertEqual(UUID(result["uuid"]).version, 4)
        self.assertTrue(all(set(p) == {"position"} for p in result["control_points"]))

    def test_negative_direction(self):
        rev = proposal(self.line[::-1], self.points[::-1])
        self.assertEqual(control_indices(rev), [0, 1, 3])

    def test_fractions_cannot_be_rounded(self):
        doc = deepcopy(self.doc)
        doc["control_points"][1]["position"][0] += 1e-9
        with self.assertRaisesRegex(ValueError, "exactly"):
            control_indices(doc)

    def test_closed_chain_rejected(self):
        line = np.vstack((self.line, self.line[:1]))
        with self.assertRaisesRegex(ValueError, "order"):
            proposal(line, line)

    def test_early_endpoint_rejected(self):
        line = np.vstack((self.line, self.line[[1, 3]]))
        with self.assertRaisesRegex(ValueError, "open spans"):
            proposal(line, self.points)
        with self.assertRaisesRegex(ValueError, "open spans"):
            proposal(self.line, self.points[1:])

    def test_nonfinite_rejected(self):
        self.line[1, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            proposal(self.line, self.points)

    def test_flat_ct_multispan(self):
        image = np.zeros((48, 32, 32), dtype=np.uint8)
        p = np.array([[0.0, 1, 2], [19.5, 20.75, 22.5], [44, 3, 6]])
        line, spans = trace_chain(image, p, learned=True)
        doc = proposal(line, p, grid=self.grid)
        self.assertEqual(control_indices(doc), [0, len(spans[0].points) - 1, len(line) - 1])
        self.assertTrue(all(x.fallback for x in spans))
