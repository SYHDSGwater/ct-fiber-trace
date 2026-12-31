"""Negative certificate tests and an independent small exhaustive search."""

import unittest
import copy
import numpy as np
from scipy import ndimage as ndi
from small_core import audit, generate, Undecided
from core_certificate import verify, prove, inputs
from grid import from_arrays


class Corners(unittest.TestCase):
    def example(self):
        cells = np.column_stack([np.zeros(25, np.int64), np.arange(25)])
        return cells, np.full(25, 1000000, np.int64), np.array([[8, 17]], np.int64)

    def test_exact_separation(self):
        data = self.example()
        cert = prove(*data)
        report = verify(*data, cert)
        self.assertEqual(report["method"], "corners")
        self.assertEqual(report["leaves"], 4)
        self.assertEqual(report["needs_connectivity"], 4)
        self.assertLess(report["upper"], 0.8)
        self.assertTrue(report["excludes_ninety"])
        with self.assertRaises(Undecided):
            generate(*data, max_nodes=1)

    def test_counterexamples(self):
        data = self.example()
        witness = prove(*data)
        broken = copy.deepcopy(witness)
        broken["branches"][1].pop()
        with self.assertRaises(ValueError):
            verify(*data, broken)
        with self.assertRaises(ValueError):
            verify(*data, dict(witness, branches=[]))
        with self.assertRaises(ValueError):
            verify(*data, dict(witness, instance="other"))
        wrong = copy.deepcopy(witness)
        wrong["branches"][1][1][1] = witness["branches"]
        with self.assertRaises(ValueError):
            verify(*data, wrong)
        cells, w, contacts = data
        with self.assertRaises(Undecided):
            prove(cells, w, np.array([[0, 24]], np.int64))
        with self.assertRaises(ValueError):
            audit(cells, w, contacts, [False, []])

    def test_integer_packing(self):
        y, x = np.indices((4, 4))
        s = from_arrays(np.stack([x, y, x * 0 + 8], 2).astype(np.float32), np.ones_like(x, bool))
        q = np.array([[0, 8]], np.int64)
        data = inputs(s, q, 1)
        report = prove(*data)
        self.assertEqual(report["method"], "packing")
        self.assertTrue(verify(*data, report)["excludes_ninety"])
        with self.assertRaises(ArithmeticError):
            verify(*data, dict(report, charges=[10**15]))
        for example in ([0], [-1], [True], [0.5]):
            with self.assertRaises(ValueError):
                verify(*data, dict(report, charges=example))
        with self.assertRaises(ValueError):
            inputs(s, q, 2)

    def test_agreement_with_exhaustive_vertex_deletions(self):
        # Enumerate 4,096 vertex masks once. Compute the best component
        # of every different possible six-cell support without tree pruning.
        choices = np.arange(4096)[:, None]
        v = ((choices >> np.arange(12)) & 1).reshape(-1, 3, 4) > 0
        possible = v[:, :2, :3] & v[:, 1:, :3] & v[:, :2, 1:] & v[:, 1:, 1:]
        possible = np.unique(possible.reshape(-1, 6), axis=0)
        rng = np.random.default_rng(9260)
        cells = np.argwhere(np.ones((2, 3), bool))
        for trial in range(36):
            weights = rng.integers(1, 90, 6, dtype=np.int64) * 10000
            contacts = np.unique(
                np.array([rng.choice(6, size=2, replace=False) for _ in range(1 + trial % 4)]),
                axis=0,
            )
            valid = possible[~possible[:, contacts].all(-1).any(-1)]
            largest = 0
            for m in valid:
                labels, count = ndi.label(m.reshape(2, 3), np.ones((3, 3)))
                for j in range(count):
                    largest = max(largest, int(weights[labels.ravel() == j + 1].sum()))
            cannot = 10 * (int(weights.sum()) - largest) > int(weights.sum()) + 4 * len(weights)
            if cannot:
                tree, count = generate(cells, weights, contacts)
                self.assertEqual(audit(cells, weights, contacts, tree)["nodes"], count)
            else:
                with self.assertRaises(Undecided):
                    generate(cells, weights, contacts)


if __name__ == "__main__":
    unittest.main()
