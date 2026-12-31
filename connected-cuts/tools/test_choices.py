"""Independent small-grid exhaustive checks of the fixed-witness optimizer."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest

import numpy as np
from scipy import ndimage as ndi

from check_choices import audit, prove_block
from fine_strip import write_surface
from grid import from_arrays
from margin_choices import Problem, augment
from max_margin import run
from strip_cost import cells, CROSS


def flat(h, w):
    y, x = np.indices((h, w), np.float32)
    return np.stack((x + 10, y + 20, np.full_like(x, 30)), axis=-1)


def brute(base, pool, allowed):
    """Enumerate vertices and count reachable quads without either search."""
    free = np.flatnonzero(pool & ~base)
    best = 0
    old = cells(base)
    for bits in range(1 << len(free)):
        current = base.copy()
        for j, i in enumerate(free):
            if bits & (1 << j):
                current.flat[i] = True
        whole = cells(current)
        add = whole & ~old
        if (add & ~allowed).any():
            continue
        reached = ndi.binary_propagation(old, structure=CROSS, mask=whole)
        if (add & ~reached).any():
            continue
        best = max(best, int(add.sum()))
    return best


class Compare(unittest.TestCase):
    def test_exhaustive_subsets(self):
        random = np.random.default_rng(901924)
        searched = solved = 0
        for repeat in range(152):
            m = np.ones((5, 6), bool)
            n = int(random.integers(1, 10))
            m.flat[random.choice(np.arange(12, 30), n, replace=False)] = False
            v = np.ones_like(m)
            shape = flat(*m.shape)
            baseline = from_arrays(shape, m)
            if ndi.label(baseline.ok, CROSS)[1] != 1:
                continue
            full = from_arrays(shape, v)
            good = random.random(full.ok.shape) > 0.34
            eps = np.where(good[~baseline.ok], 1000000, 1000001)
            result, chosen, r = augment(baseline, full, np.zeros_like(m), eps)
            score = brute(m, v, good)
            self.assertEqual(r["upper"], score)
            self.assertEqual(r["further"], score)
            self.assertEqual(int(chosen.sum()), score)
            proof = audit(baseline.ok, full.ok, m, v, m | result, eps, 1.0)
            self.assertEqual(proof["checked_extra"], score)
            self.assertTrue(proof["proved"])
            if score:
                with self.assertRaises(ValueError):
                    audit(baseline.ok, full.ok, m, v, m, eps, 1.0)
                solved += 1
            # A tight computational cap cannot invalidate the interval.
            _, _, cap = augment(baseline, full, np.zeros_like(m), eps, budget=1)
            self.assertLessEqual(cap["further"], score)
            self.assertGreaterEqual(cap["upper"], score)
            searched += 1
        self.assertGreaterEqual(searched, 100)
        self.assertGreaterEqual(solved, 40)

    def test_cannot_change_a_lock(self):
        g = flat(4, 6)
        m = np.ones((4, 6), bool)
        m[-1] = False
        old = from_arrays(g, m)
        full = from_arrays(g, np.ones_like(m))
        fixed = np.zeros_like(m)
        fixed[-1, :2] = True
        err = np.array([0, 0, -2, 0, 0], np.int64)
        selected, change, d = augment(old, full, fixed, err)
        self.assertTrue(selected[fixed].all())
        self.assertEqual(change.sum(), 3)
        self.assertFalse(change[-1, 2])
        self.assertEqual(d["upper"], 2)
        err[0] = -1
        with self.assertRaises(ValueError):
            augment(old, full, fixed, err)
        with self.assertRaises(ValueError):
            Problem.sparse((3, 3), [0, 0], [1, 1], [0, 0], [1, 1], [])

    def test_induced_forbidden_cell(self):
        options = {(0, 0): {1}, (0, 1): {1, 2}, (0, 2): {2}}
        allowed = {(0, 0), (0, 2)}
        self.assertGreater(prove_block(options, allowed, allowed, {(0, 2)}, 100), 0)
        with self.assertRaises(ValueError):
            prove_block(options, allowed, allowed, allowed, 100)
        with self.assertRaises(RuntimeError):
            prove_block(options, allowed, allowed, {(0, 2)}, 0)
        with self.assertRaises(ValueError):
            prove_block(options, allowed, set(), {(0, 0)}, 100)

    @unittest.skipUnless(os.environ.get("CC_TEST_EXTENDED"), "Requires the extended binary")
    def test_reader_and_witness(self):
        kernel = Path(os.environ["CC_TEST_EXTENDED"])
        g = flat(10, 11)
        mask = np.ones(g.shape[:2], bool)
        earlier = mask.copy()
        earlier[-1, :] = False
        with TemporaryDirectory() as tmp:
            fine = Path(tmp) / "pair"
            for key, support in [
                ("original/input", earlier),
                ("variant/input", mask),
                ("strict/review-cut", earlier),
                ("delivery/margin", mask),
            ]:
                write_surface(fine / (key + ".tifxyz"), g, support, [1.0, 1.0])
            out = Path(tmp) / "output"
            report = run("make", fine, out, kernel)
            self.assertTrue(report["independent"]["proved"])
            self.assertEqual(report["check"]["verified_cells"], 10)
            self.assertEqual(report, run("check", fine, out, kernel))
            with self.assertRaises(FileExistsError):
                run("make", fine, out, kernel)
            # Deliberately corrupt a test fixture built above, inside the fresh temporary directory.
            record = out / "source.json"
            broken = json.loads(record.read_bytes())
            broken["search"]["upper"] += 1
            record.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):
                run("check", fine, out, kernel)


if __name__ == "__main__":
    unittest.main()
