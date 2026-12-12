import unittest

import numpy as np

from ctfiber.api import trace
from ctfiber.choose import rank_endpoints
from ctfiber.example import phantom
from ctfiber.viewer import Inspector


class Choices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img, cls.items = phantom()

    def test_same_score_as_independent_trace(self):
        p, q = self.items[0].endpoints
        wrong = self.items[1].endpoints[1]
        for mode in (False, True):
            ranked = rank_endpoints(self.img, p, [wrong, q], learned=mode)
            self.assertEqual([o.index for o in ranked], [2, 1])
            direct = trace(self.img, p, q, learned=mode)
            self.assertAlmostEqual(direct.score, ranked[0].score)
            self.assertEqual(ranked[0].row()["option"], 2)
            self.assertGreater(ranked[0].score, ranked[1].score)
            self.assertTrue(
                Inspector(self.img, [0, 0, 0], "x", cases=ranked, choices=True).info()["choices"]
            )

    def test_rank_unscored_and_invalid(self):
        im = np.zeros((41, 42, 43), dtype=np.float32)
        p = [1, 2, 3]
        ranked = rank_endpoints(im, p, [[32, 1, 1], [32, 2, 1]])
        self.assertTrue(all(x.score is None for x in ranked))
        self.assertEqual([x.index for x in ranked], [1, 2])
        with self.assertRaises(ValueError):
            rank_endpoints(im, p, [[32, 1, 1]])
        with self.assertRaises(ValueError):
            rank_endpoints(im, p, [[32, 1, 1], p])

    def test_consistent_method_and_ties(self):
        p, q = self.items[0].endpoints
        ranked = rank_endpoints(self.img, p, [q, q, p + np.array([10, 0, 0])], learned=True)
        self.assertTrue(all(o.mode == "registration" for o in ranked))
        self.assertEqual([o.index for o in ranked if o.tie], [1, 2])


if __name__ == "__main__":
    unittest.main()
