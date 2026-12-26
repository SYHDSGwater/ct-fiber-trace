from __future__ import annotations

import unittest
import numpy as np
from gaps import crossing,leaf_contacts as lc
from gaps.surface_views import faces


class Tiles(unittest.TestCase):
    def test_two_pass(self):
        rng = np.random.default_rng(6350)
        for shape in ((2,2),(8,7),(10,11),(19,4)):
            p = rng.normal(size=shape+(3,)).astype(np.float32)
            t = faces(np.ones(shape,bool))
            cross,bad = crossing.intersections(p,t,compiled=False)
            for tile in (1,4,5,13):
                report = lc.inspect(p,tile=tile)
                self.assertSetEqual(cross,report.cross)
                self.assertSetEqual(bad,report.small)
                self.assertGreaterEqual(report.candidates,len(cross))

    def test_plane(self):
        x,y = np.mgrid[:17,:14]
        p = np.stack([x,y,np.zeros_like(x)],-1).astype(np.float32)
        report = lc.inspect(p,spacing=1.)
        self.assertFalse(report.cross or report.small or report.close)
        p[4,5] = p[4,6]
        report = lc.inspect(p,spacing=1.)
        self.assertTrue(report.small)
        p[13,10] = p[5,5]
        report = lc.inspect(p,spacing=1.)
        self.assertTrue(report.close)
        self.assertTrue(report.cross)

    def test_reject(self):
        p = np.zeros((5,6,3),np.float32)
        for src in (p.astype(np.float64),p[:1],p[:,:,1:]):
            with self.assertRaises(ValueError):
                lc.inspect(src)
        with self.assertRaises(ValueError):
            lc.inspect(p,tile=0)
        with self.assertRaises(ValueError):
            lc.inspect(p,cap=1)
