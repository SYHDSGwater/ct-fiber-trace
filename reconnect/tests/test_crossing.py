"""A second geometric test uses feasibility of two sets of barycentric weights."""
import unittest
import numpy as np
from scipy.optimize import linprog
from gaps.crossing import compare,intersections


def feasible(a,b):
    rhs = [0.,0.,0.,1.,1.]
    matrix = np.vstack([np.column_stack([a.T,-b.T]),[1.,1.,1.,0.,0.,0.],[0.,0.,0.,1.,1.,1.]])
    status = linprog(np.zeros(6),A_eq=matrix,b_eq=rhs,method="highs").status
    if status not in (0,2):
        raise ValueError("Ambiguous linear program")
    return status==0


def pairs(a,b,compiled=True):
    tri = np.arange(6).reshape(2,3)
    return intersections(np.vstack([a,b]),tri,compiled=compiled)[0]


class Intersections(unittest.TestCase):
    def test_known_planes(self):
        a = np.array([[0.,0.,0.],[0.,2.,0.],[0.,0.,2.]])
        for b,hit in ((a+np.array([0.,.25,.25]),True),
                      (a+np.array([0.,1.5,1.5]),False),
                      (a+np.array([.1,0.,0.]),False),
                      (a+np.array([0.,2.,0.]),True),
                      (np.array([[1.,.2,.2],[-1.,.2,.2],[0.,.2,-2.]]),True)):
            for use in (False,True):
                self.assertEqual(bool(pairs(a,b,use)),hit)
                self.assertEqual(bool(pairs(b[::-1],a,use)),hit)

    def test_against_convex_feasibility(self):
        rng = np.random.default_rng(18842)
        for i in range(90):
            a,b = rng.uniform(-1.,1.,(2,3,3))
            if i%3==0:
                a[:,0] = 0.
                b[:,0] = 0.
            self.assertEqual(bool(pairs(a,b)),feasible(a,b))
            self.assertEqual(pairs(a,b),pairs(a,b,False))

    def test_new_vs_existing(self):
        i,j = np.indices((2,7))
        v = (j<2)|(j>=5)
        a = np.stack([2.*(j>=5),i*2.,(j%5)*2.],axis=2)
        b = a.copy()
        b[:,5:,0] = np.array([-1.,1.])
        bad,d = compare(a,b,v,2.)
        self.assertTrue(bad.any())
        self.assertGreater(d["new_cross"],0)
        self.assertEqual(d["cross_before"],0)
        self.assertEqual(compare(b,b,v,2.)[1]["new_cross"],0)
        self.assertFalse(compare(b,a,v,2.)[0].any())
        self.assertTrue(compare(a,a,v,2.)[1]["cross_before"]==0)
        # Distinct in float64, touching as native tifxyz float32.
        big = a+32768.
        near = big.copy()
        near[:,5:,0] = 32768.+.0003
        self.assertGreater(compare(big,near,v,2.)[1]["new_cross"],0)

    def test_vectorized_fallback(self):
        rng = np.random.default_rng(791)
        tri = np.arange(300).reshape(-1,3)
        p = rng.random((300,3))
        self.assertEqual(intersections(p,tri),intersections(p,tri,compiled=False))
        p[:3] = 1.
        self.assertIn(0,intersections(p,tri)[1])
