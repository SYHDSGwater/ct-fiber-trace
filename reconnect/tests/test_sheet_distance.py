from __future__ import annotations
import unittest
import numpy as np

from gaps import sheet_distance as d
from delivery import ox_metric


class Facets(unittest.TestCase):
    def test_distance(self):
        q = np.array([[0.,.25,.25],[4.,.25,.25],[4.,2.,2.],[4.,1.,-1.]])
        a,b,c = (np.broadcast_to(v,q.shape) for v in ([0.,0.,0.],[0.,1.,0.],[0.,0.,1.]))
        np.testing.assert_allclose(d.triangle_sq(q,a,b,c),[0.,16.,20.5,17.])
        np.testing.assert_allclose(d.triangle_sq(q,c,b,a),[0.,16.,20.5,17.])
        np.testing.assert_allclose(d.triangle_sq(q,a,a,a),d.dot(q,q))

    def test_diagonal_and_barycentric(self):
        f = np.array([0.,.3,.8,.25])
        g = np.array([0.,.6,.1,.25])
        x = d.locate(f,2.+g/64,start=0.,step=1.,angular=64)
        self.assertEqual(len(x.lattice),4)
        i,j = x.lattice.T
        v = np.column_stack([i,j-128,i*(j-128)]).astype(float)
        expected = np.column_stack([f,g,np.minimum(f,g)])
        sites,a,b = x.measure(v,expected)
        np.testing.assert_allclose(sites,expected,atol=1.e-10)
        np.testing.assert_allclose(a,0.,atol=1.e-10)
        np.testing.assert_allclose(b,0.,atol=1.e-10)

    def test_unwrapping(self):
        loc = d.locate(np.array([4.,8.]),np.array([49.99999,50.00001]))
        points = loc.vertices(19.)
        np.testing.assert_allclose(np.linalg.norm(points[:,1:],axis=1),
                                   loc.lattice[:,1]*19./1536,atol=.0001)
        self.assertLess(np.max(abs(points[:,1])),4.)

    def test_clusters(self):
        a = np.arange(5,56,dtype=float)
        x = np.column_stack([a,*[a*float(i)for i in range(6)]])
        r = list(ox_metric.resample(x))
        self.assertEqual(len(r),6)
        for i,row in enumerate(r):
            self.assertEqual(row["lo"],i)
            self.assertEqual(row["hi"],i)

    def test_no_chain_connectors(self):
        x = np.arange(6,dtype=float)
        edges = np.array([1.,0.,2.,3.,4.,0.])
        values,table = ox_metric.summary(x,.9*x,x,edges,edges,np.array([2,4]))
        np.testing.assert_array_equal(table[:,0],[2,4])
        self.assertEqual(values["step_mean"],2.5)
        with self.assertRaises(ValueError):
            ox_metric.summary(x,.9*x,x,x,x,np.array([2,4]))

if __name__=="__main__":
    unittest.main()
