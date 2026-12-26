"""Small cases for the post-release matched patch calculation."""
from __future__ import annotations
import unittest
import numpy as np
from graph_centers import centers
from graph_summary import blocks, classify, interval, window


def comparison(n=20):
    tags = np.arange(n,dtype=np.int32)
    height = tags.astype(float)*.1
    weight = np.arange(1,n+1,dtype=float)
    values = np.empty((2,2,2,n),float)
    values[:,0,:,:] = [8.]*n
    values[0,1,:,:] = [5.]*n
    values[1,1,:,:] = [7.]*n
    return weight,tags,height,values


class TestCenters(unittest.TestCase):
    def setUp(self):
        i,j=np.meshgrid([0,1,2],[0,1,2,3],indexing="ij")
        self.grid=np.stack((i,j,np.ones_like(i)),axis=-1).astype(np.float32)
        self.mask=np.ones((2,3),bool)
        self.targets=np.array([[7,-1,6],[5,4,3]],dtype=np.int64)

    def test_boundary(self):
        p,q=centers(self.grid,self.mask,self.targets,1,2)
        self.assertEqual(p.dtype,np.float32)
        np.testing.assert_allclose(p[:,0],[.5,.5,.5,1.5,1.5,1.5])
        np.testing.assert_array_equal(q,[7,-1,6,5,4,3])

    def test_grid_gap(self):
        self.mask[0,1]=False
        self.targets[1,:]=-1
        p,q=centers(self.grid,self.mask,self.targets,0,1)
        np.testing.assert_allclose(p,[[.5,.5,1],[.5,2.5,1]])
        np.testing.assert_array_equal(q,[7,6])

    def test_wrong_target(self):
        with self.assertRaises(ValueError):
            centers(self.grid,self.mask,self.targets,0,1)
        self.targets[1,0]=-3
        with self.assertRaises(ValueError):
            centers(self.grid,self.mask,self.targets,0,2)


class TestSummary(unittest.TestCase):
    def test_height_order_and_ties(self):
        ids=np.array([0,1,3,5,5,3],int)
        height=np.array([3,1,0,2,2,2],float)
        p,g=blocks(ids,height,parts=2)
        np.testing.assert_array_equal(g,[1,0,0,1,1,0])
        np.testing.assert_array_equal(p,[0,1,2,3,3,2])

    def test_common_effect(self):
        x=window(*comparison())
        m=x["metrics"]["center_mean24"]
        np.testing.assert_allclose(m["by_seed_delta"],[-3,-1])
        np.testing.assert_allclose(m["paired_ci95"],[-2,-2])
        self.assertAlmostEqual(m["equal_patch_delta"],-2.)
        self.assertEqual(m["block_changes"]["improved"],10)
        self.assertAlmostEqual(x["metrics"]["center_within6"]["delta"],.5)

    def test_asymmetric_weights(self):
        w,t,z,v=comparison()
        v[:,1]=v[:,0]
        v[:,1,:,0]=6.
        r=window(w,t,z,v)["metrics"]
        self.assertAlmostEqual(r["center_mean24"]["delta"],-2/sum(w))
        self.assertAlmostEqual(r["center_mean24"]["equal_patch_delta"],-2/len(w))
        self.assertNotEqual(r["center_mean24"]["equal_patch_delta"],r["center_mean24"]["delta"])

    def test_transition_boundaries(self):
        w,t,z,v=comparison()
        v[:,0,:,:4]=[6,6,6.01,13]
        v[:,1,:,:4]=[12,13,13,6]
        result=window(w,t,z,v)["metrics"]["center_transitions"]
        self.assertAlmostEqual(result["adverse"]["fraction"],2./w.sum())
        self.assertAlmostEqual(result["reverse"]["fraction"],4./w.sum())
        self.assertEqual(result["reverse"]["counts"],[1,1])

    def test_tail(self):
        w,t,z,v=comparison()
        v[:,0]=400.
        v[:,1]=24.
        out=window(w,t,z,v)["metrics"]["center_mean24"]
        self.assertAlmostEqual(out["delta"],0.)
        self.assertEqual(out["patch_changes"]["unchanged"],20)

    def test_bad_data(self):
        w,t,z,v=comparison()
        v[1,1,0,0]=np.nan
        with self.assertRaises(ValueError):window(w,t,z,v)
        with self.assertRaises(ValueError):interval(np.ones(3),np.zeros(3))
        with self.assertRaises(ValueError):classify([np.nan])

    def test_bootstrap_recomputes_denom(self):
        w=np.arange(1,11).astype(float)
        changes=np.linspace(-2,3,10)
        rng=np.random.default_rng(261227)
        draws=[rng.integers(10,size=10)for _ in range(100)]
        check=[np.average(changes[q],weights=w[q]) for q in draws]
        np.testing.assert_allclose(interval(w*changes,w,draws=100),np.percentile(check,[2.5,97.5]))


if __name__=="__main__":
    unittest.main()
