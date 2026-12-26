"""Synthetic checks for the mesh resolution diagnostic."""
import unittest
import numpy as np
from gaps.leaf_geometry import Sheet,Domain
from gaps import leaf_lock
from gaps.radial_chart import Cylinder
import face_change as flags
import check_sampling as finer


class FaceTests(unittest.TestCase):
    def test_indices(self):
        self.assertEqual(flags.face_position(0,(3,4)),(0,0,0))
        self.assertEqual(flags.face_position(5,(3,4)),(0,1,2))
        self.assertEqual(flags.face_position(6,(3,4)),(1,0,0))
        self.assertEqual(flags.face_position(11,(3,4)),(1,1,2))
        with self.assertRaises(IndexError):flags.face_position(12,(3,4))

    def test_direction(self):
        a,b=np.indices((4,5))
        initial=np.stack([a,b,0.*a],-1)
        same=np.stack([2*a,3*b,1.+a],-1)
        quarter=np.stack([a,0.*b,b],-1)
        self.assertTrue((flags.cosine(initial,same)>0.).all())
        np.testing.assert_allclose(flags.cosine(initial,initial),1.)
        np.testing.assert_allclose(flags.cosine(initial,initial[:,::-1]),-1.)
        np.testing.assert_allclose(flags.cosine(initial,quarter),0.)
        with self.assertRaises(ArithmeticError):
            flags.cosine(initial,np.zeros_like(initial))

    def test_group(self):
        dom=Domain(rows=5,angular=16)
        i,j=np.indices(dom.shape)
        a=np.stack([4*i,4*j,10+i*0],axis=-1).astype(np.float32)
        sheet=Sheet(dom,a,a[:,::-1].copy(),np.zeros(dom.shape,np.float32))
        v=flags.locate(sheet)
        self.assertEqual(v["opposed"],4*20*2)
        self.assertEqual(len(v["groups"]),1)
        self.assertEqual(v["groups"][0]["box"],[0,0,4,20])
        self.assertEqual(v["inherited"],0)
        self.assertEqual(v["new"],0)
        self.assertEqual(v["max_angle"],180.)
        sheet.after=a.copy()
        self.assertEqual(flags.locate(sheet)["groups"],[])

    def test_combine(self):
        lst=[(6,6,10,10),(0,0,3,3),(2,2,7,7),(12,12,13,13)]
        self.assertEqual(finer.combine(lst),[(0,0,10,10),(12,12,13,13)])
        self.assertEqual(finer.boxes([dict(box=[0,0,1,1]),dict(box=[8,9,10,10])],(11,13)),[(0,0,10,12)])
        with self.assertRaises(ValueError):
            finer.boxes([dict(box=[0,0,15,12])],(10,20))

    def test_refined_original_vertices(self):
        class Identity:
            def inv(self,v):return v
        dom=Domain(turn=4,rows=5,angular=16)
        chart=Cylinder(z0=0.,dz=4.,nz=8,na=16,u0=1.,nu=33)
        lift=leaf_lock.Lift(chart,np.zeros((8,leaf_lock.width(chart)),np.float32)).check()
        w=leaf_lock.WithinTurn(lift,20.)
        box=(0,0,4,8)
        a,b=finer.project(dom,box,1,20.,Identity(),w)
        np.testing.assert_array_equal(a,b)
        for factor in (2,4,8):
            x,y=finer.project(dom,box,factor,20.,Identity(),w)
            np.testing.assert_array_equal(x[::factor,::factor],a)
            np.testing.assert_array_equal(y[::factor,::factor],b)
        self.assertEqual(finer.total([]),{"windows":0})


if __name__=="__main__":
    unittest.main()
