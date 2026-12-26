import unittest

import numpy as np
from gaps import leaf_lock,leaf_strain as s
from gaps.radial_chart import Cylinder


class Strain(unittest.TestCase):
    def setUp(self):
        self.c = Cylinder(z0=2.,dz=3.,nz=16,na=32,u0=10.,du=.25,nu=21)
        v = np.zeros((self.c.nz,leaf_lock.width(self.c)),np.float32)
        inner = v[1:-1,17:-17]
        inner[:] = np.random.default_rng(651).uniform(-.225,.225,inner.shape)
        self.field = leaf_lock.Lift(self.c,v).check()

    def test_envelope(self):
        x = self.field.move[5:8,:40]
        t = np.arange(x.shape[1])
        a = x[:,:,None]
        d = np.abs(t[:,None]-t[None,:])*s.RATE
        expected = .5*((a+d).min(1)+(a-d).max(1))
        np.testing.assert_allclose(s.envelope(x,1),expected,atol=1.e-7)
        np.testing.assert_allclose(s.envelope(x.T,0).T,expected,atol=1.e-7)

    def test_minimum_strain(self):
        for d in (-.225,-.10,0.,.09,.225):
            y = np.linspace(-.5,.5,513)
            x = s.transform(y,d,inverse=True)
            self.assertEqual((x[0],x[-1],x[256]),(-.5,.5,d))
            self.assertTrue((np.diff(x)>0.).all())
            np.testing.assert_allclose(s.transform(x,d),y,atol=1.e-8)
            self.assertAlmostEqual(float(np.min(np.diff(x))*512),1.-2.*abs(d))

    def test_bounds(self):
        raw = self.field.move.copy()
        for name in s.PROFILES:
            y = s.reduce_strain(self.field,name)
            q = s.diagnostics(y,name)
            self.assertTrue(q["slope_min"]>0.)
            if name=="smooth":
                self.assertLessEqual(q["slope_max"],1.25)
                self.assertLessEqual(q["largest_angular_change"],.025001)
                self.assertLessEqual(q["largest_axial_change"],.025001)
            if name=="linear":
                np.testing.assert_array_equal(y.move,raw)
        np.testing.assert_array_equal(raw,self.field.move)

    def test_round_trip(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional Torch")
        warp = s.LinearDepth(self.field,19.)
        z = np.arange(201)
        theta = z*.01-1.
        u = z*.03+9.5
        x = torch.as_tensor(np.stack((z*.2,19.*u*np.sin(theta),19.*u*np.cos(theta)),-1))
        y = warp.apply(x)
        np.testing.assert_allclose(warp.apply(y,inverse=True).numpy(),x.numpy(),atol=1.e-8)
        np.testing.assert_array_equal(x[:,0],y[:,0])
        self.assertTrue(torch.any(x!=y))
        def turns(x):
            return (torch.linalg.vector_norm(x[:,1:],dim=1)/19.-torch.atan2(x[:,1],x[:,2])/(2.*np.pi)).round()
        self.assertTrue(torch.equal(turns(x),turns(y)))


if __name__=="__main__":
    unittest.main()
