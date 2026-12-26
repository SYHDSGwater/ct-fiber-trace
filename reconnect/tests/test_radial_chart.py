from __future__ import annotations
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from gaps.radial_chart import Cylinder,Correction,Radial,Shifted,bound
from delivery import ox_plan,ox_model


class RadialChart(unittest.TestCase):
    def chart(self,nu=13):
        c = Cylinder(z0=200.,dz=7.,nz=8,na=19,u0=32.,du=.25,nu=nu)
        rng = np.random.default_rng(73765)
        a = rng.normal(size=c.shape)
        a[0] = a[-1] = 0.
        return Correction(c,bound(a,c.du)).check()

    def test_least_and_greatest_cones(self):
        rng = np.random.default_rng(34)
        for n in (3,4,9,41):
            r = np.arange(n)*.125
            d = abs(r[:,None]-r[None,:])*.74
            cap = np.minimum(d[:,0],d[:,-1])
            x = rng.normal(0,.6,n)
            y = np.clip(x,-cap,cap)
            expected = ((y-d).max(1)+(y+d).min(1))/2
            np.testing.assert_allclose(bound(x,.125,.74),expected,atol=5e-7)

    def test_radial_grid_and_roundtrip(self):
        for n in (3,4,5,9,13,17,73):
            corr = self.chart(n)
            c = corr.chart
            data = c.at(np.arange(np.prod(c.shape)),19.21)
            w = Radial(corr,19.21)
            s = torch.from_numpy(data)
            t = w.apply(s)
            self.assertTrue(torch.equal(s[:,0],t[:,0]))
            old = torch.linalg.vector_norm(s[:,1:],dim=-1)/19.21
            new = torch.linalg.vector_norm(t[:,1:],dim=-1)/19.21
            np.testing.assert_allclose((new-old).numpy(),corr.delta.ravel(),atol=3e-5)
            self.assertGreater(np.diff(new.numpy().reshape(c.shape),axis=-1).min(),.0749)
            np.testing.assert_allclose(w.apply(t,True),s.numpy(),atol=.002)

    def test_arbitrary_rays_and_periodic_seam(self):
        corr = self.chart()
        c = corr.chart
        w = Radial(corr,19.1)
        rng = np.random.default_rng(2026)
        phi = rng.uniform(-2.*np.pi,2.*np.pi,1600)
        u = rng.uniform(c.u0,c.u1,len(phi))
        z = rng.uniform(c.z0,c.z1,len(phi))
        xyz = np.column_stack((z,np.sin(phi)*u*19.1,np.cos(phi)*u*19.1))
        s = torch.from_numpy(xyz)
        a = w.apply(s)
        np.testing.assert_allclose(w.apply(a,True),xyz,atol=2.e-10,rtol=0)
        np.testing.assert_allclose(w.apply(w.apply(s,True)),xyz,atol=2.e-10,rtol=0)
        np.testing.assert_allclose(a[:,1]*s[:,2],a[:,2]*s[:,1],rtol=1.e-12)
        edge = torch.tensor([[225.,1.e-8,642.],[225.,-1.e-8,642.]],dtype=torch.float64)
        self.assertLess(float((w.apply(edge)[0]-w.apply(edge)[1]).abs().max()),1.e-6)

    def test_repeated_identity_and_boundary(self):
        corr = self.chart()
        w = Radial(corr,19.)
        a = torch.tensor([[225.,0.,0.],[182.,0.,651.],[249.,0.,640.],[225.,800.,0.]])
        self.assertTrue(torch.equal(a,w.apply(a)))
        self.assertTrue(torch.equal(a,w.apply(a,True)))
        s = torch.tensor([[227.,620.,25.]],dtype=torch.float64)
        class Scale:
            def __call__(self,x):
                return x*2
            def inv(self,x):
                return x/2
        f = Shifted(Scale(),w)
        np.testing.assert_allclose(f.inv(f(s/2)),s/2,atol=1.e-11)

    def test_cache_and_bad_order(self):
        corr = self.chart()
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/"grid.npz"
            corr.save(p,{"profile":1})
            c,m = Correction.read(p)
            self.assertEqual(m,{"profile":1})
            np.testing.assert_array_equal(c.delta,corr.delta)
            with self.assertRaises(FileExistsError):
                corr.save(p)
        corr.delta[1,2,2] = corr.delta[1,2,1]-corr.chart.du
        with self.assertRaises(ValueError):
            corr.check()
        with self.assertRaises(ValueError):
            bound(np.ones(6),.25,1.)

    def test_ct_plan(self):
        c = Cylinder(2110.,1.,17,24,46.,.25,21)
        class Mapping:
            def inv(self,x):
                return x+torch.tensor([0.,1800.,1800.])
        record = ox_plan.request(c,Mapping(),19.)
        self.assertEqual(record["source"],ox_model.STATE["s1"])
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp)/"in.json"
            digest = ox_plan.write(fp,record)
            cc,origins,h = ox_plan.read(fp)
            self.assertEqual(h,digest)
            self.assertEqual(cc,c)
            self.assertTrue((origins%112==0).all())
            malformed = dict(record,origins=record["origins"]+[record["origins"][0]])
            fp2 = fp.with_name("invalid.json")
            ox_plan.write(fp2,malformed)
            with self.assertRaises(ValueError):
                ox_plan.read(fp2)
        with self.assertRaises(ValueError):
            ox_plan.select(np.zeros((1,3)))

    def test_header_stop(self):
        import pickle
        data = pickle.dumps({"a":6,"numpy_rng_state":15},protocol=2)
        self.assertEqual(pickle.loads(ox_model.header(data)),{"a":6})
        with self.assertRaises(ValueError):
            ox_model.header(b"x")
        with self.assertRaises(ValueError):
            ox_model.header(pickle.dumps({"a":0},protocol=2))


if __name__=="__main__":
    unittest.main()
