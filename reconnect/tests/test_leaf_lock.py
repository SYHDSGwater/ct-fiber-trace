from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from gaps import leaf_lock as lock,leaf_fit as fit,radial_signals as signals
from gaps.radial_chart import Cylinder


def example(k=129):
    c = Cylinder(z0=40.,dz=6.,nz=19,na=56,u0=42.,du=.25,nu=25)
    rng = np.random.default_rng(k)
    w = lock.width(c)
    d = np.zeros((c.nz,w),np.float32)
    start = c.na//2+1
    d[1:-1,start:-start] = rng.uniform(-.225,.225,(c.nz-2,w-start*2))
    return lock.Lift(c,d).check()


def observed(c,d,sign=1,bias=31):
    ids = np.arange(np.prod(c.shape),dtype=np.int32)
    theta = (ids//c.nu%c.na)/c.na
    u = c.u0+c.du*(ids%c.nu)
    q = u-theta-d
    bands = (.5+.45*np.cos(2.*np.pi*q)).astype(np.float32)
    window = np.ones(len(ids),np.float32)
    return signals.Signal(ids,window,bands,250*bands,np.zeros_like(window),sign,bias-d,1.,1.)


class LayerConservation(unittest.TestCase):
    def test_boundaries_and_slopes(self):
        x = np.linspace(-.5,.5,129)
        for d in np.linspace(-.225,.225,59):
            y = lock.remap(x,d,True)
            np.testing.assert_array_equal(y[[0,-1]],x[[0,-1]])
            self.assertGreaterEqual((np.diff(y)*128).min(),.4-1.e-12)
            self.assertLessEqual((np.diff(y)*128).max(),1.6+1.e-12)
            np.testing.assert_allclose(lock.remap(y,d),x,atol=1.e-13)
            inside = abs(x)<=.125
            np.testing.assert_allclose(y[inside],x[inside]+d)

    def test_roundtrip_in_physical_units(self):
        lift = example()
        c = lift.chart
        warp = lock.WithinTurn(lift,18.941)
        rng = np.random.default_rng(12447)
        p = rng.uniform([c.z0-1.,-.5,c.u0-.5],[c.z1+1.,.5,c.u1+.5],(17021,3))
        r = p[:,2]*warp.pitch
        angle = 2.*np.pi*p[:,1]
        s = torch.from_numpy(np.column_stack([p[:,0],r*np.sin(angle),r*np.cos(angle)]))
        for dtype,tol in ((torch.float64,1.e-10),(torch.float32,.002)):
            src = s.to(dtype)
            for direction in (False,True):
                dst = warp.apply(src,inverse=direction)
                self.assertTrue(torch.equal(src[:,0],dst[:,0]))
                restored = warp.apply(dst,inverse=not direction)
                self.assertLess(float(torch.max(abs(restored-src))),tol)
                u = torch.linalg.vector_norm(dst[:,1:],dim=1).numpy()/warp.pitch
                zone = abs((p[:,2]-p[:,1])%1.-.5)>1.e-4
                np.testing.assert_array_equal(np.rint(u[zone]-p[zone,1]),
                                              np.rint(p[zone,2]-p[zone,1]))

    def test_exact_atlas_mapping(self):
        v = example()
        c = v.chart
        d = lock.WithinTurn(v,20.)
        angle = np.linspace(0.,c.u1-c.u0,lock.width(c))
        r = (angle+c.u0)*d.pitch
        a = angle*(2.*np.pi)
        z = np.zeros_like(a)+c.z0+7*c.dz
        points = np.column_stack([z,r*np.sin(a),r*np.cos(a)])
        truth = v.move[7].astype(float)
        y = d.apply(torch.from_numpy(points),inverse=True)
        move = np.linalg.norm(y.numpy()[:,1:],axis=1)/d.pitch-r/d.pitch
        np.testing.assert_allclose(move,truth,atol=1.e-10)

    def test_storage(self):
        lift = example()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"shift.npz"
            lift.save(p,dict(seed="test"))
            with self.assertRaises(FileExistsError):
                lift.save(p,{})
            moved,doc = lock.Lift.read(p)
        self.assertEqual(doc,dict(seed="test"))
        np.testing.assert_array_equal(moved.move,lift.move)
        for i in (0,-1,20):
            moved.move[2,i] = .02
            with self.assertRaises(ValueError):
                moved.check()
            moved.move[2,i] = 0.
        moved.move[3,65] = .3
        with self.assertRaises(ValueError):
            moved.check()

    def test_helical_sampling(self):
        c = example().chart
        radius = np.arange(c.nu)*c.du+c.u0
        a = np.broadcast_to(radius,c.shape)
        v = fit.sample_helicoid(a,c)
        np.testing.assert_allclose(v[7],np.arange(lock.width(c))/c.na+c.u0,atol=1.e-6)

    def test_phase_and_image_direction(self):
        c = example().chart
        for name,settings in fit.OPTIONS.items():
            for shift in (-.10,.10):
                result = fit.estimate([observed(c,shift)],c,settings)
                d = result.move[c.nz//2,3*c.na]
                if name=="relative":
                    self.assertAlmostEqual(d,0.,places=6)
                else:
                    self.assertGreater(d*shift,.004)
                    self.assertLess(abs(d-shift),.045)
                self.assertLess(lock.inspect(result)["max_absolute"],.225001)
        with self.assertRaises(ValueError):
            fit.estimate([],c)

    def test_integer_relabeling_and_cancellation(self):
        c = example().chart
        a = observed(c,.166)
        b = replace(a,bias=a.bias-61)
        x = fit.estimate([a],c).move
        np.testing.assert_array_equal(fit.estimate([b],c).move,x)
        balanced = fit.estimate([a,observed(c,-.166)],c)
        np.testing.assert_allclose(balanced.move[:,2*c.na:-2*c.na],0.,atol=.009)
        # Real responses (including no measurement) have no preferred side.
        u = np.linspace(-1.,1.,129).astype(np.complex64)
        np.testing.assert_array_equal(fit.posterior(u,fit.PRIMARY),np.zeros(129))


if __name__=="__main__":
    unittest.main()
