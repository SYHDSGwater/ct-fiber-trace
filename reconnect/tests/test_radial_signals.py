from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from delivery import ox_observe
from gaps import radial_demo as demo,radial_signals as sig,radial_solver as rs
from gaps.radial_chart import Cylinder


class Signals(unittest.TestCase):
    def test_overlap(self):
        u = np.linspace(40,72,121)
        np.testing.assert_allclose(sig.taper(u)+sig.taper(u-112.),1.,atol=1.e-15)
        np.testing.assert_array_equal(sig.taper(np.array([0.,39.,72.,77.])),[1,1,0,0])

    def test_lift_at_angle_zero_and_free_phase(self):
        c = Cylinder(nz=4,na=256,nu=19)
        ii = np.arange(4*256*19)
        jj = (ii//19)%256
        idx = ii[(jj<=3)|(jj>=252)]
        t = (idx//19)%256
        known = 42.+.25*(idx%19)-(t-256*(t>=252))/256
        width = np.ones_like(known)
        out,q = sig.profile(c,idx,width)
        self.assertGreater(q,.99)
        np.testing.assert_allclose(known,out)
        for sign in (-1,1):
            x = sig.align(c,idx,width,sign*(known-31.25),width,width)
            self.assertEqual(x.sign,sign)
            self.assertAlmostEqual(x.bias,-31.25)
            self.assertAlmostEqual(x.quality,1.)
            np.testing.assert_allclose(x.error,0.,atol=1.e-6)

    def test_robust_center(self):
        y = np.r_[np.tile(7.,100),900.]
        self.assertLess(abs(sig.center(y,np.ones_like(y))-7.),.01)
        with self.assertRaises(ValueError):
            sig.center(y,-np.ones_like(y))

    def test_refuse_constant_and_duplicated_sites(self):
        c = Cylinder(nz=3,na=8,nu=31)
        i = np.arange(31,dtype=np.int32)
        b = np.ones_like(i)
        v = sig.align(c,i,b,b,b,b)
        self.assertEqual(v.quality,0.)
        with self.assertRaises(ValueError):
            rs.solve([v],c)
        i[1]=0
        with self.assertRaises(ValueError):
            sig.align(c,i,b,b,b,b)

    def test_known_wave(self):
        c,target,rows = demo.observations(key=326)
        ans = rs.solve(rows,c)
        self.assertLess(np.mean(abs(ans.delta-target)),.58*np.mean(abs(target)))
        self.assertLess(np.max(abs(ans.delta-target)),.2)
        self.assertGreater(min(sum(s.sign==1 for s in rows),sum(s.sign==-1 for s in rows)),5)
        stats = rs.summarize(ans)
        self.assertGreaterEqual(stats["slope_min"],.299999)
        self.assertLessEqual(stats["slope_max"],1.70001)
        reverse = [replace(s,sign=-s.sign,bias=s.bias+32.) for s in rows]
        np.testing.assert_array_equal(ans.delta,rs.solve(reverse,c).delta)
        self.assertTrue(np.isfinite(rs.solve(rows,c,rs.Profile(weighting="bright")).delta).all())

    def test_private_cache(self):
        c = Cylinder(z0=834.,nz=7,na=48,u0=6.,nu=17)
        v = c.at(np.arange(np.prod(c.shape)),demo.PITCH)
        v[:,1:] += demo.AXIS
        origin = np.rint((v[len(v)//2]-96.)/112.).astype(int)*112
        field = demo.simulate(c,origin,1,12.)
        obs = sig.Support(c,v).crop(origin,field)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"in"
            records = [(origin,field),(origin+np.full(3,1200),field)]
            record = ox_observe.collect(c,v,records,path,{"trial":1})
            self.assertEqual(record["boxes"],2)
            self.assertEqual(record["measured"],1)
            c2,items,h = ox_observe.read(path)
            self.assertEqual(c,c2)
            self.assertEqual(h,{"trial":1})
            for item in ("window","error","band","gray","index"):
                np.testing.assert_array_equal(getattr(obs,item),getattr(items[0],item))
            del items  # release the mapped file before Windows closes the temporary directory
            with self.assertRaises(FileExistsError):
                ox_observe.collect(c,v,records,path,{})
            with self.assertRaises(ValueError):
                rs.solve(iter([obs]),c)


if __name__=="__main__":
    unittest.main()
