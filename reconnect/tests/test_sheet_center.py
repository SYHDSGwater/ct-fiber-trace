from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gaps import leaf_band,leaf_fit,leaf_lock,radial_signals,sheet_center
from gaps.cell_model import Field
from gaps.radial_chart import Cylinder


class SheetEstimation(unittest.TestCase):
    def setUp(self):
        self.c = Cylinder(z0=8.,dz=4.,nz=20,na=24,u0=3.,nu=21)

    def bands(self,shift):
        i,j,k = np.ogrid[:self.c.nz,:self.c.na,:self.c.nu]
        phase = self.c.u0+k*.25-j/self.c.na-shift
        return np.broadcast_to(.5+.45*np.cos(2.*np.pi*phase),self.c.shape).astype(np.float32)

    def test_direction_and_limits(self):
        for d in (0.,.1,-.1,.28,-.28):
            lift = sheet_center.estimate(self.c,self.bands(d))
            self.assertLessEqual(np.max(abs(lift.move)),.2250001)
            center = lift.move[10,60]
            if d:
                self.assertGreater(d*center,0.)
            else:
                self.assertLess(abs(center),1.e-5)
            np.testing.assert_array_equal(lift.move[[0,-1]],0.)
            np.testing.assert_array_equal(lift.move[:,:13],0.)

    def test_invalid_or_missing(self):
        p = self.bands(.1)
        np.testing.assert_allclose(sheet_center.estimate(self.c,np.full_like(p,.35)).move,0.,atol=2.e-6)
        missing = np.zeros(self.c.shape,bool)
        missing[9,:,6] = True
        p[missing] = np.nan
        a = sheet_center.estimate(self.c,p,~missing)
        self.assertTrue(np.isfinite(a.move).all())
        for bad in (p,p[:1],np.full_like(p,2.),np.zeros(p.shape,np.uint8)):
            with self.assertRaises(ValueError):
                sheet_center.estimate(self.c,bad)
        with self.assertRaises(ValueError):
            sheet_center.estimate(self.c,p,np.zeros_like(missing))

    def test_read_and_reuse(self):
        with tempfile.TemporaryDirectory()as temp:
            src = Path(temp)/"source.npz"
            dst = Path(temp)/"field.npz"
            np.savez(src,chart=json.dumps(asdict(self.c)),band=self.bands(.19))
            report = sheet_center.array(src,dst)
            self.assertGreater(report["moved"],0)
            restored,doc = leaf_lock.Lift.read(dst)
            self.assertEqual(restored.chart,self.c)
            self.assertEqual(doc["channel"],"band")
            with self.assertRaises(FileExistsError):
                sheet_center.array(src,dst)
            a = sheet_center.radial_sample(restored,[self.c.z0+8.,0.],[5.5,5.5])
            np.testing.assert_allclose(a,[restored.move[2,60],0.])
            with self.assertRaises(ValueError):
                sheet_center.radial_sample(restored,float("nan"),4.)

    def test_stream_matches_observation(self):
        rng = np.random.default_rng(2634)
        vol = rng.integers(0,256,size=(49,)*3,dtype=np.uint8)
        tile = Field(np.zeros(vol.shape,np.float16),vol,vol.copy())
        original = np.array([10,10,10])
        sites = rng.uniform(24.,168.,size=(np.prod(self.c.shape),3)).astype(np.float32)
        sites = (original+sites).astype(np.float32)
        support = radial_signals.Support(self.c,sites)
        old = support.crop(original,tile)
        new = leaf_band.sample(sites,support.tree,original,vol)
        for key in ("index","window","band"):
            np.testing.assert_array_equal(getattr(old,key),getattr(new,key))
        a = leaf_fit.estimate([old],self.c,leaf_fit.OPTIONS["band"])
        b = leaf_band.estimate(self.c,sites,[(original,vol)])
        np.testing.assert_array_equal(a.move,b.move)
        with self.assertRaises(ValueError):
            leaf_band.estimate(self.c,sites,[(original,vol)]*2)
        with self.assertRaises(ValueError):
            leaf_band.sample(sites,support.tree,original,vol[:-1])

    def test_synthetic(self):
        grid,field,metrics = sheet_center.example()
        field.check()
        self.assertLess(metrics["adjusted"],.5*metrics["baseline"])
        self.assertGreater(metrics["fraction_improved"],.8)
        self.assertEqual(metrics["vertices"],grid.before.shape[0]*grid.before.shape[1])
        # No measurement in the middle of the deliberate missing sector.
        probe = sheet_center.radial_sample(field,348.,10.45)
        self.assertAlmostEqual(float(probe),0.,places=5)
