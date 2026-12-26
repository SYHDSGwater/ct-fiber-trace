from __future__ import annotations

import unittest
import numpy as np

from gaps import sheet_distance,leaf_geometry,leaf_lock,leaf_strain,sheet_precision
from gaps.radial_chart import Cylinder,Shifted
from delivery import ox_precise


class Identity:
    def inv(self,s):
        return s


class Scanner:
    def inv(self,s):
        return s+s.new_tensor([0.,2000.,2000.])


class Precision(unittest.TestCase):
    @staticmethod
    def grid():
        c = Cylinder(z0=1830.,nz=15,na=1024,u0=48.,nu=25)
        x = np.zeros((c.nz,leaf_lock.width(c)),np.float32)
        x[1:-1,c.na:-c.na] = .19
        return leaf_lock.Lift(c,x).check()

    def test_end_to_end(self):
        field = self.grid()
        domain = leaf_geometry.Domain(rows=6)
        pitch = 19.137561798095703
        warp = leaf_lock.WithinTurn(field,pitch)
        mesh = sheet_precision.map_sheet(Shifted(Scanner(),warp),pitch,domain,257)
        alt = leaf_strain.LinearDepth(field,pitch)
        other = sheet_precision.map_sheet(Shifted(Scanner(),alt),pitch,domain,403)
        np.testing.assert_array_equal(mesh.after,other.after)
        np.testing.assert_allclose(mesh.turns,.19,atol=1.e-5)
        original = domain.points(0,domain.rows*domain.columns,pitch)
        np.testing.assert_allclose(mesh.before.reshape(-1,3),original+np.array([0.,2000.,2000.],np.float32),atol=.00025)

    def test_explicit_sample(self):
        grid = sheet_distance.locate(np.full(1536,1850.),50.+np.arange(1536)/1536.)
        field = self.grid()
        pitch = 19.175697326660156
        raw = sheet_precision.vertices(grid,pitch)
        self.assertEqual(raw.dtype,np.float64)
        np.testing.assert_array_equal(raw.astype(np.float32),grid.vertices(pitch))
        a = ox_precise.agreement(grid.vertices(pitch),pitch,field,field)
        b = ox_precise.agreement(raw,pitch,field,field)
        self.assertGreater(a["cast"]["positive"],0)
        self.assertEqual(b["cast"]["positive"],0)
        self.assertLess(b["offset"]["maximum"],1.e-12)
        p = ox_precise.project(Identity(),raw,leaf_lock.WithinTurn(field,pitch))
        i,j = grid.lattice.T
        phase = j/1536.
        a = 2.*np.pi*phase
        r = pitch*(phase+float(np.float32(.19)))
        ideal = np.stack((1850.+4.*i,r*np.sin(a),r*np.cos(a)),axis=-1)
        np.testing.assert_allclose(p,ideal,atol=.0001,rtol=0.)

    def test_rejects(self):
        with self.assertRaises(ValueError):
            sheet_precision.corrected(None,np.ones((2,3),np.float32))
        for pitch in (0.,float("inf")):
            with self.assertRaises(ValueError):
                sheet_precision.spiral([3.],[2.],pitch)
        with self.assertRaises(ValueError):
            ox_precise.describe(np.array([0.,-1.]))
        with self.assertRaises(ValueError):
            sheet_precision.points(leaf_geometry.Domain(),0,-1,2.)

    def test_bounds(self):
        y = ox_precise.describe(np.array([0.,.001,.002]))
        self.assertEqual(y["over_limit"],1)
        self.assertEqual(y["positive"],2)
        self.assertAlmostEqual(y["average"],.001)
