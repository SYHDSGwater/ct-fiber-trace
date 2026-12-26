"""Small fixed cases. No network, CT, weights or GPU are needed."""
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

import numpy as np

import far_window as far
import window_measure as trial
import window_report as report
from gaps.radial_chart import Cylinder


class TestPlanning(unittest.TestCase):
    def test_grid(self):
        c = far.FAR
        self.assertEqual(c.shape,(409,1024,209))
        self.assertEqual(c.z0,5148.)
        self.assertEqual(c.z1,7596.)
        self.assertEqual(c.u0,12.)
        self.assertEqual(c.u1,64.)
        self.assertEqual(c.dz,6.)
        self.assertEqual(c.du,.25)
        self.assertEqual(int(np.prod(c.shape)),87532544)
        self.assertEqual(far.PREVIEW.shape,(501,1921))

    def test_bad_plan(self):
        points=np.zeros((8941,3),int)
        with patch.object(far.ox_plan,"read",return_value=(far.FAR,points,"different")):
            with self.assertRaises(ValueError):far.checked(None)
        with patch.object(far.ox_plan,"read",return_value=(Cylinder(),points,far.PLAN)):
            with self.assertRaises(ValueError):far.checked(None)
        with patch.object(far.ox_plan,"read",return_value=(far.FAR,points[:-1],far.PLAN)):
            with self.assertRaises(ValueError):far.checked(None)

    def test_original_region_not_far(self):
        with patch.object(far.ox_plan,"read",return_value=(far.FAR,None,far.PLAN)):
            with self.assertRaises(ValueError):
                trial.check_inputs(None,None,"near","s1")
        with self.assertRaises(ValueError):
            trial.check_inputs(None,None,"other","s1")

    def test_boundary_membership(self):
        c=far.FAR
        z=np.array([5148.,5149.,7596.,5150.,5150.,7000.,7000.])
        u=np.array([13.,13.,13.,12.,64.,63.9,64.1])
        np.testing.assert_array_equal(trial.in_chart(c,z,u),[0,1,0,0,0,1,0])

    def test_protect_existing(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"test.npz"
            trial.write_npz(f,x=np.array([1]))
            with self.assertRaises(FileExistsError):trial.write_npz(f,x=np.array([2]))
            with np.load(f)as archive:self.assertEqual(archive["x"].item(),1)


class TestProjection(unittest.TestCase):
    class Identity:
        def __init__(self,bias):
            self.bias=bias

        def inv(self,x):
            return x + self.bias

    @patch("builtins.print")
    def test_numerics(self,quiet):
        grid=Cylinder(z0=0.,nz=3,u0=2.,nu=13,na=16)
        n=far.crosscheck(grid,2.,self.Identity(.0),self.Identity(.01),device="cpu",step=3)
        self.assertEqual(n["count"],3*16*13//3)
        self.assertAlmostEqual(n["maximum"],.01*np.sqrt(3),places=5)
        for value in (.05,np.nan):
            with self.assertRaises(ArithmeticError):
                far.crosscheck(grid,2.,self.Identity(0.),self.Identity(value),device="cpu")


class TestFibers(unittest.TestCase):
    def example(self):
        keys=np.r_[np.arange(22),np.zeros(45,dtype=int)]
        parts=[]
        for seed in range(2):
            n=len(keys)
            d=np.ones((2,2,2,n))*5.
            d[1,:,0,keys==0]=1.+seed
            d[1,:,1,keys==1]=2.
            visible=np.ones((2,n),bool)
            visible[0]=keys<4-seed
            visible[1]=keys==seed
            parts.append(dict(tag=keys,distance=d,support=visible))
        return report.fibers(parts)

    def test_equal_fiber_weight(self):
        ex=self.example()
        m=ex["reference"]["all"]["metrics"]["mean24"]
        self.assertAlmostEqual(m["initial"],5.)
        self.assertAlmostEqual(m["delta"],-3.5/22)
        np.testing.assert_allclose(m["by_seed_delta"],[-4./22,-3./22])
        self.assertAlmostEqual(m["per_marker"][1],5.-3.5*46/67)
        self.assertEqual(m["fiber_changes"]["improved"],1)
        self.assertAlmostEqual(ex["nearest"]["all"]["metrics"]["mean24"]["delta"],-3./22)

    def test_common_subset(self):
        ex=self.example()
        self.assertEqual(ex["reference"]["inside"]["fibers"],3)
        self.assertEqual(ex["reference"]["inside"]["n"],48)
        self.assertEqual(ex["nearest"]["inside"]["n"],0)

    def test_incomplete_all(self):
        n=40
        with self.assertRaises(ValueError):
            report.marker_subset(np.ones((2,2,n,6)),np.zeros(n),np.ones(n,bool),all_fibers=True)


class TestDecision(unittest.TestCase):
    def setUp(self):
        self.change=dict(by_seed_delta=[-.2,-.1],paired_ci95=[-.3,-.01])
        self.area=dict(coverage=.999,inside=dict(centers=50000,patches=50,metrics={
            "center_mean24":self.change,"center_transitions":{
                "adverse":dict(fraction=.001),"reverse":dict(fraction=.002)}}))
        self.marker=dict(reference=dict(all=dict(metrics=dict(mean24=self.change))))
        self.scores={k:report.pool([[.1,.1],[.25,.25]])for k in ("f025","f05","jumps_per_1k")}
        self.scores["geometry"]=[dict(vertices_moved=0,max_abs_change=0.)]*2

    def trial(self):
        return report.verdict(self.area,self.marker,self.scores,"far")

    def test_thresholds(self):
        self.assertTrue(all(self.trial().values()))
        self.area["inside"]["centers"]=49999
        self.assertFalse(self.trial()["patches_corroborate"])
        self.area["inside"].update(centers=55000,patches=49)
        self.assertFalse(self.trial()["patches_adequate"])

    def test_transition(self):
        self.area["inside"]["metrics"]["center_transitions"]["adverse"]["fraction"]=.003
        self.assertFalse(self.trial()["patches_corroborate"])
        self.assertTrue(self.trial()["held_fiber_reduction"])

    def test_seed_and_interval(self):
        self.change["by_seed_delta"][1]=0.
        self.assertFalse(self.trial()["patches_corroborate"])
        self.change["by_seed_delta"][1]=-.1
        self.change["paired_ci95"][1]=0.
        self.assertFalse(self.trial()["held_fiber_reduction"])

    def test_lines(self):
        self.assertTrue(self.trial()["manual_lines_unchanged"])
        self.scores["geometry"][0]["vertices_moved"]=1
        self.assertFalse(self.trial()["manual_lines_unchanged"])


if __name__=="__main__":
    unittest.main()
