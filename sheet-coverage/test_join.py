"""Check overlap, proximity and numerical sensitivity on small deterministic grids."""
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from gaps.leaf_geometry import Domain,Sheet
from join_windows import stitch,origin
from pair_alerts import changes,write
from physical_check import selection
from roundtrip import describe


def tiny(turn):
    dom=Domain(turn=turn,start_z=50.,step=4.,rows=6,angular=16)
    r,c=np.indices(dom.shape)
    x=turn*16+c
    raw=np.stack([50+4*r,np.zeros_like(r)+50,4*x],-1).astype("f4")
    return Sheet(dom,raw,raw.copy(),np.zeros_like(x,dtype="f4")).check()


class TestStitching(unittest.TestCase):
    def test_all_columns(self):
        parts=list(map(tiny,(10,11,12)))
        whole=stitch(parts)
        self.assertEqual(whole.domain.shape,(6,53))
        self.assertEqual(whole.domain.spiral(0,0),(50.,9.875))
        self.assertEqual(whole.domain.spiral(5,52),(70.,13.125))
        self.assertTrue(np.all(np.diff(whole.after[...,2],axis=1)==4.))
        for i,k in enumerate((10,11,12)):
            np.testing.assert_array_equal(whole.before[:,16*i:16*i+21],tiny(k).before)

    def test_first_last_vertex(self):
        for label in ("before","after","turns"):
            for column in (0,4):
                a,b=tiny(10),tiny(11)
                y=getattr(b,label)
                y[2,column]=np.nextafter(y[2,column],np.float32(10000.))
                with self.subTest(field=label,column=column),self.assertRaisesRegex(ValueError,"seam"):
                    stitch([a,b])

    def test_order_and_extent(self):
        with self.assertRaises(ValueError):stitch([tiny(10)])
        with self.assertRaises(ValueError):stitch([tiny(10),tiny(12)])
        with self.assertRaises(ValueError):stitch([tiny(11),tiny(10)])
        b=tiny(11)
        b.domain=replace(b.domain,start_z=54.)
        with self.assertRaises(ValueError):stitch([tiny(10),b])

    def test_source(self):
        with self.assertRaises(ValueError):origin({"source":"synthetic"})


class TestWarnings(unittest.TestCase):
    @staticmethod
    def screen(n0,n1,add,drop):
        return dict(before=dict(close=n0),after=dict(close=n1),added_close=add,removed_close=drop)

    def test_change(self):
        q=tiny(10)
        q.after[2,19]=q.after[2,2]+np.array([0,2.5,0])
        items=changes(q,self.screen(0,1,1,0))
        self.assertEqual(len(items),1)
        self.assertEqual(items[0]["status"],"new")
        self.assertEqual(items[0]["after"],2.5)
        self.assertEqual(items[0]["before"],68.)
        q.before,q.after=q.after,q.before
        self.assertEqual(changes(q,self.screen(1,0,0,1))[0]["status"],"resolved")
        q.after=q.before.copy()
        self.assertEqual(changes(q,self.screen(1,1,0,0))[0]["status"],"retained")

    def test_empty(self):
        q=tiny(10)
        with TemporaryDirectory() as path:
            target=Path(path)
            rows=write(target,q,self.screen(0,0,0,0))
            self.assertFalse(rows)
            self.assertEqual(len((target/"proximity.csv").read_text().splitlines()),1)
            with self.assertRaises(FileExistsError):write(target,q,self.screen(0,0,0,0))

    def test_count_check(self):
        with self.assertRaises(ArithmeticError):changes(tiny(10),self.screen(0,1,1,0))


class TestResiduals(unittest.TestCase):
    def test_tails(self):
        self.assertEqual(describe(np.array([0.,1.,1.01,3.]))["above_1"],2)
        for seq in ([],[np.nan],[-1.]):
            with self.assertRaises(ValueError):describe(np.array(seq))

    def test_bound(self):
        tags=np.array([0,0,1])
        ok=np.ones(3,bool)
        w=np.array([2.,2.,1.])
        def case(d):
            return np.array([0.,2.,d]),tags,None,None,None,w
        result=selection(case(3.),case(7.),ok)
        self.assertAlmostEqual(result["bound_weighted"],(7+11)/5)
        self.assertAlmostEqual(result["bound_equal_group"],6.)
        self.assertEqual(selection(case(3.),case(7.),~ok),{"n":0})
        # With a fixed pair of points, clipping both distances at 24
        # preserves the triangle-inequality bound.
        random=np.random.default_rng(2601)
        x,y,r,e=random.normal(size=(4,200,3))*14.
        capped=lambda z:np.minimum(np.linalg.norm(z,axis=1),24.)
        delta=lambda p:capped(x-p)-capped(y-p)
        self.assertTrue(np.all(np.abs(delta(r)-delta(r+e))<=2*np.linalg.norm(e,axis=1)+1.e-10))


if __name__=="__main__":
    unittest.main()
