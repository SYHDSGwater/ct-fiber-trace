"""A stored coordinate unit must be applied to positions and spacing alike."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from gaps.tifxyz import load,store


class Directory(unittest.TestCase):
    def test_two_levels_and_mask(self):
        import tifffile
        i,j = np.indices((49,51))
        p = np.stack((206.25+i*.1,101.+5*i,162.+5*j),axis=-1)
        v = ((i+j)%21!=0)
        with TemporaryDirectory() as temp:
            out = Path(temp)/"new-surface"
            meta = store(out,p,v,5.,level=2,volume="example",name="test")
            self.assertEqual(meta["scale"],[.05,.05])
            self.assertEqual(meta["ct_fiber_trace"]["status"],"unreviewed")
            q = load(out,level=2)
            self.assertEqual(q.spacing,5.)
            np.testing.assert_allclose(q.points[v],p[v],atol=1.e-5)
            np.testing.assert_array_equal(q.valid,v)
            np.testing.assert_array_equal(tifffile.imread(out/"x.tif")[~v],-1.)
            np.testing.assert_allclose(tifffile.imread(out/"x.tif")[v],p[v,2]*4.)
            np.testing.assert_array_equal(tifffile.imread(out/"mask.tif"),255*v)
            with self.assertRaises(FileExistsError):
                store(out,p,v,5.,level=2)

    def test_invalid(self):
        p = np.ones((4,5,3))
        with TemporaryDirectory() as temp:
            f = Path(temp)/"invalid"
            with self.assertRaises(ValueError):
                store(f,p,np.zeros((4,5),bool),5.)
            with self.assertRaises(ValueError):
                store(f,-p,np.ones((4,5),bool),5.)
            with self.assertRaises(ValueError):
                store(f,p,np.ones((4,5),bool),5.,level=-2)
            self.assertFalse(f.exists())
