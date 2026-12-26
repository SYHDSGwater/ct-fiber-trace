import unittest
import numpy as np
from gaps import leaf_support as s


class Volume:
    shape = (16,16,16)
    pixels = np.arange(16**3,dtype=np.uint8).reshape(shape)

    def box(self,a,b):
        return self.pixels[tuple(slice(i,j+1)for i,j in zip(a,b))]


class Support(unittest.TestCase):
    def test_sample(self):
        v = Volume()
        p = np.array([[5.,2.,3.],[7.,9.,12.]])
        r = s.profile(p,p+1,v)
        self.assertEqual(r[0,0],np.mean(v.pixels[4:7,1:4,2:5]))
        self.assertEqual(r[1,-1],np.mean(v.pixels[7:10,9:12,12:15]))
        with self.assertRaises(ValueError):
            s.profile(p,p+4,v)

    def test_flags(self):
        x = np.full((4,5,9),72.)
        x[0,:2,-1] = [23.,30.]
        x[1,2,-1] = 12.
        x[2,1,4] = 40.
        x[3,0,0] = 24.
        x[3,2,[0,-1]] = 48.
        motion = np.arange(20).reshape(4,5)
        r,sites = s.summarize(x,motion)
        self.assertEqual((r["before"],r["after"],r["became_bright"]),(1,3,1))
        self.assertEqual(r["interior_dip"],1)
        self.assertEqual(r["largest_darkening"],2)
        self.assertEqual([v for k,v in sites],[(0,0),(3,0),(3,4),(2,1)])

    def test_empty_flag(self):
        x = np.full((3,4,9),72.)
        r,sites = s.summarize(x,np.zeros((3,4)))
        self.assertEqual(len(sites),1)
        self.assertEqual(r["largest_brightening"],0)
        with self.assertRaises(ValueError):
            s.summarize(x,np.zeros((4,3)))
