"""Measure additive supports on the same samples with known second charts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from fine_strip import write_surface
from shared_area import ARMS, compare, summarize


class Shared(unittest.TestCase):
    def setUp(self):
        home=TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root=Path(home.name)
        y,x=np.indices((5,7))
        self.xyz=np.stack([x*4+10,y*4+10,0*x+10],2).astype(np.float32)
        self.frame=(100,100,100)
        self.spacing=10.

    def make(self,name,columns,height=0):
        data=self.xyz.copy();data[...,2]+=height
        valid=np.zeros(data.shape[:2],bool)
        valid[:,:columns]=True
        p=self.root/name
        write_surface(p,data,valid,[.25,.25])
        return p

    def test_area_algebra(self):
        a=self.make("start",3);b=self.make("offer",7)
        c=self.make("conservative",4);d=self.make("selected",6)
        row=("A",a,b,c,d)
        runs=compare([row],self.frame,self.spacing,8)
        result=summarize(list(runs.values()))
        for arm,cells in zip(ARMS,(16,4,12,8)):
            self.assertEqual(result[arm]["cells"],cells)
            self.assertAlmostEqual(result[arm]["area_cm2"],cells*.000016)
        other=self.make("competitor",7,1)
        t=compare([row,("B",other,other,other,other)],self.frame,self.spacing,8)["A"]
        for key in ARMS:
            self.assertEqual(t[key]["outside_prior_cm2"][1:], [0.,0.,0.])
            self.assertEqual(t[key]["same_split_cm2"],runs["A"][key]["same_split_cm2"])
        with self.assertRaises(ValueError):compare([("X",a,b,d,c)],self.frame,self.spacing,8)
        with self.assertRaises(ValueError):compare([row,row],self.frame,self.spacing,8)

    def test_empty(self):
        a=self.make("start",3)
        z=compare([("a",a,a,a,a)],self.frame,self.spacing,8)
        self.assertEqual(summarize(list(z.values()))["offer"]["cells"],0)
        with self.assertRaises(ValueError):summarize([])
        with self.assertRaises(ValueError):compare([("a",a,a,a,a)],self.frame,0)


if __name__=="__main__":unittest.main()
