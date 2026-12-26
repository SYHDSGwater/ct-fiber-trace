"""Boundaries of an exported paper window, in working voxels."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from gaps.radial_chart import Cylinder
import far_window
import pair_window as use


class Selection(unittest.TestCase):
    def test_original(self):
        c=Cylinder()
        d=use.select(c,50,1850,4450)
        self.assertEqual(d.shape,(651,1921))
        self.assertEqual(d.spiral(0,0),(1850.,49.875))
        self.assertEqual(d.spiral(650,1920),(4450.,51.125))

    def test_far(self):
        self.assertEqual(use.select(far_window.FAR,50,5350,7350),far_window.PREVIEW)
        self.assertEqual(use.select(far_window.FAR,13,5148,5276).shape,(33,1921))

    def test_reject_outside(self):
        for args in [(42,1900,2156),(59,1900,2156),(50,1649,1853),
                     (50,4480,4820),(50,1960,1956),(50,1960,2000),
                     (50,1900,2155),(50,1900.5,2156),(False,1900,2156)]:
            with self.subTest(args=args),self.assertRaises(ValueError):
                use.select(Cylinder(),*args)

    def test_bad_inventory(self):
        with patch.object(use.ox_plan,"read",return_value=(Cylinder(),None,"changed")):
            with self.assertRaises(ValueError):use.region_of(Path("plan"))

    def test_contacts_preflight(self):
        from gaps import crossing
        with tempfile.TemporaryDirectory()as s:
            home=Path(s)
            out=home/"fresh"
            with patch.object(use,"region_of",return_value=(Cylinder(),"full","test")), \
                    patch.object(crossing,"COMPILED",False):
                with self.assertRaisesRegex(RuntimeError,"Numba"):
                    use.export(home,home,home,out,turn=50,start=1850,stop=4450,contacts=True)
            self.assertFalse(out.exists())

    def test_not_nested(self):
        with tempfile.TemporaryDirectory()as s:
            home=Path(s)
            with self.assertRaises(ValueError):
                use.export(home,home,home,home/"output",turn=50,start=1850,stop=4450,ct=home)
            with self.assertRaises(ValueError):
                use.export(home,home,home,home/"output",turn=50,start=1850,stop=4450,fetch=True)
            with self.assertRaises(FileExistsError):
                use.export(home,home,home,home,turn=50,start=1850,stop=4450)


if __name__=="__main__":
    unittest.main()
