from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from gaps.leaf_geometry import Domain,Sheet
import continue_strip as step
import try_join as demo


class ContinuationTests(unittest.TestCase):
    def test_wrong_run(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            for scope,mode in [("full","band"),("strip","intensity")]:
                info=dict(settings=dict(scope=scope,channel=mode,seed="s1"))
                with tempfile.TemporaryDirectory(dir=root) as trial:
                    output=Path(trial)
                    with (output/"record.json").open("x")as f:json.dump(info,f)
                    with self.assertRaises(ValueError):step.inputs(output,root)

    def test_existing_paths(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            with self.assertRaises(FileExistsError):
                step.run(root,root,root)
            for a,b in [("first","cache"),("cache","first")]:
                with self.assertRaises(ValueError):
                    step.run(root/a,root/b,root/"cache"/"inside")

    def test_comparison(self):
        d=Domain(turn=4,rows=4,angular=16)
        x=np.ones((*d.shape,3),np.float32)
        a=Sheet(d,x,x,np.zeros(d.shape,np.float32))
        b=Sheet(d,x.copy(),x.copy(),a.turns.copy())
        b.after[0,0,1]=1.125
        with patch.object(Sheet,"load",side_effect=[(a,{}),(b,{})]):
            out=step.comparison(None,None)
        self.assertEqual(out["before"]["changed"],0)
        self.assertEqual(out["after"]["changed"],1)
        self.assertEqual(out["after"]["maximum"],.125)
        with patch.object(Sheet,"load",side_effect=[(a,{}),(b,{"method":"another"})]):
            with self.assertRaises(ValueError):step.comparison(None,None)

    def test_synthetic_pieces(self):
        pair,roll,info=demo.example()
        self.assertTrue(info["identical_to_direct"])
        self.assertEqual(pair.domain.count,3)
        self.assertEqual(info["vertices"],166025)
        self.assertEqual(info["overlap_per_seam"],12905)
        self.assertLess(info["adjusted"],.61)
        self.assertGreater(info["initial"],2.49)


if __name__=="__main__":
    unittest.main()
