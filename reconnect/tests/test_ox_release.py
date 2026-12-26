from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from delivery import ox_compare,ox_fibers,ox_inspect
from delivery import ox_spatial,ox_workflow,ox_wc
from gaps import leaf_geometry


class Workflow(unittest.TestCase):
    def test_scope(self):
        full,a = ox_workflow.geometry("full")
        strip,b = ox_workflow.geometry("strip")
        self.assertEqual(a.columns,b.columns)
        self.assertAlmostEqual(b.start_z+.5*(b.rows-1)*b.step,
                               a.start_z+.5*(a.rows-1)*a.step)
        self.assertEqual((strip.z0-full.z0)%(4*full.dz),0.)
        self.assertEqual((strip.u0-full.u0)%(4*full.du),0.)
        self.assertEqual(ox_wc.PLAN,ox_workflow.PLANS["full"])
        self.assertEqual(ox_workflow.config(channel="intensity")["device"],"cpu")
        with self.assertRaises(ValueError):
            ox_workflow.geometry("unregistered")
        with self.assertRaises(ValueError):
            ox_workflow.config(seed="unknown")

    def test_new_directories(self):
        with tempfile.TemporaryDirectory()as temp:
            p = Path(temp)
            with self.assertRaises(FileExistsError):
                ox_workflow.check_paths(p,p/"cache")
            with self.assertRaises(ValueError):
                ox_workflow.check_paths(p/"cache/actual",p/"cache")
            with self.assertRaises(ValueError):
                ox_workflow.check_paths(p/"actual",p/"actual/cache")
            self.assertEqual(ox_workflow.check_paths(p/"result",p/"cache")[0].name,"result")

    def test_distances(self):
        n = np.array([2,3])
        z = np.array([0.,1.,100.,99.,98.])
        truth = np.column_stack([z,z*0.,z*0.])
        y = np.tile(truth,(2,1))
        result = ox_compare.correspondence((y,y[:,0],y[:,0]),truth,n,y)
        np.testing.assert_array_equal(result["edge"],[1,0,1,1,0]*2)
        np.testing.assert_array_equal(result["error"],0.)
        delta,counts = ox_spatial.changes(np.array([0.,5.,13.,2.,1.]),np.array([0.,17.,6.,2.,1.]),
                                         np.zeros(5),np.arange(10,15),n)
        self.assertEqual(counts["nearest_to_far"],1)
        self.assertEqual(counts["far_to_nearest"],1)
        np.testing.assert_array_equal(delta,[12.,-7.])

    def test_group_independence(self):
        n = np.arange(100,151)
        q = -n.astype(float)
        q[-1] = 10*n[-1]
        v = ox_spatial.groups(q,n)
        self.assertEqual(v["improved"],50)
        self.assertEqual(v["blocks_improved"],9)
        self.assertEqual(v["worst_line"],10.)
        with self.assertRaises(ValueError):
            ox_spatial.groups(q[:50],n[:50])

    def test_fiber_counts(self):
        tag = np.repeat(np.arange(22),np.arange(1,23))
        q = 1.+tag.astype(float)
        scores = ox_fibers.features(q,.5*q)
        means = ox_fibers.averages(scores,tag)
        self.assertAlmostEqual(means[:,0].mean(),11.5)
        self.assertGreater(scores[:,0].mean(),means[:,0].mean())
        paired = ox_fibers.paired(np.stack([np.ones_like(means),3.*np.ones_like(means)]))
        np.testing.assert_allclose(paired,2.)
        with self.assertRaises(ValueError):
            ox_fibers.averages(scores[:15],tag[:15])

    def test_export(self):
        with tempfile.TemporaryDirectory() as t:
            sheet = leaf_geometry.Phantom().surface()
            out = Path(t)/"written"
            ox_workflow.output_surfaces(out,sheet,"s1","band","strip")
            self.assertEqual(len(list(out.iterdir())),2)
            with self.assertRaises(FileExistsError):
                ox_workflow.output_surfaces(out,sheet,"s1","band","strip")

    def test_early_reject(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t)/"record.json"
            src.write_text(json.dumps(dict(settings=dict(scope="strip"))))
            with self.assertRaises(ValueError):
                ox_compare.read_field(Path(t),None,"s1")

    def test_reuse_offline(self):
        from delivery import ox_cells
        opts = ox_workflow.config(scope="strip",seed="s2")
        with tempfile.TemporaryDirectory()as t:
            p = Path(t)
            self.assertFalse(ox_workflow.cached_bank(p,opts))
            f = p/"tiles/strip/v2-cuda/complete.json"
            f.parent.mkdir(parents=True)
            z = ox_cells.settings(ox_workflow.PLANS["strip"],"v2","cuda")
            rec = dict(run=z,tiles={"toy":"sample"},outputs={ox_cells.name(i):"0"*64 for i in range(773)})
            f.write_text(json.dumps(rec))
            self.assertTrue(ox_workflow.cached_bank(p,opts))
            self.assertFalse(ox_workflow.cached_bank(p,ox_workflow.config(channel="intensity")))
            rec["run"]["plan"]="mismatched"
            f.write_text(json.dumps(rec))
            with self.assertRaises(ValueError):
                ox_workflow.cached_bank(p,opts)

    def test_inspection(self):
        class Reader(leaf_geometry.Phantom):
            def box(self,lo,hi):
                return np.full(tuple(hi-lo+1),66,dtype=np.uint8)
        a = Reader()
        s = a.surface()
        vals = np.full(s.domain.shape+(9,),76.)
        vals[0,0,-1] = 0.
        vals[-1,-1,0] = 2.
        html,info = ox_inspect.page(s,a,vals,"angle <test>")
        self.assertEqual(info["became_dark"],1)
        self.assertIn("angle &lt;test&gt;",html)
        self.assertEqual(html.count("<article"),3)
        self.assertNotIn("%%",html)
        self.assertIn("data:image/png",html)
        self.assertNotIn("<script",html)
