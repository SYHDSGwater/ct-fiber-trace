from __future__ import annotations
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from delivery import ox_gate,ox_model,ox_replay,ox_correct,ox_positions
from gaps import radial_demo


class Identity:
    def __call__(self,x):
        return x

    def inv(self,x):
        return x

    def get_slice_to_spiral_transform(self):
        return self


class CheckWorkflow(unittest.TestCase):
    def test_cylinder_binary_stream(self):
        c = radial_demo.Cylinder(830.,5.,8,19,8.,.25,17)
        with tempfile.TemporaryDirectory() as lab:
            f = Path(lab)/"map.npy"
            info = ox_positions.generate(c,Identity(),19.,f,batch=281,probe_every=33)
            self.assertEqual(info["errors"],[0.]*5)
            v = np.load(f,allow_pickle=False)
            np.testing.assert_array_equal(v,c.at(np.arange(np.prod(c.shape)),19.))
            self.assertEqual(info["probes"],len(v[::33]))

    def test_attach_and_roundtrip(self):
        delta,_ = radial_demo.demo()
        grid = delta.chart
        engine = ox_replay.attach(Identity(),delta,19.)
        stats = ox_replay.probes(delta,engine,depth=7081)
        self.assertLess(stats["warp_closure"][-1],.001)
        self.assertGreater(stats["mesh_displacement"][1],1.)
        self.assertLess(stats["corrected_roundtrip"][-1],.001)
        meta = dict(profile="coupled",specification=json.loads(json.dumps(asdict(ox_correct.MAIN))),
                    inputs=dict(seed="s1",state=ox_model.STATE["s1"],plan="plan",pilot=None,ledger="digest"))
        report = ox_replay.validate(delta,meta,grid,"plan","s1")
        self.assertGreater(report["moved"],0)
        with self.assertRaises(ValueError):
            ox_replay.validate(delta,meta,grid,"plan","s2")
        meta["inputs"]["pilot"]=12
        with self.assertRaises(ValueError):
            ox_replay.validate(delta,meta,grid,"plan","s1")

    def test_mismatched_reference_and_private_columns(self):
        empty = dict(lines=0,points=0,f025=.5,per_line=[])
        score = dict(model_state_sha256="key",slice=dict(windows=dict(all=empty)),
                     anchors_held=dict(fibers=dict(a={"evaluated":4})),
                     anchors_train=dict(fibers=dict(b={"evaluated":2})),
                     held_patches=dict(patches={"shape":{"frozen_area":4,"present":True}}))
        ox_gate.check_units(score,score)
        bad = dict(score)
        bad["anchors_held"] = {"fibers":{"d":{"evaluated":4}}}
        with self.assertRaises(ValueError):
            ox_gate.check_units(bad,score)
        rec = ox_gate.public_fields(dict(verdict="T",mode="promote",f025={},f025_cens={},
            held_off={"mean":.1,"per_fiber":[1]},held_patches={},n_fibers=3,n_patches=2))
        self.assertNotIn("per_fiber",rec["off"])

    def test_assemble_and_mixed_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)/"s2"
            lines = folder/"lines"
            lines.mkdir(parents=True)
            state = ox_model.STATE["s2"]
            data = dict(seed="s2",initial_state=state,baseline=False,windows={},anchors_train={},anchors_held={})
            with (lines/"private_scores.json").open("x") as f:
                json.dump(data,f)
            with (folder/"patches.npz").open("xb") as f:
                np.savez(f,seed="s2",initial_state=state,areas=[4.,8.],measured=[1.,5.])
            record = ox_gate.assemble(Path(temp),"s2",{"b":8.,"a":4.})
            self.assertTrue(record["postprocessed"])
            self.assertEqual(record["held_patches"]["fraction"],.5)
            with self.assertRaises(ValueError):
                ox_gate.assemble(Path(temp),"s2",{"b":4.,"a":8.})


if __name__=="__main__":
    unittest.main()
