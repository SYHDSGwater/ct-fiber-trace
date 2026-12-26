"""Independent arithmetic check on a private window_measure result folder.

Only NumPy is required. This reads the per-center observations but prints no
points or identifiers. It does not recreate the reference model or the CT.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from verify_graph import verify


class ObservationFiles:
    """Map the archived patch checker to the output layout used by both windows."""
    def __init__(self,folder):
        self.folder=folder

    def __truediv__(self,entry):
        strings={"s1.npz":"s1","s2.npz":"s2"}
        return self.folder/strings[entry]/"quads.npz"


def close(observed,expected):
    np.testing.assert_allclose(observed,expected,rtol=0.,atol=1.e-10)


def check_fibers(folder,summary):
    def metrics(x):
        return [np.clip(x,0.,24.),(x<=2).astype(float),(x<=6).astype(float)]
    tables=[]
    for seed in ("s1","s2"):
        with np.load(folder/seed/"fibers.npz",allow_pickle=False)as src:
            tables.append((src["tag"],src["distance"],src["support"]))
    tags=tables[0][0]
    np.testing.assert_array_equal(tags,tables[1][0])
    assert len(tags)==3522 and len(np.unique(tags))==22
    draws=np.random.default_rng(261226).multinomial(22,np.ones(22)/22,4000)
    for b,assignment in enumerate(("reference","nearest")):
        shared=tables[0][2][b]&tables[1][2][b]
        for key,mask in (("all",np.ones_like(shared)),("inside",shared)):
            ids=np.unique(tags[mask])
            actual=summary[assignment][key]
            assert len(ids)==actual["fibers"] and int(mask.sum())==actual["n"]
            if not len(ids):continue
            groups=[np.where(tags[mask]==v)[0] for v in ids]
            for i,prefix in enumerate(("","facet_")):
                measurements=[metrics(t[:,i,b,:][:,mask])for _,t,_ in tables]
                for j,label in enumerate(("mean24","within2","within6")):
                    data=np.stack([m[j]for m in measurements])
                    m=actual["metrics"][prefix+label]
                    means=np.mean(data,axis=(0,2))
                    close(means,m["per_marker"])
                    pairs=np.array([data[:,:,g].mean(axis=2)for g in groups])
                    close(pairs.mean(axis=(0,1)),[m["initial"],m["band"]])
                    gains=pairs[:,:,1]-pairs[:,:,0]
                    close(gains.mean(axis=0),m["by_seed_delta"])
                    close(gains.mean(),m["delta"])
                    if key=="all":
                        dist=(draws * gains.mean(axis=1)).sum(axis=1)/22.
                        close(np.percentile(dist,[2.5,97.5]),m["paired_ci95"])
    print("Checked both fiber assignments and equal-fiber intervals.")


def check(folder):
    result=json.loads((folder/"report.json").read_text(encoding="utf8"))
    verify(ObservationFiles(folder),result["patches"])
    check_fibers(folder,result["fibers"])
    scores=result["scores"]
    for key in ("f025","f05","jumps_per_1k","anchors_held_off","anchors_held_equal_fiber_off_rate","area"):
        x=np.asarray(scores[key]["by_seed"])
        close(x.mean(axis=0),[scores[key]["initial"],scores[key]["band"]])
        close(np.diff(x,axis=1).mean(),scores[key]["delta"])
    for j,seed in enumerate(("s1","s2")):
        src=folder/seed
        record=json.loads((src/"record.json").read_text(encoding="utf8"))
        assert record["scope"]==result["scope"] and record["seed"]==seed
        for key in ("f025","f05","jumps_per_1k","anchors_held_off","anchors_held_equal_fiber_off_rate"):
            close([record["measurements"][k][key]for k in ("initial","band")],scores[key]["by_seed"][j])
        close([record["measurements"]["patches"][k]for k in ("initial","band")],scores["area"]["by_seed"][j])
    print("Checked the angular and patch summaries for",result["scope"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use ordinary Python with assertions enabled")
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    check(**vars(p.parse_args()))
