"""Compare a PHerc0332 transform using the unchanged frozen S1 scoring functions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import ox_data,ox_model


class Reader:
    """Minimal interface used by the official scoring functions."""
    def __init__(self,transform,dr):
        self.transform = transform
        self.dr = dr

    def get_slice_to_spiral_transform(self):
        return self.transform

    def get_dr_per_winding(self):
        return self.dr


def score(data,dest,seed,ck,transform,dr,baseline=False):
    """Run in an isolated process with the verified upstream modules installed."""
    import s1_score as ref
    folder = Path(data)
    run = folder/"fr20/results"/seed
    out = Path(dest).resolve()
    out.mkdir(parents=True,exist_ok=False)
    axis = ox_data.read(folder,"umbilicus/umbilicus.json")
    ox_data.store(out/"dataset/umbilicus.json",axis)
    reader = Reader(transform,dr)
    # Reuse the verified in-memory state and expose just the transformation.
    # No checkpoint writer, deserialization of full manifests, or scoring edits.
    with patch.object(ref.S,"D",str(out)),patch.object(ref.SF,"load_checkpoint_cpu",return_value=ck), \
            patch.object(ref.fsc,"_build_model",return_value=reader):
        lines = ref.S.load_lines(str(ox_data.lines(folder)),8)
        windows = {k:ref.slice_window(str(run),lines,ck,*z) for k,z in ref.WINDOWS.items()}
    record = dict(seed=seed,baseline=baseline,initial_state=ox_model.STATE[seed],windows=windows)
    for a in ("anchors_train","anchors_held"):
        labels = json.loads(ox_data.read(folder,"anchors/"+a+"_records.json"))
        record[a] = ref.score_anchors(labels,(transform,dr),ck)
    if baseline:
        ref_folder = "fr20/results/"+seed+"/"
        ox_data.read(folder,ref_folder+"satisfied_fitted.json")
        patches = ref.held_patches(str(run),str(folder/"frozen"/ox_data.TABLE))
        record["published_patch_summary"] = {k:patches[k] for k in ("fraction","missing","eval_set_sha256")}
        target = json.loads(ox_data.read(folder,ref_folder+"scores_trim.json"))
        matches = compare(record,patches,target)
        print("Unit-level checks",matches,flush=True)
        record["unit_differences"] = matches
    with (out/"private_scores.json").open("x",encoding="utf8") as f:
        json.dump(record,f,allow_nan=False)
    return record


def compare(record,patches,target):
    if target["model_state_sha256"]!=record["initial_state"]:
        raise ValueError("Baseline is a different fit")
    def differences(a,b):
        if set(a)!=set(b):
            raise ValueError("Different evaluation units")
        return sum(a[k]!=b[k] for k in a)

    counts = {}
    for name,current in record["windows"].items():
        expected = target["slice"]["windows"][name]
        counts[name] = sum(u!=v for u,v in zip(current["per_line"],expected["per_line"],strict=True))
        counts[name+"_totals"] = sum(current[k]!=expected[k] for k in current if k not in ("per_line","z"))
    for name in ("anchors_train","anchors_held"):
        counts[name] = differences(record[name]["fibers"],target[name]["fibers"])
    counts["patch_reaggregation"] = differences(patches["patches"],target["held_patches"]["patches"])
    counts["patch_fraction"] = int(patches["fraction"]!=target["held_patches"]["fraction"])
    return counts


def summarize(record):
    values = record["windows"]["all"]
    report = {k:v for k,v in values.items() if k not in ("z","per_line")}
    for key in ("anchors_train","anchors_held"):
        for k in ("evaluated","off","rejected","equal_fiber_off_rate","pooled_off_rate"):
            report[key+"_"+k] = record[key][k]
    return report


def run(data,seed,dest,weights=None,threads=3):
    ox_data.setup(data)
    import torch
    torch.set_num_threads(threads)
    ck = ox_model.state(data if weights is None else weights,seed)
    model = ox_model.build(data,ck)
    r = score(data,dest,seed,ck,model.get_slice_to_spiral_transform(),
              model.get_dr_per_winding().detach(),baseline=True)
    print(json.dumps(summarize(r),allow_nan=False))
    if any(r["unit_differences"].values()):
        raise ArithmeticError("Differences from the published reference. Check environment and precision.")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data",type=Path)
    ap.add_argument("seed",choices=tuple(ox_model.STATE))
    ap.add_argument("dest",type=Path)
    ap.add_argument("--weights",type=Path)
    ap.add_argument("--threads",type=int,default=3)
    run(**vars(ap.parse_args()))
