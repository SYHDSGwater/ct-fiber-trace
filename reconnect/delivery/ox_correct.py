"""Fit a radial correction from CT observations alone, with no evaluation data."""
from __future__ import annotations
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import time

from gaps.radial_solver import Profile,solve,summarize
from . import ox_observe,ox_positions

MAIN = Profile()
PROFILES = {
    "coupled":MAIN,
    "single":replace(MAIN,iterations=1),
    "uniform":replace(MAIN,weighting="equal"),
    "narrow":replace(MAIN,smooth=(.6,.6,.6),ridge=.015),
    "attenuated":replace(MAIN,gain=.5),
}


def fit(folder,target,profile="coupled"):
    start = time.monotonic()
    c,observations,head = ox_observe.read(folder)
    f = PROFILES[profile]
    def progress(i,old,new,mass):
        import numpy as np
        print("Iteration",i,"mean update",float(np.mean(abs(new-old))),
              "support",int(np.count_nonzero(mass>.02)),"time",round(time.monotonic()-start,2),flush=True)
    adjustment = solve(observations,c,f,progress)
    meta = dict(inputs=head,profile=profile,specification=asdict(f),
                measurements=ox_positions.hash_file(folder/"aligned.json"))
    adjustment.save(target,meta)
    report = summarize(adjustment)
    print("Correction",profile,ox_positions.hash_file(target),json.dumps(report),flush=True)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--profile",choices=tuple(PROFILES),default="coupled")
    fit(**vars(p.parse_args()))
