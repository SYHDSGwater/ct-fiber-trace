"""Join consecutive Sheet Center windows where their common vertices agree.

Inputs are locally generated sheet.npz files, named in ascending turn order.
No coordinate is averaged, snapped or duplicated at a seam.
"""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from pathlib import Path
import re
import time

import numpy as np

from gaps import leaf_geometry


@dataclass(frozen=True)
class Ribbon(leaf_geometry.Domain):
    count: int = 2

    def __post_init__(self):
        if type(self.count) is not int or self.count<2:
            raise ValueError("At least two turns are required")
        super().__post_init__()

    @property
    def columns(self):
        return self.count*self.angular+self.angular//4+1


def stitch(parts):
    if len(parts)<2:
        raise ValueError("Give at least two windows")
    base=parts[0].domain
    if type(base) is not leaf_geometry.Domain:
        raise ValueError("Use the original individual windows")
    dest=Ribbon(**asdict(base),count=len(parts))
    overlap=base.angular//4+1
    names=("before","after","turns")
    for i,item in enumerate(parts):
        item.check()
        fields=asdict(item.domain)
        fields["turn"]-=i
        if fields!=asdict(base):
            raise ValueError("Check consecutive turns, ascending order, height and spacing")
        if i==0:continue
        for key in names:
            first=getattr(parts[i-1],key)[:,-overlap:]
            second=getattr(item,key)[:,:overlap]
            if not np.array_equal(first,second):
                raise ValueError(f"Different {key} values at seam {i}, keeping the inputs separate")
    def combine(key):
        arrays=[getattr(part,key)for part in parts]
        return np.concatenate([arrays[0]]+[x[:,overlap:] for x in arrays[1:]],axis=1)
    joined=leaf_geometry.Sheet(dest,*(combine(key) for key in names)).check()
    for i,item in enumerate(parts):
        offset=i*base.angular
        for key in names:
            np.testing.assert_array_equal(getattr(item,key),getattr(joined,key)[:,offset:offset+base.columns])
    return joined


def origin(meta):
    from delivery import ox_model,ox_workflow
    from far_window import PLAN
    if (meta.get("source")!="ox-fr20" or meta.get("model")!="v2" or
            meta.get("profile")!="inner-band" or meta.get("seed") not in ox_model.STATE or
            meta.get("state")!=ox_model.STATE[meta["seed"]] or
            meta.get("plan") not in (*ox_workflow.PLANS.values(),PLAN) or
            meta.get("projection")!="late-rounding" or
            any(not re.fullmatch("[0-9a-f]{64}",str(meta.get(key)))for key in ("correction","observations"))):
        raise ValueError("Unrecognized input. Use a released Band window.")
    return meta


def run(dest,paths,*,contacts=False,ct=None,fetch=False,alerts_only=False):
    from delivery import ox_leaf,ox_positions,ox_volume,ox_workflow
    if dest.exists():
        raise FileExistsError("Choose a fresh output folder")
    if alerts_only and (not contacts or ct is None):
        raise ValueError("Use --alerts-only with both --ct and --contacts")
    if len(paths)<2 or (fetch and ct is None):
        raise ValueError("Specify windows and provide --ct for optional downloads")
    if ct is not None and (ct.resolve().is_relative_to(dest.resolve()) or
                           dest.resolve().is_relative_to(ct.resolve())):
        raise ValueError("Keep the CT cache outside the output folder")
    if contacts:
        from gaps import crossing
        if not crossing.COMPILED:
            raise RuntimeError("Install Numba for --contacts, or omit that flag for mesh export")
    start=time.monotonic()
    info=None
    parts=[]
    digests=[]
    for path in paths:
        sheet,source=leaf_geometry.Sheet.load(path)
        if info is None:info=origin(source)
        if source!=info:
            raise ValueError("All inputs must use the same model, plan and correction")
        parts.append(sheet)
        digests.append(ox_positions.hash_file(path))
    joined=stitch(parts)
    chart=joined.domain
    del parts
    stats=leaf_geometry.properties(joined)
    if contacts:
        from gaps.leaf_contacts import compare
        stats["contact_screen"]=compare(joined)
    label=f"joined-t{chart.turn}-{chart.turn+chart.count-1}-{digests[0][:10]}"
    dest.mkdir(parents=True,exist_ok=False)
    ox_workflow.output_surfaces(dest/"surfaces",joined,info["seed"],"band",label)
    ox_workflow.write(dest/"geometry.json",stats)
    volume=None if ct is None else ox_volume.CT(ct,fetch=fetch,keep=192)
    if contacts:
        import pair_alerts
        pair_alerts.write(dest,joined,stats["contact_screen"],volume)
    if volume is not None and not alerts_only:
        title=f"Oxford FR20 / {info['seed'].upper()} / {chart.count} joined turns"
        ox_leaf.build(joined,dest/"review",volume,title,rows=3,cols=15,half=(12,32))
    repeated=(chart.count-1)*(chart.angular//4+1)*chart.rows
    record=dict(domain=asdict(chart),sources=digests,field=info,unreviewed=True,stored_level=0,
               verified_overlap_per_grid=repeated,contacts=contacts,review=ct is not None and not alerts_only,
               proximity_views=ct is not None and contacts,
               elapsed_seconds=round(time.monotonic()-start,2))
    ox_workflow.write(dest/"record.json",record)
    print("Joined grid",chart.shape,"verified overlaps per grid",repeated,flush=True)
    if contacts:print("Contacts",stats["contact_screen"],flush=True)
    return record


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--ct",type=Path)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--contacts",action="store_true")
    p.add_argument("--alerts-only",action="store_true",help="Limit CT reads to proximity warnings")
    run(**vars(p.parse_args()))
