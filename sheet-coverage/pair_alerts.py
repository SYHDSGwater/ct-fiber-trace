"""Localize nonlocal vertex pairs that enter a proximity warning band."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np

from delivery import ox_inspect, ox_leaf
from gaps import crossing, leaf_frames, surface_views


def distances(grid,items):
    return np.linalg.norm(grid.reshape(-1,3)[items[:,0]].astype(float)
                          -grid.reshape(-1,3)[items[:,1]].astype(float),axis=1)


def changes(pair,screen):
    p,q=pair.check().before,pair.after
    valid=np.ones(p.shape[:2],bool)
    old,new=[crossing.close(x.astype(float),valid,pair.domain.step)for x in (p,q)]
    if (len(new-old)!=screen["added_close"] or len(old-new)!=screen["removed_close"] or
            len(old)!=screen["before"]["close"] or len(new)!=screen["after"]["close"]):
        raise ArithmeticError("Mismatch in vertex proximity counts")
    items=np.asarray(sorted(old|new),np.int64).reshape(-1,2)
    a,b=distances(p,items),distances(q,items)
    rows=[]
    for (u,v),before,after in zip(items,a,b,strict=True):
        status=("retained" if (u,v) in old else "new") if (u,v)in new else "resolved"
        i,j=np.unravel_index(u,valid.shape)
        k,h=np.unravel_index(v,valid.shape)
        rows.append(dict(status=status,i1=int(i),j1=int(j),i2=int(k),j2=int(h),
                         before=float(before),after=float(after)))
    return sorted(rows,key=lambda r:(("new","retained","resolved").index(r["status"]),r["after"]))


def positions(grid,row):
    return np.stack([grid[row["i1"],row["j1"]],grid[row["i2"],row["j2"]]]).astype(float)


def profile(volume,pts):
    offsets=np.stack(np.meshgrid(*([np.arange(-1,2)]*3),indexing="ij"),axis=-1).reshape(1,-1,3)
    points=np.linspace(pts[0],pts[1],9)[:,None,:]+offsets
    if np.any(points<0) or np.any(points>np.array(volume.shape)-1):
        return "Outside the CT volume"
    vals=volume.sample(points.reshape(-1,3)).reshape(9,-1).mean(1)
    return " &nbsp; ".join(f"{v:.1f}" for v in vals)


def focus(volume,grids,cuts,row,index):
    pts=[positions(g,row) for g in grids]
    center=np.rint(pts[1].mean(axis=0)).astype(int)
    side=96
    lo=np.clip(center[1:]-side//2,0,np.asarray(volume.shape[1:])-side)
    zones=[]
    for n,(name,colors) in enumerate((("Initial","a"),("Adjusted","b"))):
        views=[]
        for z in range(center[0]-2,center[0]+3,2):
            if z<0 or z>=volume.shape[0]:
                views.append("<p>Slice outside CT.</p>")
                continue
            values=volume.box(np.r_[z,lo],np.r_[z,lo+side-1])[0]
            image=surface_views.stretch(values,(16.,196.))
            curves=cuts[n].lines(z,lo,side)
            marks=[(colors,tuple((q[1:]-lo)[::-1]+.5))for q in pts[n]]
            views.append(ox_inspect.frame(image,f"{name} / Z {z}",[(colors,curves)],marks))
        zones.append('<div class="triplet">'+"".join(views)+"</div>")
        zones.append(f'<p class="profile {colors}">{name} &nbsp; {profile(volume,pts[n])}</p>')
    a,b=row["before"],row["after"]
    return (f'<section><small>New warning {index} · vertices '
            f'({row["i1"]}, {row["j1"]}) and ({row["i2"]}, {row["j2"]})</small>'
            f'<h2>{a:.4f} to {b:.4f} working voxels</h2>'+"".join(zones)+"</section>")


def write(dest,pair,screen,volume=None,limit=6):
    """List all warnings, including resolved ones. Render the closest new pairs."""
    rows=changes(pair,screen)
    with (dest/"proximity.csv").open("x",encoding="utf8",newline="")as f:
        writer=csv.DictWriter(f,fieldnames=("status","i1","j1","i2","j2","before","after"))
        writer.writeheader()
        writer.writerows(rows)
    if volume is None:return rows
    if not 1<=limit<=24:
        raise ValueError("Select 1 to 24 local examples")
    cases=[r for r in rows if r["status"]=="new"][:limit]
    html=Path(__file__).with_name("pair_alerts.html").read_text("utf8")
    if cases:
        grids=[pair.before,pair.after]
        cuts=[leaf_frames.Cuts(v)for v in grids]
        content="".join(focus(volume,grids,cuts,row,j)for j,row in enumerate(cases,1))
    else:
        content="<section>No newly close vertex pair was detected.</section>"
    html=html.replace("%%ADDED%%",str(screen["added_close"]))
    html=html.replace("%%SHOWN%%",str(len(cases)))
    html=html.replace("%%GAP%%",f"{.7*pair.domain.step:.2f}")
    html=html.replace("%%VIEWS%%",content)
    with (dest/"proximity.html").open("xb") as f:f.write(html.encode("utf8"))
    ox_leaf.record(dest/"proximity-ct.json",volume.proof())
    return rows
