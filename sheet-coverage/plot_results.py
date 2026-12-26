"""Draw the interval summary from the public aggregate tables using only Python."""
from __future__ import annotations

from argparse import ArgumentParser
from html import escape
from pathlib import Path
import math
import json

INK="#153735"
MUTED="#476665"
EDGE="#d5e0dc"
NEAR="#08776b"
FAR="#9c5228"


def sections(near,far):
    def values(metric):
        lo,hi=metric["paired_ci95"]
        return -metric["delta"],-hi,-lo
    def patches(record,section):
        p=record["patches"][section]
        return f'{p["patches"]} patches',{ "values":values(p["metrics"]["center_mean24"]) }
    def fibers(record):
        return "22 fibers",{"values":values(record["fibers"]["reference"]["all"]["metrics"]["mean24"])}
    rows=[]
    for title,kind in [("Graph patches inside each correction region","inside"),
                       ("All graph patches with a common target","matched"),
                       ("All held fibers, weighted equally","fibers")]:
        rows.append((title,[fibers(r) if kind=="fibers"else patches(r,kind)for r in (near,far)]))
    return rows


def fmt(value,prec=3):
    if abs(value)<.5*10**(-prec):value=0.
    return f"{value:.{prec}f}".replace("-","−")


def scale(groups):
    values=[v for _,rows in groups for _,data in rows for v in data["values"]]+[0.]
    require=1.06*(max(values)-min(values))/6
    dx=next((d for d in (.05,.1,.2,.25,.5,1.,2.,5.,10.)if d>=require),10.)
    lo=min(-1,math.floor(min(values)/dx))
    hi=max(1,math.ceil(max(values)/dx))
    if abs(hi*dx-max(values))<dx*.05:hi+=1
    if abs(lo*dx-min(values))<dx*.05:lo-=1
    return [k*dx for k in range(lo,hi+1)]


def figure(first,second):
    groups=sections(first,second)
    ticks=scale(groups)
    low,high=ticks[0],ticks[-1]
    def px(v):
        return 303+(v-low)/(high-low)*490
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="655" viewBox="0 0 1120 655" role="img" aria-labelledby="chart desc">',
           '<title id="chart">Distance reduction on PHerc0332</title>',
           '<desc id="desc">Initial minus corrected mean distance with paired 95 percent intervals. Positive values mean closer to the reference.</desc>',
           '<rect width="1120" height="655" rx="14" fill="#f7faf7"/>',
           '<g font-family="Segoe UI,Arial,sans-serif" font-variant-numeric="tabular-nums">']
    def text(x,y,value,size=16,color=INK,weight=400,anchor="start"):
        parts.append(f'<text x="{x:.2f}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')
    def line(x1,y1,x2,y2,col,width=1):
        parts.append(f'<path d="M{x1:.2f} {y1} L{x2:.2f} {y2}" fill="none" stroke="{col}" stroke-width="{width}" stroke-linecap="round"/>')
    text(32,45,"Distance reduction on PHerc0332",29,INK,650)
    text(32,78,"Initial minus adjusted mean distance in working voxels. Values to the right of zero are closer to the reference.",17,MUTED)
    line(32,99,1087,99,EDGE)
    text(42,129,"REGION",13,MUTED,650)
    text(133,129,"REFERENCE SET",13,MUTED,650)
    text(793,129,"REDUCTION",13,MUTED,650,"end")
    text(1087,129,"ESTIMATE   [95% INTERVAL]",13,MUTED,650,"end")
    for i,(title,rows) in enumerate(groups):
        top=144+i*137
        parts.append(f'<rect x="28" y="{top}" height="32" width="1064" rx="3" fill="#e4eeea"/>')
        text(42,top+22,title,16,INK,600)
        for tick in ticks:
            line(px(tick),top+36,px(tick),top+119,"#6b807d" if tick==0 else EDGE,1.9 if tick==0 else 1)
        for j,(label,item) in enumerate(rows):
            y=top+59+38*j
            color=[NEAR,FAR][j]
            text(42,y+5,["Near","Far"][j],17,color,650)
            text(133,y+5,label,16)
            center,lo,hi=item["values"]
            line(px(lo),y,px(hi),y,color,3.2)
            for v in (lo,hi):
                line(px(v),y-6,px(v),y+6,color,2.)
            if not j:
                parts.append(f'<circle cx="{px(center):.2f}" cy="{y}" r="7.5" fill="{color}" stroke="#fff" stroke-width="1.6"/>')
            else:
                parts.append(f'<rect x="{px(center)-6.6:.2f}" y="{y-6.6}" width="13.2" height="13.2" rx="1" fill="{color}" stroke="#fff" stroke-width="1.4"/>')
            text(869,y+6,fmt(center),17,color,650,"end")
            text(1087,y+6,"["+fmt(lo)+" to "+fmt(hi)+"]",17,INK,400,"end")
    for tick in ticks:
        text(px(tick),567,"0" if tick==0 else fmt(tick,2).rstrip("0").rstrip("."),15,MUTED,500,"middle")
    line(32,583,1087,583,EDGE)
    text(32,610,"Near and far refer to non-overlapping CT inputs from the same scroll. Distances are capped at 24 working voxels.",16,MUTED)
    text(32,635,"Both fits stay paired. Intervals resample height blocks for patch centers and individual fibers for the fiber comparison.",16,MUTED)
    parts.append("</g></svg>")
    return "\n".join(parts)+"\n"


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    folder=Path(__file__).resolve().parent/"results"
    docs=[json.loads((folder/(name+".json")).read_text("utf8")) for name in ("near","far")]
    with a.out.open("x",encoding="utf8",newline="\n")as f:
        f.write(figure(*docs))
