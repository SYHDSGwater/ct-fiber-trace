"""Read VC3D and Automated Fiber Volume geometry without changing the source.

All geometry received by the predictor is Z,Y,X in a local isotropic array.
Convert native X,Y,Z to that frame at the boundary, never in the predictor.
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

import numpy as np

from ctfiber.frames import Frame, binding
from ctfiber.geometry import distances, interpolate, unit


def vector(x):
    v = np.asarray(x, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Expected a finite ZYX triple")
    return v


def xyz(x):
    v = np.asarray(x)
    if (v.ndim != 2 or v.shape[1] != 3 or len(v) < 2 or v.dtype.kind not in "iuf"
            or not np.isfinite(v).all()):
        raise ValueError("Expected finite numeric XYZ line points")
    return v.astype(np.float64, copy=False)


def canonical(family):
    label = str(family or "").strip().upper()
    if label in ("H", "HORIZONTAL"):
        return "H"
    if label in ("V", "VERTICAL"):
        return "V"
    return ""


@dataclass(frozen=True)
class Fiber:
    """Line in working coordinates. The flags protect first and last tips."""
    key: str
    points: np.ndarray
    family: str = ""
    blocked: tuple[bool, bool] = (False, False)


@dataclass(frozen=True)
class Tip:
    key: str
    side: str
    family: str
    points: np.ndarray     # old mark, terminal mark
    source: Fiber

    @property
    def name(self):
        return self.key + " / " + self.side

    def observed(self):
        """Return the first fragment oriented toward the proposed gap."""
        return self.source.points if self.side == "last" else self.source.points[::-1]


@dataclass(frozen=True)
class Region:
    """A local search plane, half thickness and circular radius in working voxels."""
    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    thickness: float = 90.
    radius: float = 160.

    def __post_init__(self):
        vector(self.center)
        if (np.linalg.norm(vector(self.normal)) < 1.e-6 or not 0 < self.radius < np.inf
                or not 0 < self.thickness < np.inf):
            raise ValueError("Invalid search plane or region size")

    @property
    def direction(self):
        return unit(vector(self.normal))

    def native_box(self, frame, origin):
        n = self.direction
        extent = (np.abs(n) * self.thickness +
                  np.sqrt(np.maximum(0.,1.-n*n)) * self.radius)
        mid = vector(self.center)+vector(origin)
        return (mid-extent)[::-1]*frame.base_step, (mid+extent)[::-1]*frame.base_step


def _validate_volume(got, frame):
    if frame.volume_id is not None and got is not None and frame.volume_id != got:
        raise ValueError("Input fiber and CT volume IDs disagree")


def _flags(record):
    if not isinstance(record, dict):
        return set()
    tags = record.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(t,str) for t in tags):
        raise ValueError("Expected an array of string tags")
    return {t.lower().strip() for t in tags}


def _linked(doc):
    """Protect either endpoint already linked by an automatic trace or outside CT."""
    follow=doc.get("fiber_follow")
    if follow is None:
        return (False,False)
    if not isinstance(follow,dict):
        raise ValueError("Malformed automatic trace metadata")
    links=follow.get("links")
    reasons=follow.get("stop_reasons")
    for v in (links,reasons):
        if v is not None and (not isinstance(v,list) or len(v)!=2):
            raise ValueError("Invalid automatic endpoint metadata")
    return tuple((links is not None and not (links[i] is None or
                      (type(links[i]) is int and links[i]==-1))) or
                 (reasons is not None and reasons[i] in ("outside_ct","invalid"))
                 for i in range(2))


def _protected(doc, controls):
    # Never offer to reconnect a marked break, a kollesis termination, a
    # tagged gap or a branch-linked tip. Unknown linkage on a branch fails closed.
    stop = {"break","kollesis_termination","gap","damaged","needs_reoptimization"}
    if _flags(doc) & stop:
        return True, True
    mask = list(_linked(doc))
    if controls:
        mask[0] |= bool(_flags(controls[0]) & stop)
        mask[1] |= bool(_flags(controls[-1]) & stop)
        if len(controls) > 1:
            for side,i in enumerate((0,-2)):
                if not isinstance(controls[i],dict):
                    continue
                seg = controls[i].get("segment_to_next")
                if isinstance(seg,dict) and (_flags(seg)&stop or seg.get("failure_code")):
                    mask[side] = True
    for key in ("branches","adjacent_branches"):
        for link in doc.get(key) or []:
            if not isinstance(link,dict) or not controls:
                return True,True
            index = link.get("control_point_index")
            if type(index) is not int or index < 0 or index >= len(controls):
                return True,True
            if index == 0:
                mask[0] = True
            if index == len(controls)-1:
                mask[1] = True
    return tuple(mask)


def controlled(raw, controls, blocked, units=1., history=24.):
    """Exclude any extrapolated tails outside the ordered sequence of clicks."""
    from scipy.spatial import cKDTree
    if not controls:
        return raw,blocked
    if len(controls)<2:
        return raw,(True,True)
    cp=xyz([v["position"] if isinstance(v,dict) else v for v in controls])
    gaps,index=cKDTree(raw).query(cp)
    if np.any(gaps>1.e-3) or np.any(np.diff(index)<0) or index[-1]==index[0]:
        return raw,(True,True)
    click_arc=distances(raw)[index]/units
    near=np.stack((click_arc-click_arc[0],click_arc[-1]-click_arc))
    guard=np.asarray(blocked,bool).copy()
    stop={"gap","damaged","break","kollesis_termination"}
    for j,click in enumerate(controls):
        if _flags(click)&stop:
            guard |= near[:,j] <= history
        if j+1==len(controls) or not isinstance(click,dict):
            continue
        seg=click.get("segment_to_next")
        if isinstance(seg,dict) and (_flags(seg)&stop or seg.get("failure_code")):
            guard |= np.minimum(near[:,j],near[:,j+1]) < history
    return raw[index[0]:index[-1]+1],tuple(map(bool,guard))


def vc3d_fibers(paths, frame=Frame(), origin=(0,0,0)):
    """Read one whole line per JSON. Require a consistent source frame."""
    offset = vector(origin)
    volumes, seen = set(),set()
    for p in paths:
        path = Path(p)
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        if (not isinstance(doc,dict) or doc.get("type") != "vc3d_fiber" or
                type(doc.get("version")) is not int or doc["version"] not in (3,4)):
            raise ValueError("Expected a VC3D v3 or v4 fiber JSON")
        volume, scale = binding(doc)
        _validate_volume(volume,frame)
        volumes.add(volume)
        if len(volumes)>1:
            raise ValueError("Mixed or partly missing volume IDs")
        key = doc.get("uuid") or path.name
        if not isinstance(key,str) or not key.strip() or key in seen:
            raise ValueError("Duplicate or invalid fiber identifier")
        seen.add(key)
        controls = doc.get("control_points") or []
        if not isinstance(controls,list):
            raise ValueError("Invalid control list")
        raw = doc.get("line_points")
        if not raw:
            raw = [c["position"] if isinstance(c,dict) else c for c in controls]
        cls = doc.get("hv_classification") or {}
        family = canonical(cls.get("manual_tag")) or canonical(cls.get("automatic_tag"))
        units = (scale or 1.) * frame.base_step
        trimmed, blocked = controlled(xyz(raw),controls,_protected(doc,controls),units)
        points = trimmed[:,::-1]/units - offset
        yield Fiber(key,points,family,blocked)


def _metadata(db,key,default=None):
    row=db.execute("SELECT value FROM metadata WHERE key=?",(key,)).fetchone()
    return default if row is None else json.loads(row[0])


def _check_afv(db, frame):
    if (db.execute("PRAGMA application_id").fetchone()[0] != 0x56434643 or
            db.execute("PRAGMA user_version").fetchone()[0] != 1 or
            _metadata(db,"complete") is not True):
        raise ValueError("Expected a complete Automated Fiber Volume v1")
    root = _metadata(db, "root", {})
    info = _metadata(db, "frame", {})
    if (root.get("coordinate_order") != "XYZ" or root.get("coordinate_units") != "voxel"
            or info.get("vc_open_data_source_coordinate_level",0) != 0
            or info.get("vc_open_data_source_coordinate_scale_factor",1) != 1):
        raise ValueError("Expected AFV native XYZ voxel coordinates")
    space = info.get("vc_open_data_coordinate_space") or root.get("vc_open_data_coordinate_space")
    if space:
        parts = str(space).split("/")
        if len(parts)!=2 or ("@" in parts[1] and not parts[1].endswith("@L0")):
            raise ValueError("Unrecognized AFV coordinate space")
        _validate_volume(parts[1].removesuffix("@L0"), frame)
    return _metadata(db,"uuid")


def _blocks(db, fid, count):
    chunks=[]
    size=0
    for index, blob in db.execute(
            "SELECT first_segment,points FROM blocks WHERE fiber_id=? ORDER BY first_segment",
            (fid,)):
        if (type(index) is not int or index != max(0,size-1) or
                not isinstance(blob,bytes) or len(blob)<48 or len(blob)%24):
            raise ValueError("Discontinuous or malformed AFV block")
        p = np.frombuffer(blob, dtype="<f8").reshape(-1,3)
        if size:
            if not np.array_equal(chunks[-1][-1],p[0]):
                raise ValueError("AFV block boundary mismatch")
            p=p[1:]
        size+=len(p)
        if size > count:
            raise ValueError("AFV point overflow")
        chunks.append(p)
    if not chunks or size != count:
        raise ValueError("AFV point count mismatch")
    return xyz(np.vstack(chunks))


def afv_fibers(path, frame=Frame(), origin=(0,0,0), *, region=None, family=None):
    """Stream whole fibers overlapping a region from a closed local AFV v1.

    The file must be a completed snapshot. No journal, WAL, shared-memory or
    database file is created, changed or repaired by this reader.
    """
    offset = vector(origin)
    source=Path(path).resolve(strict=True)
    if not source.is_file() or any(Path(str(source)+s).exists() for s in ("-wal","-shm","-journal")):
        raise ValueError("Use a closed AFV snapshot without pending journals")
    if family not in (None,"H","V"):
        raise ValueError("Use H or V")
    uri=source.as_uri()+"?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA temp_store=MEMORY")
        tag = _check_afv(db,frame)
        where,params=[],[]
        if family:
            where.append("family=?")
            params.append(family)
        if region is not None:
            lo,hi=region.native_box(frame,origin)
            for axis,a,b in zip("xyz",lo,hi):
                where += [f"max_{axis}>=?", f"min_{axis}<=?"]
                params += [float(a),float(b)]
        condition=" WHERE "+" AND ".join(where) if where else ""
        query="SELECT id,family,point_count,annotation FROM fibers"+condition+" ORDER BY id"
        for fid,kind,count,attrs in db.execute(query,params):
            if kind not in ("V","H") or type(count) is not int or count < 2:
                raise ValueError("Invalid AFV fiber row")
            x=_blocks(db,fid,count)
            annotation = json.loads(attrs or "{}")
            if not isinstance(annotation,dict):
                raise ValueError("Invalid AFV annotation")
            blocked = _protected(annotation,[])
            yield Fiber(f"{tag or 'AFV'}#{fid}",x[:,::-1]/frame.base_step-offset,
                        kind,tuple(blocked))


def banks(fibers, region, shape, *, family=None, history=24., max_tips=1024):
    """Find actual, inward-facing ends, without cutting intact input curves."""
    center = vector(region.center)
    normal = region.direction
    dims = vector(shape)
    if not 1. <= history <= 256 or family not in ("H","V",None) or max_tips <= 0:
        raise ValueError("Invalid bank selection parameters")
    result = ([],[])
    stats = Counter()
    keys=set()
    for source in fibers:
        stats["scanned"]+=1
        if family and source.family != family:
            stats["other_family"]+=1
            continue
        x=xyz(source.points)
        positions=[]
        for side in range(2):
            q=x if side else x[::-1]
            tip=q[-1]
            diff=tip-center
            signed=float(diff@normal)
            if (not 0. < abs(signed) <= region.thickness or
                    np.linalg.norm(diff-signed*normal)>region.radius):
                stats["outside_search"]+=1
                continue
            if source.blocked[side]:
                stats["protected"]+=1
                continue
            arc=distances(q)
            if arc[-1]<history:
                stats["short"]+=1
                continue
            old=interpolate(q,arc,arc[-1]-history)
            if (np.linalg.norm(old-tip)<1. or (tip-old)@normal*signed>=0):
                stats["not_facing"]+=1
                continue
            pts=np.stack((old,tip))
            if (pts < 0).any() or (pts > dims-1).any():
                stats["outside_image"]+=1
                continue
            positions.append((int(signed>0),Tip(source.key,("first","last")[side],
                                                source.family,pts,source)))
        if len(positions)>1:
            stats["both_ends_in_search"]+=1
            continue
        if positions:
            if source.key in keys:
                raise ValueError("Fiber supplied more than once")
            keys.add(source.key)
            if len(keys)>max_tips:
                raise ValueError("Too many tips. Use a smaller search region.")
            i,part=positions[0]
            result[i].append(part)
    for i,side in enumerate(result):
        side.sort(key=lambda t:t.name)
        stats[("left","right")[i]]=len(side)
    return (*result,dict(stats))
