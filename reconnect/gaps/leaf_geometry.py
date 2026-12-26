"""Matched spiral parameter grids and a synthetic family of papyrus sheets."""
from __future__ import annotations
from dataclasses import asdict,dataclass
import json
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Domain:
    turn: int = 50
    start_z: float = 1850.
    step: float = 4.
    rows: int = 651
    angular: int = 1536

    def __post_init__(self):
        if (not all(type(v) is int for v in (self.turn,self.rows,self.angular)) or
                not 2<=self.turn<=1000 or self.rows<3 or not 16<=self.angular<=16384
                or self.angular%8 or not 0.<self.step<=64 or not np.isfinite(self.start_z)
                or self.rows*self.columns>18000000):
            raise ValueError("Invalid spiral extent")

    @property
    def columns(self):
        return self.angular*5//4+1

    @property
    def shape(self):
        return self.rows,self.columns

    def spiral(self,i,j):
        return self.start_z+self.step*i,self.turn+(j-self.angular//8)/self.angular

    def points(self,start,stop,pitch):
        if not 0<=start<stop<=self.rows*self.columns or not np.isfinite(pitch) or pitch<=0.:
            raise ValueError("Invalid spiral range")
        z,u = self.spiral(*np.divmod(np.arange(start,stop),self.columns))
        a = (u-self.turn)*2.*np.pi
        return np.column_stack([z,pitch*u*np.sin(a),pitch*u*np.cos(a)]).astype(np.float32)


@dataclass
class Sheet:
    domain: Domain
    before: np.ndarray
    after: np.ndarray
    turns: np.ndarray

    def check(self):
        for name,v in vars(self).items():
            if name=="domain":
                continue
            expected = self.domain.shape+(() if name=="turns" else (3,))
            if v.shape!=expected or not np.isfinite(v).all() or v.dtype!=np.float32:
                raise ValueError("Incomplete sheet geometry")
            if name!="turns" and v.min()<0.:
                raise ValueError("Coordinates outside the scan")
        return self

    def save(self,path,provenance):
        self.check()
        data = dict(domain=asdict(self.domain),provenance=provenance)
        with Path(path).open("xb") as f:
            np.savez_compressed(f,before=self.before,after=self.after,turns=self.turns,
                                meta=json.dumps(data,allow_nan=False))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            meta = json.loads(f["meta"].item())
            return cls(Domain(**meta["domain"]),f["before"],f["after"],f["turns"]).check(),meta["provenance"]


def map_sheet(model,pitch,domain=Domain(),batch=16384):
    """Use the same physical inverse as the patch metric, at identical spiral sites."""
    import torch
    n = domain.rows*domain.columns
    p0,p1 = [np.empty((n,3),dtype=np.float32) for _ in range(2)]
    d = np.empty(n,np.float32)
    with torch.inference_mode():
        for start in range(0,n,batch):
            end = min(n,start+batch)
            target = torch.from_numpy(domain.points(start,end,float(pitch)))
            raw = model.warp.apply(target,inverse=True)
            d[start:end] = (torch.linalg.vector_norm(raw[:,1:],dim=1)
                            -torch.linalg.vector_norm(target[:,1:],dim=1)).cpu().numpy()/float(pitch)
            p0[start:end] = model.base.inv(target).cpu().numpy()
            p1[start:end] = model.base.inv(raw).cpu().numpy()
    shape = domain.shape+(3,)
    return Sheet(domain,p0.reshape(shape),p1.reshape(shape),d.reshape(domain.shape)).check()


def properties(sheet):
    """Raw mesh diagnostics at a fixed triangulation. No smoothing or clipping."""
    a,b = sheet.check().before,sheet.after
    norm = lambda x:np.linalg.norm(x,axis=-1)
    motion = norm(b-a)
    totals = np.zeros(2,float)
    reversed_count = 0
    bad = np.zeros(2,np.int64)
    ratios = []
    for i in range(0,len(a)-1,64):
        def vectors(v):
            x = v[i:i+65].astype(float)
            p = x[:-1,:-1]
            diag = x[1:,1:]-p
            return np.stack([np.cross(x[:-1,1:]-p,diag),np.cross(diag,x[1:,:-1]-p)])
        u,v = vectors(a),vectors(b)
        q,r = norm(u),norm(v)
        totals += .5*np.array([q.sum(),r.sum()])
        bad += np.array([(q<1.e-7).sum(),(r<1.e-7).sum()])
        reversed_count += int((np.einsum("...i,...i->...",u,v)<=0.).sum())
        ratios.append((r/np.maximum(q,1.e-7)).ravel())
    du = abs(sheet.turns)
    edge = np.concatenate([abs(np.diff(sheet.turns,axis=k)).ravel() for k in (0,1)])
    return dict(vertices=int(motion.size),triangles=2*(len(a)-1)*(a.shape[1]-1),
                area=totals.tolist(),degenerate=bad.tolist(),opposed=reversed_count,
                area_ratio=np.quantile(np.concatenate(ratios),[.01,.5,.99]).tolist(),
                motion=np.quantile(motion,[.5,.95,.99,1]).tolist(),
                excursion=np.quantile(du,[.5,.95,.99,1]).tolist(),
                half_turn=int((du>=.5).sum()),quarter_turn_steps=int((edge>=.25).sum()),
                largest_step=float(edge.max()))


class Phantom:
    """Analytic 3D intensity field with a corrugated roll and crossing fiber families."""
    pitch = 21.
    axis = 350.
    shape = (720,700,700)
    grid = Domain(turn=10,start_z=68.,step=4.,rows=145,angular=352)

    @staticmethod
    def corrugation(z,a):
        return (8.*np.cos(3.*a+z/93.)+6.*np.cos(7.*a-z/104.)+
                4.*np.sin(12.*a+z/53.)+2.*np.sin(.086*z+11.*a))

    def surface(self):
        i,j = np.indices(self.grid.shape)
        z,u = self.grid.spiral(i,j)
        a = 2.*np.pi*(u-self.grid.turn)
        wave = self.corrugation(z,a)
        shift = 3.5*np.cos(.057*z+9.*a)+4.4*np.sin(5.*a+.018*z)
        shift += 3.6*np.cos(.035*z-17.*a)*np.exp(-((z-353.)/99.)**2)
        r = self.pitch*u
        def xy(radius):
            v = radius+wave
            return np.stack([z,self.axis+v*np.sin(a),self.axis+v*np.cos(a)],axis=-1).astype(np.float32)
        return Sheet(self.grid,xy(r+shift),xy(r),(-shift/self.pitch).astype(np.float32)).check()

    def sample(self,x):
        z,y,u = (np.asarray(x,dtype=float)-[0.,self.axis,self.axis]).T
        angle = np.arctan2(y,u)
        turns = (np.hypot(y,u)-self.corrugation(z,angle))/self.pitch-angle/(2.*np.pi)
        d = self.pitch*(turns-np.rint(turns))
        v = 2.*np.pi*(np.hypot(y,u)-self.corrugation(z,angle))
        a = 140.*angle+3.6*np.sin(9.*angle+z/73.)+np.sin(z/25.+v/50.)
        b = .71*z+3.*np.sin(6.*angle+z/66.)+.53*np.sin(27.*angle)
        stripes = 1.+.29*np.cos(a)+.17*np.cos(2.35*a+np.sin(z/25.))
        bands = 1.+.28*np.cos(b)+.21*np.cos(2.7*b+np.cos(15.*angle))
        rough = 8.*np.sin(3.6*u+5.7*y+1.6*z)+5.*np.sin(6.*u-4.*y+4.8*z)
        signal = (91.*stripes*np.exp(-((d-1.65)/2.2)**2)
                  +78.*bands*np.exp(-((d+1.9)/2.4)**2))
        signal = np.where(np.hypot(y,u)>50.,signal,0.)
        return np.clip(23.+signal+rough,0.,255.).astype(np.float32)
