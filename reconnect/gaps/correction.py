"""Run the guide correction model from its numeric weights."""
from pathlib import Path
import hashlib
import numpy as np

from .correct_numpy import CorrectionArray
from . import refine


def load_model(path, backend="numpy", sha=None):
    if sha is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:
        raise ValueError("Incorrect correction model digest")
    if backend=="numpy":
        return CorrectionArray(path)
    if backend in ("cpu","cuda"):
        from .fit import Predictor
        return Predictor(path, backend)
    raise ValueError("Expected numpy, cpu or cuda")


def batch(volume,guides,model,*,views=4,temperature=.8,sigma=6.,batch_size=4):
    """Pack a small number of candidates together. Keep the canonical orientation."""
    if views not in (1,2,4) or not 1<=batch_size<=64:
        raise ValueError("Invalid view or batch count")
    for j in range(0,len(guides),batch_size):
        mats, inputs = [],[]
        for guide in guides[j:j+batch_size]:
            backwards=tuple(guide[0])>tuple(guide[-1])
            try:
                c=refine.chart(guide[::-1] if backwards else guide,sigma)
                charts=[refine.orient(c,*r) for r in refine.VIEWS[:views]]
                blocks=[refine.sample(volume,m) for m in charts]
            except ValueError as e:
                if str(e) not in ("No CT contrast in the guide","Singular chart",
                                  "Guide length or smoothing out of range"):
                    raise
                mats.append(None)
                continue
            mats.append((c,charts,backwards))
            inputs.extend(blocks)
        if inputs:
            logits=model(np.stack(inputs))
        pos=0
        for m in mats:
            if m is None:
                yield None
            else:
                yield refine.decode(*m,volume.shape,logits[pos:pos+views],model.plane,temperature)
                pos+=views


def summary(result):
    """Aggregates on the full path, including anchor vicinity."""
    return np.array([f(row) for row in (result.spread,result.variation,result.lost,result.offset)
                     for f in (np.mean,np.max)],dtype=np.float64)


STATS=("spread","spread_max","disagree","disagree_max","escape","escape_max",
       "offset","offset_max")
