"""Portable correction network. Evaluate a trusted, numeric NPZ archive."""
import numpy as np
from ctfiber.portable import Network, conv
from .refine import OUTPUT, PLANES


class CorrectionArray(Network):

    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            state={k:f[k] for k in f.files}
        if any(v.dtype!=np.float32 or not np.isfinite(v).all() for v in state.values()):
            raise ValueError("Expected finite float32 weights")
        super().__init__(state)

    def __call__(self, b):
        def up(low, deep):
            for axis in (1,2,3):
                deep=deep.repeat(2,axis=axis)
            return np.concatenate((low,deep),axis=-1)
        x=np.concatenate((b[...,None],np.broadcast_to(
            self.coords,(len(b),*self.coords.shape[1:]))),axis=-1)
        x=self.stage(x,"inp",(1,2,2))
        y=self.stage(x,"enc",(2,2,2))
        z=self.block(self.stage(y,"mid",(2,2,2)),"mid.2")
        r=self.stage(up(y,z),"up")
        logits=conv(self.stage(up(x,r),"out"),*self.params("out.2"))
        return logits[:,OUTPUT].reshape(len(b),PLANES,-1)
