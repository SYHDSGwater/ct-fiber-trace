"""Small frozen CPU networks. NumPy is the default and PyTorch is optional."""

from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import expit
from ctfiber.portable import Network, conv
from .lattice import P
from .cap import SEED, AHEAD

WEIGHTS = Path(__file__).resolve().parents[1] / "model"
DIGESTS = {
    "aim": "a87d7c2b089d9229e77b015200df69860fa26cc522c81db52341955cb45d648a",
    "field": "79378c44c2fd883e8c42f04b6a19f2f41a159ebdb248f5d776970876ed9329b5",
}


def arrays(kind):
    if kind not in DIGESTS:
        raise ValueError("Expected aim or field")
    path = WEIGHTS / (kind + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[kind]:
        raise ValueError(f"Unrecognized weights for {kind}")
    with np.load(path, allow_pickle=False) as f:
        state = {k: f[k] for k in f.files}
    if any(w.dtype != np.float32 or not np.all(np.isfinite(w)) for w in state.values()):
        raise ValueError("Expected finite float32 weights")
    return state


class Heading(Network):
    """Predict log intensities in the cross section of each forward cap."""

    def __call__(self, b):
        def up(low, deep):
            for axis in (1, 2, 3):
                deep = deep.repeat(2, axis=axis)
            return np.concatenate((low, deep), axis=-1)

        x = np.concatenate(
            (b[..., None], np.broadcast_to(self.coords, (len(b), *self.coords.shape[1:]))), axis=-1
        )
        x = self.stage(x, "inp", (1, 2, 2))
        y = self.stage(x, "enc", (2, 2, 2))
        z = self.block(self.stage(y, "mid", (2, 2, 2)), "mid.2")
        r = self.stage(up(y, z), "up")
        logits = conv(self.stage(up(x, r), "out"), *self.params("out.2"))
        return logits[:, SEED + 1 : SEED + AHEAD + 1].reshape(len(b), AHEAD, -1)


# Reuse folded batch normalization for the frozen convolution weights.
class Fields:
    params = Network.params

    def __init__(self, state):
        self.ws = state
        self.pad = P
        self.cache = {}

    def layer(self, x, name, *, s=1, act=True, norm=True):
        w, b = self.params(name, norm)
        if w.shape[-1] == 1:
            return conv(x, w, b)
        count = (x.shape[1] + s - 1) // s
        size = (x.shape[2] + s - 1) // s
        # Keep a temporary matrix of 3x3x3 neighborhoods near 12 MiB.
        budget = 12 * 2**20 // (4 * 27 * w.shape[1])
        planes = max(1, budget // (size * size))
        if count <= planes:
            return conv(x, w, b, stride=(s, s, s), activation=act)
        y = np.empty((1, count, size, size, len(w)), np.float32)
        extended = np.pad(x, ((0, 0), (1, 1), (0, 0), (0, 0), (0, 0)))
        for i in range(0, count, planes):
            j = min(count, i + planes)
            data = extended[:, s * i : s * (j - 1) + 3]
            y[:, i:j] = conv(data, w, b, stride=(s, s, s), padding=(0, 1, 1), activation=act)
        return y

    def __call__(self, ct):
        x = ct[None, ..., None]
        x = self.layer(x, "inp.0", s=2)
        v = self.layer(x, "layers.0.0")
        v = self.layer(v, "layers.1.0")
        x += self.layer(v, "layers.2", act=False)
        x *= expit(x)
        if "finish.1.weight" in self.ws:
            v = self.layer(x, "finish.0.0")
            x += self.layer(v, "finish.1", act=False)
            x *= expit(x)
        p = self.pad
        y = self.layer(x, "out.0.0")[0, p:-p, p:-p, p:-p]
        z = self.layer(y[None], "out.1", norm=False)[0]
        return np.ascontiguousarray(z.reshape(len(z), -1, z.shape[-1]).transpose(0, 2, 1))


class Accelerated:
    def __init__(self, kind, state):
        import torch

        if kind == "field":
            from training.field import Local

            net = Local()
        else:
            from training.aim import Aim

            net = Aim()
            self.plane = state["plane"]
        self.kind = kind
        net.to(memory_format=torch.channels_last_3d)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()}, strict=True)
        self.net = net.eval()

    def __call__(self, x):
        import torch

        with torch.inference_mode():
            if self.kind == "field":
                return self.net(torch.from_numpy(x[None]))[0].numpy()
            return self.net(torch.from_numpy(x)).numpy()


@lru_cache(maxsize=4)
def load(kind, backend="numpy"):
    state = arrays(kind)
    if backend == "torch":
        return Accelerated(kind, state)
    if backend != "numpy":
        raise ValueError("Expected numpy or torch")
    return Heading(state) if kind == "aim" else Fields(state)
