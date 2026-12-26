"""Inference-only small 3D network without a PyTorch runtime."""

import numpy as np
from scipy.special import expit


def conv(x, w, b, stride=(1, 1, 1), padding=(1, 1, 1), activation=True):
    """Cross-correlation with a channels-last input and O,I,D,H,W PyTorch weights."""
    if w.ndim != 5 or w.shape[1] != x.shape[-1]:
        raise ValueError("Invalid 3D convolution")
    c = x.shape[-1]
    if w.shape[2:] == (1, 1, 1):
        return x @ w[:, :, 0, 0, 0].T + b
    kernel = w.shape[2:]
    padded = np.pad(x, [(0, 0), *((p, p) for p in padding), (0, 0)])
    slices = np.lib.stride_tricks.sliding_window_view(padded, kernel, axis=(1, 2, 3))
    samples = slices[:, :: stride[0], :: stride[1], :: stride[2]].transpose(0, 1, 2, 3, 5, 6, 7, 4)
    a = np.ascontiguousarray(samples).reshape(-1, np.prod(kernel) * c)
    kernel = np.ascontiguousarray(w.transpose(2, 3, 4, 1, 0)).reshape(-1, w.shape[0])
    out = a @ kernel
    out += b
    if activation:
        out *= expit(out)
    return out.reshape(*samples.shape[:4], -1)


class Network:
    def __init__(self, weights):
        self.ws = weights
        self.cache = {}
        self.coords = weights["coords"].transpose(0, 2, 3, 4, 1)
        self.plane = weights["plane"]

    def params(self, name, bn=False):
        # Fold frozen running statistics and affine norm parameters into each convolution.
        if name in self.cache:
            return self.cache[name]
        w = self.ws[name + ".weight"]
        b = self.ws.get(name + ".bias", np.zeros(w.shape[0], dtype=np.float32))
        if bn:
            prefix = name[:-1] + str(int(name[-1]) + 1) + "."
            scale = self.ws[prefix + "weight"] / np.sqrt(self.ws[prefix + "running_var"] + 1e-5)
            w = w * scale[:, None, None, None, None]
            b = (b - self.ws[prefix + "running_mean"]) * scale + self.ws[prefix + "bias"]
        self.cache[name] = w, b
        return w, b

    def block(self, x, name):
        a = conv(x, *self.params(name + ".layers.0.0", True))
        y = conv(a, *self.params(name + ".layers.1", True), activation=False)
        y += x
        y *= expit(y)
        return y

    def stage(self, x, name, stride=(1, 1, 1)):
        x = conv(x, *self.params(name + ".0.0", True), stride=stride)
        return self.block(x, name + ".1")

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
        judge = conv(z, *self.params("judge.0", True), padding=(1, 0, 0))
        score = conv(judge, *self.params("judge.3")).mean((1, 2, 3, 4))
        r = self.stage(up(y, z), "up")
        logits = conv(self.stage(up(x, r), "out"), *self.params("out.2"))
        return logits[:, 4:-4].reshape(len(b), logits.shape[1] - 8, -1), score
