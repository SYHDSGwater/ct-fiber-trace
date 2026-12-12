"""Numerical equivalence check between portable and training-time networks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ctfiber import learned
from ctfiber.example import phantom
from architecture import Net


def verify(file):
    torch.set_num_threads(2)
    portable = learned.portable(file)
    train = Net()
    saved = train.state_dict()
    for key in saved:
        if not key.endswith("num_batches_tracked"):
            saved[key] = torch.from_numpy(portable.ws[key])
    train.load_state_dict(saved, strict=True)
    train.eval()
    phantom_image, cases = phantom()
    stack = [learned.crop(phantom_image, *c.endpoints)[0] for c in cases]
    stack.append(np.random.default_rng(300).standard_normal(stack[0].shape, dtype=np.float32))
    x = np.stack(stack)
    with torch.inference_mode():
        _, a, score = train(torch.from_numpy(x))
    actual, judge = portable(x)

    def means(logits):
        return softmax(logits / 0.8, axis=-1) @ portable.plane

    merged, ref = means(actual), means(a.numpy())
    np.testing.assert_allclose(merged, ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(judge, score.numpy(), rtol=1e-4, atol=1e-4)
    print("Max coordinate difference (normalized)", np.max(np.abs(merged - ref)))
    print("Max link logit difference", np.max(np.abs(score.numpy() - judge)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=learned.WEIGHTS)
    verify(parser.parse_args().weights)
