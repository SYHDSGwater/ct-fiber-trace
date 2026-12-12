"""Optional CPU transfer reference using the historical S1A/SD2 model and Villa tracer.

This tests the published network with a memory-mapped prediction array.
Results measure transfer to a separate collection of legacy annotations.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import sys
import numpy as np
import torch
import torch.nn.functional as F

from prepare_villa import prepare

SD2 = "s1a_128_2_single_8x8_20260728_094259_best_25_9k.pt"
SHA256 = "2528a46e38844c06e591084f1dc1af9442ccb45a17aae9b2a68441e6028bbdd6"


def setup(root):
    prepare(root)
    sys.path[:0] = [str(root.resolve()), str((root / "vesuvius/src").resolve())]
    import trace2cp_subset

    return trace2cp_subset


def make_model():
    from vesuvius.neural_tracing.nets.vesuvius_unet3d import Vesuvius3dUnetModel

    config = dict(
        features_per_stage=[16, 32, 64, 128, 256],
        strides=[[1] * 3] + [[2] * 3 for _ in range(4)],
        time_emb_dim=0,
        squeeze_excitation=False,
        decoder_upsample_mode="pixelshuffle",
        keep_inactive_deep_supervision_layers=False,
        normalization="batch",
        output_stride=1,
    )
    # Same unconditioned backbone and sigmoid as fiber_trace_3d/model.py.
    return Vesuvius3dUnetModel(1, 7, {"model_config": config})


def load_sd2(weights: Path):
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Invalid SD2 weights")
    payload = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    state = payload["model"]
    model = make_model()
    model.load_state_dict({k.removeprefix("net."): v for k, v in state.items()}, strict=True)
    return model.eval().to(memory_format=torch.channels_last_3d)


class ArrayField:
    device = torch.device("cpu")

    def __init__(self, values):
        from vesuvius.neural_tracing.fiber_trace_3d.prediction import (
            decode_grouped_direction_presence,
        )

        self.decode = decode_grouped_direction_presence
        self.values = values
        self.upper = torch.tensor(values.shape[1:], dtype=torch.float32) - 1

    def sample_point_choices_torch(self, points_zyx, *, progress_label=None):
        points = torch.as_tensor(points_zyx, dtype=torch.float32)
        inside = ((points >= 0) & (points <= self.upper)).all(dim=1)
        grid = (points * 2 / self.upper - 1).flip(-1)
        samples = F.grid_sample(
            self.values[None],
            grid.reshape(1, -1, 1, 1, 3),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        values = samples[0, :, :, 0, 0].T.contiguous()
        direction, presence, ok = self.decode(values)
        return direction, presence, ok & inside[:, None]


@torch.inference_mode()
def run_pair(api, field, p, q, *, beam=8, smoothness=2.0):
    cfg = api.NativeTrace2CpConfig(
        smoothness_tangent_weight=None,
        smoothness_normal_weight=None,
        cumulative_smoothness_tangent_weight=0.0,
        smoothness_weight=smoothness,
        beam_width=beam,
    )
    p, q = (np.asarray(x, np.float32) for x in (p, q))
    direction = (q - p) / np.linalg.norm(q - p)
    return api.trace_native_3d_pair(
        field,
        start_zyx=p,
        target_zyx=q,
        forward_initial_direction_zyx=direction,
        reverse_initial_direction_zyx=-direction,
        cfg=cfg,
    )
