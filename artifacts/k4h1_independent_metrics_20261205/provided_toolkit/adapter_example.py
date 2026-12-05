"""Runnable synthetic DEMO ONLY. Replace with your real model/checkpoint/data."""
import numpy as np
import torch
from registration_metrics import InferencePair, prepare_grayscale


class ToyMatcher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 2, 3, padding=1, bias=False)
        self.register_buffer('points', torch.tensor(
            [[32., 32.], [128., 32.], [224., 32.], [32., 128.],
             [128., 128.], [224., 128.], [32., 224.], [128., 224.], [224., 224.]]))

    def forward(self, inputs):
        a, b = self.conv(inputs['image0']), self.conv(inputs['image1'])
        p = self.points + (a.mean() + b.mean()) * 0
        return p, p.clone(), torch.ones(len(p), device=p.device)


def forward_fn(model, inputs):
    # For a real network: execute full native matching/fine refinement, convert
    # all output coordinates to original 256x256 (x,y), keep continuous floats.
    # Return native pre-common-RANSAC matches; native confidence selection stays.
    return model(inputs)


def build(config, device):
    rng = np.random.default_rng(20261125)
    samples = [InferencePair(f'demo_{i:02d}',
        rng.integers(0, 256, (256, 256), dtype=np.uint8),
        rng.integers(0, 256, (256, 256), dtype=np.uint8)) for i in range(24)]
    model = ToyMatcher().to(device)
    return dict(model=model, samples=samples, prepare_inputs=prepare_grayscale,
        forward_fn=forward_fn, opaque_ops_present=False, opaque_specs=(),
        metadata=dict(demo_only=True, precision='FP32', checkpoint=None))
