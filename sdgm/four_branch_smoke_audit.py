"""Bounded-update accounting and skip checks; no model or loss math changes."""
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch


@dataclass
class SmokeProgress:
    loops: int = 0
    actual_updates: int = 0
    natural_skips: int = 0

    def advance(self, skipped):
        self.loops += 1
        self.actual_updates += int(not skipped)
        self.natural_skips += int(skipped)
        assert self.loops == self.actual_updates+self.natural_skips

    def state_dict(self):
        return asdict(self)


def has_supervision(detail, config):
    """Zero-valued supervised loss is not an unsupervised batch."""
    selection = detail['supervised_queries'] > 0 and any(config[key] > 0 for key in
        ['auxiliary_weight','initial_selection_weight','final_selection_weight'])
    geometry = config['geometry_weight'] > 0 and bool(detail['branch_assignment'].any())
    distillation = config['distillation_weight'] > 0 and detail['distillation_log']['samples'] > 0
    return selection or geometry or distillation


def audited_step(loss, detail, parameters, optimizer, loss_config, progress, clip, gradient_check=None):
    """Caller clears gradients before forward. Never step without supervision."""
    eligible = has_supervision(detail, loss_config)
    norm = None
    if eligible:
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite smoke loss')
        loss.backward()
        if gradient_check is not None:
            gradient_check()
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True))
        optimizer.step()
    progress.advance(not eligible)
    return dict(skipped=not eligible,gradient_norm_before_clip=norm,**progress.state_dict())


def object_digest(value):
    digest = hashlib.sha256()
    def update(item):
        if isinstance(item,torch.Tensor):
            array = item.detach().cpu().contiguous().numpy()
            digest.update(str((array.dtype,array.shape)).encode());digest.update(array.tobytes())
        elif isinstance(item,np.ndarray):
            digest.update(str((item.dtype,item.shape)).encode());digest.update(item.tobytes())
        elif isinstance(item,dict):
            for key in sorted(item,key=repr):update(key);update(item[key])
        elif isinstance(item,(tuple,list)):
            digest.update(type(item).__name__.encode())
            for entry in item:update(entry)
        else:
            digest.update(repr(item).encode())
    update(value)
    return digest.hexdigest()


def compare_states(first, second, atol, rtol):
    maximum = 0.
    def compare(a,b):
        nonlocal maximum
        if isinstance(a,torch.Tensor):
            a,b = a.detach().cpu(),b.detach().cpu()
            if a.is_floating_point():
                torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
                if a.numel():maximum=max(maximum,float((a-b).abs().max()))
            else:assert torch.equal(a,b)
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for key in a:compare(a[key],b[key])
        elif isinstance(a,(tuple,list)):
            assert len(a)==len(b)
            for x,y in zip(a,b):compare(x,y)
        else:assert a==b
    compare(first,second)
    return dict(passed=True,atol=atol,rtol=rtol,max_absolute_difference=maximum,
                bitwise=object_digest(first)==object_digest(second),
                claim='tolerance comparison; CUDA backward/resume bitwise agreement is not guaranteed')
