"""Prepared fixed5000 endpoint evaluation; locked false authorization by default."""
import argparse
import json
from pathlib import Path

import torch

from scripts.train_cardinality_1x1 import evaluate
from scripts.train_cardinality_4x1 import Runtime


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/cardinality_4x1_20261203.json');args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if not cfg.get('development_evaluation_authorized',False):
        raise PermissionError('Full development evaluation has not been authorized')
    # Fixed endpoint only, no checkpoint selection and no optimizer construction.
    checkpoint=Path(cfg['output'])/'endpoint_5000.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['progress']['actual_updates']==5000
    expected=dict(state['config']);actual=dict(cfg)
    for key in ['training_authorized','development_evaluation_authorized']:
        expected.pop(key,None);actual.pop(key,None)
    assert expected==actual
    runtime=Runtime(cfg)
    runtime.wrapper.generator.load_state_dict(state['model']['generator'],strict=True)
    runtime.wrapper.semantics.sar_adapter.load_state_dict(state['model']['sar_adapter'],strict=True)
    runtime.wrapper.requires_grad_(False).eval()
    destination=Path(cfg['output'])/'standalone_endpoint_evaluation'
    destination.mkdir(exist_ok=False)
    evaluate(runtime,destination,'val',5000,fine=True)


if __name__=='__main__':main()
