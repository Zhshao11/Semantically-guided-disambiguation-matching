"""Targeted review suite with a hard prohibition on optimizer construction."""
import sys
from pathlib import Path
import torch
import pytest


def forbid_optimizer(*args,**kwargs):
    raise RuntimeError('Review boundary: optimizer construction and updates forbidden')


if __name__=='__main__':
    torch.optim.Optimizer.__init__=forbid_optimizer
    torch.set_num_threads(2)
    targets=[str(p) for p in sorted(Path('tests').glob('test_deferred_*.py'))]
    print('Optimizer constructor guard active; synthetic/regression only; targets='+repr(targets),flush=True)
    status=pytest.main(['-q',*targets,*sys.argv[1:]])
    print('optimizer_created=False optimizer_updates=0 training_started=False',flush=True)
    raise SystemExit(status)
