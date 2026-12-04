"""Only explicit synthetic suites, with global dataset-image/weight/optimizer guards."""
import json
import os
from pathlib import Path
import sys


def main():
    import cv2
    import torch
    import pytest
    output = Path('artifacts/candidate_module_v3_20261204')
    counts = dict(dataset_image_open_attempts=0, decoder_attempts=0,
                  optimizer_construction_attempts=0, weight_load_attempts=0, synthetic_backward_calls=0)
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0]))
            if p.suffix.lower() in ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp']:
                counts['dataset_image_open_attempts'] += 1
                raise PermissionError('All dataset image opens forbidden in synthetic suite')
    sys.addaudithook(audit)
    def forbidden(kind):
        def fail(*a, **kw):
            counts[kind] += 1
            raise PermissionError('Forbidden in synthetic suite: '+kind)
        return fail
    torch.optim.Optimizer.__init__ = forbidden('optimizer_construction_attempts')
    torch.load = forbidden('weight_load_attempts')
    cv2.imread = forbidden('decoder_attempts')
    real_backward = torch.Tensor.backward
    def backward(self, *a, **kw):
        counts['synthetic_backward_calls'] += 1
        return real_backward(self, *a, **kw)
    torch.Tensor.backward = backward
    code = pytest.main(['tests/test_module_v3_protocol.py', 'tests/test_candidate_mechanisms.py',
                        'tests/test_b3_active_eligibility.py', '-q', '--disable-warnings',
                        '--junitxml='+str(output/'synthetic_junit.xml')])
    (output/'synthetic_guard_receipt.json').write_text(json.dumps(dict(exit_code=code, counts=counts,
        scope='Only in-memory synthetic arrays/tensors; no dataset images, learned weights, optimizer or updates',
        real_forwards=0, real_backwards=0, parameter_updates=0, training=False, evaluation=False, timing=False), indent=2)+'\n')
    if code:
        raise SystemExit(code)
    assert not any(counts[k] for k in ['dataset_image_open_attempts', 'decoder_attempts', 'optimizer_construction_attempts', 'weight_load_attempts'])


if __name__ == '__main__':
    main()
