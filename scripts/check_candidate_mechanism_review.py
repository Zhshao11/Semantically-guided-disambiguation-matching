"""Run only synthetic review/regression suites with hard no-data/no-optimizer guards."""
import io
import json
import os
from pathlib import Path
import sys


OUTPUT=Path('artifacts/candidate_mechanism_review_20261205')


def main():
    import cv2
    import torch
    import pytest
    OUTPUT.mkdir(exist_ok=True,parents=True)
    counters=dict(image_open_attempts=0,image_decoder_attempts=0,disk_weight_load_attempts=0,
                  optimizer_construction_attempts=0,synthetic_memory_reloads=0,synthetic_backward_calls=0)
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0]))
            if p.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff','.bmp','.pt','.pth']:
                mode=args[1] if len(args)>1 else 'r'
                if mode is None or 'r' in str(mode):
                    kind='image_open_attempts' if p.suffix.lower() not in ['.pt','.pth'] else 'disk_weight_load_attempts'
                    counters[kind]+=1
                    raise PermissionError('Real images/disk weights forbidden in synthetic mechanism review')
    sys.addaudithook(audit)
    def forbidden(kind):
        def fail(*a,**kw):
            counters[kind]+=1
            raise PermissionError(kind+' forbidden')
        return fail
    torch.optim.Optimizer.__init__=forbidden('optimizer_construction_attempts')
    cv2.imread=forbidden('image_decoder_attempts')
    original_load=torch.load
    def memory_only_load(file,*a,**kw):
        if not isinstance(file,io.BytesIO):
            return forbidden('disk_weight_load_attempts')(file,*a,**kw)
        counters['synthetic_memory_reloads']+=1
        return original_load(file,*a,**kw)
    torch.load=memory_only_load
    original_backward=torch.Tensor.backward
    def backward(self,*a,**kw):
        counters['synthetic_backward_calls']+=1
        return original_backward(self,*a,**kw)
    torch.Tensor.backward=backward
    suites=['tests/test_candidate_mechanism_checkpoints.py','tests/test_candidate_mechanisms.py',
            'tests/test_b3_active_eligibility.py','tests/test_module_v3_protocol.py']
    code=pytest.main([*suites,'-q','--disable-warnings','--junitxml='+str(OUTPUT/'synthetic_junit.xml')])
    import test_candidate_mechanism_checkpoints as new_tests
    (OUTPUT/'mechanism_evidence.json').write_text(json.dumps(new_tests.EVIDENCE,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    for method, example in new_tests.CHECKPOINT_EXAMPLES.items():
        (OUTPUT/('synthetic_checkpoints_'+method+'.json')).write_text(json.dumps(example,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (OUTPUT/'guard_receipt.json').write_text(json.dumps(dict(exit_code=code,counters=counters,
        training=False,real_validation=False,real_test=False,timing=False,optimizer_updates=0,
        synthetic_fixture_state='fixed preset model parameters, never trained or stepped; memory-only save/reload',
        permitted_backward='synthetic no-update losses only',base_rebuild=False,initialization_exposure_audit_repeated=False),indent=2)+'\n')
    if code:raise SystemExit(code)
    assert not any(counters[k] for k in ['image_open_attempts','image_decoder_attempts','disk_weight_load_attempts','optimizer_construction_attempts'])


if __name__=='__main__':main()
