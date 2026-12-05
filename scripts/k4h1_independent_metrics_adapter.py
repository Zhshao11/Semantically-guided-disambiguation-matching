"""Exact historical full K4/H1 deployment adapter for the supplied metric kit.

No reference transform enters forward. Load only the previously selected full
checkpoint and its original fixed public teacher. No train/loss/optimizer.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

_MODEL=None
_AUDIT=None


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def prepare_inputs(pair,device):
    from registration_metrics import prepare_grayscale
    t=prepare_grayscale(pair,device)
    return dict(image0=t['image0'],image1=t['image1'],valid0=t['mask0'][None],valid1=t['mask1'][None],pair_ids=[pair.pair_id])


def forward_fn(model,inputs):
    prediction=model.predict_tensors(inputs['image0'],inputs['image1'],inputs['valid0'],inputs['valid1'],inputs['pair_ids'])
    source,target,confidence,native=model.native_correspondences(prediction)
    return source,target,confidence  # actual native-selected endpoints, no public RANSAC here.


def build(config,device):
    global _MODEL,_AUDIT
    import cv2
    import numpy as np
    import torch
    from registration_metrics import InferencePair,reference_support
    root=Path(config['historical_root']).resolve();sys.path.insert(0,str(root));os.chdir(root)
    if sha(root/'execution_source.json')!=config['historical_source_manifest_sha256']:
        raise ValueError('Historical execution manifest changed')
    manifest=json.loads((root/'execution_source.json').read_text())
    for p,expected in manifest['files'].items():
        if sha(root/p)!=expected:raise ValueError('Historical source/config differs: '+p)
    cfg=json.loads((root/'runs/full/locked_config.json').read_text())
    checkpoint=root/'runs/full/best.pt'
    if sha(checkpoint)!=config['checkpoint_sha256']:raise ValueError('Selected checkpoint changed')
    selection=json.loads((root/'runs/full/best_selection.json').read_text())
    if selection['epoch']!=27 or selection['checkpoint_sha256']!=config['checkpoint_sha256']:
        raise ValueError('Not the selected historical epoch27')
    if sha(config['fixed24_manifest'])!=config['fixed24_sha256']:raise ValueError('Resource input manifest differs')
    fixed=json.loads(Path(config['fixed24_manifest']).read_text())
    from scripts.run_k4h1_scratch import initialize,load_state
    from sdgm.k4h1_scratch import ScratchK4H1
    from sdgm.four_branch_smoke_audit import object_digest
    # Preserve historical numerical convention, in addition to toolkit settings.
    initialize(cfg)
    torch.optim.Optimizer.__init__=lambda *a,**k:(_ for _ in ()).throw(PermissionError('Optimizer forbidden in resource measurement'))
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if saved['identity']['config_hash']!=config['historical_config_hash']:raise ValueError('Wrong training config identity')
    model=ScratchK4H1(cfg).to(device);load_state(model,saved['model']);del saved;model.eval()
    before=object_digest(model.state_dict())
    dataset=Path(cfg['dataset_root']).resolve()
    allowed={str((dataset/r[k]).resolve()) for r in fixed['samples'] for k in ['optical_path','sar_path']}
    accessed=set()
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0]))
            if p.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff']:
                if str(p.resolve()) not in allowed:raise PermissionError('Image outside fixed24 official-val resource list')
                accessed.add(str(p.resolve()))
    sys.addaudithook(guard)
    samples=[]
    for r in fixed['samples']:
        images=[]
        for side in ['optical','sar']:
            path=(dataset/r[side+'_path']).resolve()
            if not path.is_relative_to(dataset) or sha(path)!=r[side+'_sha256']:raise ValueError('Input image identity differs')
            image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            if image is None or image.shape!=(256,256) or image.dtype!=np.uint8:raise ValueError('Expected gray uint8 native256')
            images.append(image)
        matrix=np.asarray(r['A_forward'],np.float64)
        sar=cv2.warpAffine(images[1],matrix,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        mask0,mask1=reference_support(matrix)
        samples.append(InferencePair(r['pair_id'],images[0],sar,mask0,mask1))
    if [s.pair_id for s in samples]!=fixed['pair_ids']:raise ValueError('Wrong fixed24 order')
    _MODEL=model
    _AUDIT=dict(model_state_digest_before=before,checkpoint_sha256=config['checkpoint_sha256'],
        fixed24_sha256=config['fixed24_sha256'],input_file_count=len(accessed),
        accessed_files=sorted(accessed),dataset_root=str(dataset),optimizer_constructed=False,
        no_test_images_read=True,training=False)
    return dict(model=model,samples=samples,prepare_inputs=prepare_inputs,forward_fn=forward_fn,
        opaque_ops_present=False,opaque_specs=(),
        metadata=dict(demo_only=False,precision='FP32, noAMP/noTF32, historical cuDNN deterministic; float64 internal affine',
            checkpoint=str(checkpoint),checkpoint_sha256=config['checkpoint_sha256'],selected_epoch=27,
            sample_manifest=config['fixed24_manifest'],sample_manifest_sha256=config['fixed24_sha256'],
            native_thresholds=cfg['foundation'],
            includes='structure encoder + actual A/R candidate banks + public frozen DINO + SAR semantic adapter + K4H1 + actual locator + native singleton selector',
            source='unchanged historical full deployment; no no-teacher/module B0-B3 model substituted',
            preprocessing='each call CPU uint8/255 and H2D; teacher historical explicit x255 and native public preprocessing',
            reference_is_input=False,
            arithmetic_audit='no custom opaque CUDA ops; native torch conv/matmul/SDPA visible; xFormers explicitly disabled by historical loader; grid_sample/normalization/interpolation/indexing and QR/SVD/CPU geometric solver arithmetic not counted by agreed major-arithmetic convention',
            plan_sha256='6a982d8af5b6c186b2224a6c521faf87d50c19864a8606947f32e8f2173d4caf'))


def post_measure_audit(output):
    import torch
    from sdgm.four_branch_smoke_audit import object_digest
    after=object_digest(_MODEL.state_dict())
    if after!=_AUDIT['model_state_digest_before']:raise RuntimeError('Measurement changed model parameters or buffers')
    if any(m.training for m in _MODEL.modules()) or any(p.grad is not None for p in _MODEL.parameters()):
        raise RuntimeError('Wrong inference mode or unexpected gradients')
    audit=dict(_AUDIT,model_state_digest_after=after,parameters_buffers_unchanged=True,all_eval=True,all_gradients_none=True,
        torch_version=torch.__version__,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    Path(output).write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
