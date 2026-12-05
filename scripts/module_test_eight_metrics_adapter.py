"""Unchanged no-teacher epoch4 deployments for the independent metric toolkit.

No reference in prediction inputs. Same native endpoint/eligibility export used
in training validation; the supplied core alone performs final common geometry.
"""
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from sdgm.module_protocol import ProtocolBundle,canonical,digest
from sdgm.no_teacher_mechanism_scratch import NoTeacherMechanismScratch
from sdgm.module_method_adapter import extract_for_common_fit
from sdgm.cardinality_control import native_grid_identity
from sdgm.four_branch_smoke_audit import object_digest
from scripts.run_k4h1_scratch import initialize

_MODEL=None
_AUDIT=None


def forbid_optimizer(*args,**kwargs):
    raise PermissionError('No optimizer construction in fixed evaluation')


def prepare_inputs(pair,device):
    from registration_metrics import prepare_grayscale
    t=prepare_grayscale(pair,device)
    return dict(image0=t['image0'],image1=t['image1'],valid0=t['mask0'][None],valid1=t['mask1'][None],pair_names=[pair.pair_id])


def export_native(model,inputs):
    # Exact original deployed extraction, no public fit or reference argument.
    item=model.predict_item(inputs);ids=native_grid_identity(item['raw'])
    packet=extract_for_common_fit(model.tag,item['output'],item['raw'],item['active'],item['local'],0,
        ids['source_ids'][0].cpu().tolist(),ids['candidate_ids'][0].cpu().tolist(),
        model.locator,item['maps'],item['source_support'],item['target_support'],model.config['foundation'])
    packet.validate()
    return packet


@torch.inference_mode()
def forward_fn(model,inputs):
    if set(inputs)!={'image0','image1','valid0','valid1','pair_names'}:
        raise ValueError('Prediction accepts image/support/identity only, no reference')
    packet=export_native(model,inputs)
    valid=np.asarray(packet.eligible,bool)
    # The kit has no native eligibility argument. Export only genuinely eligible
    # native rows, then let its unchanged public validity filter define I.
    return packet.source_xy[valid],packet.target_xy[valid],packet.scores[valid]


def load_deployment(config,device,phase):
    global _MODEL,_AUDIT
    source=Path(config['source_run']);path=source/'epoch04.pt'
    if digest(path)!=config['checkpoint_sha256'] or digest(source/'locked_config.json')!=config['source_config_sha256']:
        raise ValueError('Fixed checkpoint or source config differs')
    sel=json.loads((source/'selection.json').read_text())
    if sel['selected_file']!='epoch04.pt' or sel['selected_file_sha256']!=config['checkpoint_sha256'] or sel['best']['epoch']!=4:
        raise ValueError('Not the previously selected epoch4')
    c=json.loads((source/'locked_config.json').read_text());initialize(c)
    torch.optim.Optimizer.__init__=forbid_optimizer
    saved=torch.load(path,map_location='cpu',weights_only=False)
    model=NoTeacherMechanismScratch(c).to(device);model.load_state_dict(saved['model'],strict=True);del saved;model.eval()
    before=object_digest(model.state_dict())
    if before!=config['model_state_digest']:raise ValueError('Model state differs from selected deployment')
    bundle=ProtocolBundle(config['frozen_package'])
    if canonical(bundle.hashes)!=config['data_package_hash']:raise ValueError('Frozen data package differs')
    fixed=json.loads(Path(config['resource_manifest']).read_text())
    if digest(config['resource_manifest'])!=config['resource_manifest_sha256']:raise ValueError('Resource list differs')
    if digest(config['test_plan'])!=config['test_plan_sha256']:raise ValueError('Test plan differs')
    from registration_metrics import __file__ as core_file
    if digest(core_file)!=config['tool_core_sha256']:raise ValueError('Metric core differs')
    records=fixed['samples'] if phase=='resources' else bundle.roles['module_test']
    dataset=Path(config['dataset_root']).resolve()
    allowed={str((dataset/r[side+'_path']).resolve()) for r in records for side in ['optical','sar']}
    if len(allowed)!=2*len(records):raise ValueError('Unexpected repeated input path')
    accessed=set()
    def io_guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0]))
            if p.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff']:
                if str(p.resolve()) not in allowed:raise PermissionError('Image outside this phase frozen whitelist')
                accessed.add(str(p.resolve()))
    sys.addaudithook(io_guard)
    _MODEL=model
    _AUDIT=dict(phase=phase,method=model.tag,checkpoint_sha256=config['checkpoint_sha256'],
        model_state_digest_before=before,source_selection_sha256=digest(source/'selection.json'),source_config_sha256=digest(source/'locked_config.json'),
        resource_manifest_sha256=config['resource_manifest_sha256'],test_plan_sha256=config['test_plan_sha256'],
        optimizer_constructed=False,training=False,teacher=False)
    return model,bundle,fixed,accessed


def load_pair(record,reference,dataset):
    from registration_metrics import InferencePair,reference_support
    images=[]
    for side in ['optical','sar']:
        path=(Path(dataset)/record[side+'_path']).resolve()
        if digest(path)!=record[side+'_sha256']:raise ValueError('Frozen input SHA differs '+record['pair_id'])
        image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        if image is None or image.shape!=(256,256) or image.dtype!=np.uint8:raise ValueError('Expected native256 uint8 grayscale')
        images.append(image)
    # Freeze-task construction outside inference/timing. No matrix in pair.
    sar=cv2.warpAffine(images[1],np.asarray(reference,np.float64),(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    m0,m1=reference_support(reference)
    return InferencePair(record['pair_id'],images[0],sar,m0,m1)


def build(config,device):
    global _AUDIT
    model,bundle,fixed,accessed=load_deployment(config,device,'resources')
    roles={r['pair_id']:r for r in bundle.roles['module_val']}
    for r in fixed['samples']:
        if r['pair_id'] not in roles or r['A_forward']!=bundle.saved_instance('module_val',r['pair_id'])['A_forward']:
            raise ValueError('Resources must be unchanged module_val instances')
    samples=[load_pair(r,r['A_forward'],config['dataset_root']) for r in fixed['samples']]
    if [s.pair_id for s in samples]!=fixed['pair_ids']:raise ValueError('Fixed resource order differs')
    _AUDIT.update(input_files=sorted(accessed),input_file_count=len(accessed),module_test_images_read=False)
    return dict(model=model,samples=samples,prepare_inputs=prepare_inputs,forward_fn=forward_fn,
        opaque_ops_present=False,opaque_specs=(),metadata=dict(demo_only=False,method=config['method'],selected_epoch=4,
            checkpoint_sha256=config['checkpoint_sha256'],source_config_sha256=config['source_config_sha256'],
            resources_role='module_val',resource_manifest_sha256=config['resource_manifest_sha256'],
            inference='same predict_item + native eligibility/export as epoch4 validation; no reference in inputs',
            public_geometry='independent supplied common_affine_output, outside native forward',
            precision=config['precision'],teacher=False,configuration_unchanged=True,
            arithmetic_audit='Native PyTorch conv/GEMM/attention only; no custom opaque CUDA kernels. Native QR/SVD, grid_sample, normalization, interpolation, indexing, transfers and NumPy/OpenCV geometry are outside agreed major-arithmetic FLOPs scope.'))


def state_audit(output,accessed=None):
    after=object_digest(_MODEL.state_dict())
    if after!=_AUDIT['model_state_digest_before'] or any(m.training for m in _MODEL.modules()) or any(p.grad is not None for p in _MODEL.parameters()):
        raise RuntimeError('Inference changed parameters/buffers/modes/gradients')
    audit=dict(_AUDIT,model_state_digest_after=after,parameters_buffers_unchanged=True,all_eval=True,all_gradients_none=True)
    if accessed is not None:audit.update(input_files=sorted(accessed),input_file_count=len(accessed))
    Path(output).write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
