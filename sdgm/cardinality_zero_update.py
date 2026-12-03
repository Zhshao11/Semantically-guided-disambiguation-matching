"""Observations and fail-closed guards for the real K4/H1 zero-update check."""
from pathlib import Path

import torch

from .cardinality_control import sha256
from .four_branch_geometry import project


def validate_check(config):
    if config['training_authorized'] or config['optimizer_updates']!=0:
        raise ValueError('Only zero-update authorization is accepted')
    policy=config['sample_policy']
    if policy['split']!='train' or policy['families']!=8 or policy['pairs_per_family']!=1 or policy['batch_size']!=2:
        raise ValueError('This check is locked to8 train pairs /4 batches')


def verify_sources(files):
    missing=[str(path) for path in files if not Path(path).is_file()]
    if missing:raise FileNotFoundError('Required frozen sources missing: '+', '.join(missing))
    actual={str(path):sha256(path) for path in files}
    bad=[str(path) for path,digest in files.items() if actual[str(path)]!=digest]
    if bad:raise ValueError('Required source SHA mismatch: '+', '.join(bad))
    return actual


class TrainOnlyAccess:
    def __init__(self,family_root):
        self.family_root=Path(family_root).resolve();self.allowed_images=set();self.opened_images=set();self.opened_metadata=set();self.denied=[]

    def check(self,path):
        path=Path(path).resolve();text=str(path)
        image=path.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff']
        forbidden=path.name in ['native256_val.jsonl','native256_test.jsonl','sample_manifest.jsonl','sample_assignments.csv','family_splits.csv','families.jsonl']
        if self.family_root in path.parents and path.name not in ['freeze_receipt.json','native256_train.jsonl']:forbidden=True
        if image and text not in self.allowed_images:forbidden=True
        if forbidden:
            self.denied.append(text);raise RuntimeError('Forbidden development/sealed/unselected read: '+text)
        if image:self.opened_images.add(text)
        if self.family_root in path.parents:self.opened_metadata.add(text)


def strict_state_load(module,state):
    module.load_state_dict(state,strict=True)
    current=module.state_dict()
    if set(current)!=set(state):raise ValueError('State keys differ')
    for name,value in current.items():
        reference=state[name]
        if value.dtype!=reference.dtype or value.shape!=reference.shape or not torch.equal(value.detach().cpu(),reference.detach().cpu()):
            raise ValueError('Loaded value differs from reference: '+name)


@torch.no_grad()
def single_projection_diagnostics(output,index,gt,controls,valid):
    if output['affine_hard'].shape[1]!=1:raise ValueError('Expected one actual hypothesis')
    xy=controls[index:index+1].double();keep=valid[index]
    truth=project(gt[index:index+1,:2].double()[:,None],xy)[0,0]
    projections={}
    for name in ['soft','hard']:
        ok=bool(output[name+'_valid'][index,0])
        coordinates=project(output['affine_'+name][index:index+1].double(),xy)[0,0]
        projections[name]=coordinates
        projections[name+'_rmse']=float((coordinates[keep]-truth[keep]).square().sum(-1).mean().sqrt()) if ok and keep.any() else None
    both=bool(output['soft_valid'][index,0] and output['hard_valid'][index,0])
    gap=(projections['soft']-projections['hard']).norm(dim=-1)
    return dict(valid_controls=int(keep.sum()),soft_GT_RMSE_px=projections['soft_rmse'],hard_GT_RMSE_px=projections['hard_rmse'],
                soft_hard_RMSE_px=float(gap[keep].square().mean().sqrt()) if both and keep.any() else None,
                soft_hard_point_median_px=float(gap[keep].median()) if both and keep.any() else None,
                soft_hard_point_P90_px=float(gap[keep].quantile(.9)) if both and keep.any() else None,
                missing_reason=None if both and keep.any() else 'invalid_transform_or_empty_common_domain')
