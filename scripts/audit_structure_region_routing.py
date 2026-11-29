"""Synthetic numerical/interface review only: backward, zero parameter updates.

No optimizer, dataset reader, training loop or model checkpoint is created.
The historical training-logit scale receipt is read solely to validate bounds.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from sdgm.continuation_diagnostics import state_digest
from sdgm.io import save_json
from sdgm.region_routing_config import load_region_config,build_region_variants
from sdgm.structure_region_routing import retrieval_mass_loss


def norm(parameters):
    values=[p.grad for p in parameters]
    if not values or any(v is None or not torch.isfinite(v).all() for v in values):
        raise AssertionError('Missing/nonfinite regional-path gradient')
    value=float(torch.sqrt(sum(v.detach().double().square().sum() for v in values)))
    if value<=0:raise AssertionError('No effective gradient')
    return value


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/structure_region_routing.json')
    p.add_argument('--output');args=p.parse_args();cfg=load_region_config(args.config)
    torch.set_num_threads(4);torch.manual_seed(cfg['audit_seed'])
    modules=build_region_variants(cfg);out=Path(args.output or cfg['audit_output'])
    if out.exists():raise FileExistsError('Use a new numerical-review output, never overwrite evidence')
    o=torch.randn(2,128,32,32,requires_grad=True);s=torch.randn(2,128,32,32,requires_grad=True)
    axis=torch.linspace(0,31,12).round();y,x=torch.meshgrid(axis,axis,indexing='ij')
    source=(torch.stack([x,y],-1).reshape(-1,2)*8+3.5)[None].expand(2,-1,-1).clone()
    ty,tx=torch.meshgrid(torch.arange(32)*8+3.5,torch.arange(32)*8+3.5,indexing='ij')
    targets=torch.stack([tx,ty],-1).reshape(-1,2)
    source_index=(y.long()*32+x.long()).reshape(-1)
    queries=F.normalize(o.detach(),dim=1).flatten(2).index_select(2,source_index).transpose(1,2)
    scores=(torch.bmm(queries,F.normalize(s.detach(),dim=1).flatten(2))/.1).requires_grad_()
    mo=torch.ones(2,32,32,dtype=torch.bool);ms=torch.ones_like(mo)
    mo[0,:2]=False;ms[0,4:10,7:11]=False;ms[1]=False
    # Synthetic identity labels exist only as masks consumed by the loss.
    positive=(source[:,:,None]-targets[None,None]).square().sum(-1)<=8**2
    positive&=ms.flatten(1)[:,None]
    supervised=torch.ones(2,144,dtype=torch.bool)
    checks={}
    for name,module in modules.items():
        before=state_digest(module.state_dict())
        result=module(o,s,source,mo,ms,scores)
        loss,status=retrieval_mass_loss(result,positive,supervised);loss.backward()
        gradients=dict(phi_optical=norm(module.optical.phi.parameters()),phi_sar=norm(module.sar.phi.parameters()),
            compatibility_optical=norm(module.compatibility_o.parameters()),compatibility_sar=norm(module.compatibility_s.parameters()),
            raw_strength=norm([module.raw_strength]))
        if module.learn_content:
            gradients.update(content_optical=norm(module.optical.assignment.parameters()),content_sar=norm(module.sar.assignment.parameters()))
        after=state_digest(module.state_dict());assert before==after
        assert o.grad is None and s.grad is None and scores.grad is None
        checks[name]=dict(parameter_count=sum(p.numel() for p in module.parameters()),parameter_hash_before=before,parameter_hash_after=after,
            optimizer_steps=0,parameter_updates=0,valid_queries=status['valid_queries'],synthetic_loss=float(loss.detach()),
            alpha=float(result['alpha'].detach()),alpha_max=float(result['alpha_max']),max_abs_bias=float(result['routing_bias'].detach().abs().max()),
            gradient_norms=gradients,optical_empty_slots=result['optical_regions']['empty_slots'].tolist(),sar_empty_slots=result['sar_regions']['empty_slots'].tolist(),
            optical_assignment_entropy=result['optical_regions']['entropy_mean'].detach().tolist(),sar_assignment_entropy=result['sar_regions']['entropy_mean'].detach().tolist(),
            optical_occupancy=result['optical_regions']['occupancy'].detach().tolist(),sar_occupancy=result['sar_regions']['occupancy'].detach().tolist(),
            no_frozen_feature_or_logit_gradient=True,interpretation='synthetic gradient/interface reachability only, not model learning or effectiveness')
    files=['sdgm/structure_region_routing.py','sdgm/region_routing_config.py','sdgm/matching_foundation.py',
        'tests/test_structure_region_routing.py','scripts/audit_structure_region_routing.py',args.config]
    out.mkdir(parents=True)
    save_json(out/'numerical_review.json',dict(passed=True,stage='awaiting_user_code_review',training_started=False,
        optimizer_steps=0,parameter_updates=0,real_dataset_read=False,validation_or_test_evaluated=False,
        new_model_checkpoint_written=False,synthetic_seed=cfg['audit_seed'],variants=checks,
        source_sha256={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}))
    save_json(out/'review_config.json',cfg)
    print('Synthetic forward/backward verified; zero optimizer steps, no training or model checkpoint',flush=True)


if __name__=='__main__':main()
