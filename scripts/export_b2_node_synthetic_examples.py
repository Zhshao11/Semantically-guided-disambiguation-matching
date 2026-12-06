"""Export small synthetic examples in the existing trace schema. No real inputs."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from sdgm.candidate_mechanisms import MechanismAffine
from sdgm.b2_node_interventions import b2_forward,joint_support_observation,acceptance_competition,refine_selected_coordinates
from sdgm.b2_node_checkpoints import b2_checkpoints,offline_label_flows
from sdgm.four_branch_smoke_audit import object_digest
from sdgm.local_refinement import LocalEvidenceRefiner


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--code-version',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    def forbidden(*args,**kwargs):raise PermissionError('No optimizer or real image reads')
    torch.optim.Optimizer.__init__=forbidden
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)) and str(args[0]).lower().endswith(('.png','.jpg','.jpeg','.tif','.tiff','.pt','.pth')):forbidden()
    sys.addaudithook(guard)
    c=json.loads(Path('artifacts/no_teacher_four_group_20261205/B2.json').read_text())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026120601)
        axis=torch.tensor([40.,80.,120.,160.]);yy,xx=torch.meshgrid(axis,axis,indexing='ij')
        src=torch.stack([xx,yy],-1).reshape(1,16,2)
        target=src[:,:,None]+torch.tensor([[12.,10.],[-10.,20.],[18.,-9.],[2.,3.]])
        features=F.normalize(torch.randn(1,16,128),dim=-1)
        inp=dict(source_xy=src,candidate_xy=target,candidate_logits=torch.randn(1,16,4),source_features=features,
            candidate_features=F.normalize(torch.randn(1,16,4,128),dim=-1),source_valid=torch.ones(1,16,dtype=torch.bool),
            candidate_valid=torch.ones(1,16,4,dtype=torch.bool),source_image_hw=(256,256),target_image_hw=(256,256))
        m=MechanismAffine(c['generator'],c['mechanism']).eval()
        meta=dict(sample_ids=['synthetic_review_example'],source_ids=[[f's{i}' for i in range(16)]],
            candidate_ids=[[[f's{i}-candidate{j}' for j in range(4)] for i in range(16)]])
        before=object_digest(m.state_dict());rng=torch.get_rng_state().clone()
        config_root=Path('artifacts/b2_node_interventions_review_20261206')
        ref=json.loads((config_root/'b2_reference.json').read_text());feedback=json.loads((config_root/'b2_feedback_scale.json').read_text())
        for name,cfg in [('reference',ref),('feedback1',feedback),('feedback0',dict(feedback,feedback_scale=0.))]:
            output=b2_forward(m,inp,cfg,capture_nodes=True)
            obs=joint_support_observation(m,inp,output,weight_source='b2_existing_last_relation')
            acceptance=acceptance_competition(output,inp,torch.zeros_like(output['selected_weight']),synthetic_only=True)
            trace=b2_checkpoints(cfg,output,inp,meta,code_version=a.code_version,
                checkpoint_source=dict(scope='synthetic_random_model; real B2 source metadata in config not loaded'),
                support=obs,acceptance=acceptance,enabled=True)
            # Example includes clearly separate GT annotation; no labels in inference.
            offline=offline_label_flows(trace,[[1.,0.,2.],[0.,1.,3.]])
            (out/f'{name}.json').write_text(json.dumps(dict(trace=trace,offline_diagnostic=offline),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        output=b2_forward(m,inp,ref,capture_nodes=True)
        obs=joint_support_observation(m,inp,output,weight_source='b2_existing_last_relation')
        acceptance=acceptance_competition(output,inp,torch.zeros_like(output['selected_weight']),synthetic_only=True)
        support_cfg=json.loads((config_root/'b2_support_accept.json').read_text())
        support_trace=b2_checkpoints(support_cfg,output,inp,meta,code_version=a.code_version,
            checkpoint_source=dict(scope='synthetic_random_only; pending production mapping'),support=obs,acceptance=acceptance,enabled=True)
        (out/'support_interface.json').write_text(json.dumps(support_trace,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        with torch.random.fork_rng(devices=[]):
            loc=LocalEvidenceRefiner(c['foundation']['refiner'])
        loc_before=object_digest(loc.state_dict())
        maps={side+str(scale):torch.ones(1,32,256//scale,256//scale) for side in ['optical','sar'] for scale in [4,2]}
        choice=output['selected_candidate'][0,0].clamp_min(0)
        original=inp['candidate_xy'][0,torch.arange(16),choice][None]
        support_mask=torch.ones(1,1,256,256,dtype=torch.bool)
        refined=refine_selected_coordinates(loc,maps,src,original,output['selected_valid'][:,0],support_mask,support_mask,
            chunk=3,enabled=True,coordinate_origin='selected_raw_candidate',synthetic_only=True)
        refine_cfg=json.loads((config_root/'b2_postselect_refine.json').read_text())
        refine_trace=b2_checkpoints(refine_cfg,output,inp,meta,code_version=a.code_version,
            checkpoint_source=dict(scope='synthetic_random_only; real placement blocked'),refinement=refined,enabled=True)
        (out/'refine_interface.json').write_text(json.dumps(refine_trace,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        max_zero=float((refined['target_xy']-original).abs().max())
        assert max_zero<=1e-5 and object_digest(loc.state_dict())==loc_before
        assert object_digest(m.state_dict())==before and torch.equal(rng,torch.get_rng_state())
        (out/'audit.json').write_text(json.dumps(dict(passed=True,examples=5,model_state_unchanged=True,public_RNG_unchanged=True,
            symmetric_feature_locator_zero_displacement_max_abs_px=max_zero,fixed_tolerance_px=1e-5,
            reference_and_feedback0_1_tolerance=0.,frozen_locator_state_unchanged=True,
            real_images=False,real_weights=False,optimizer=False,updates=0,downstream_nodes='not_executed; null status fields'),indent=2)+'\n')
    print('5 synthetic trace examples saved; no images, weights, optimizer or update')


if __name__=='__main__':main()
