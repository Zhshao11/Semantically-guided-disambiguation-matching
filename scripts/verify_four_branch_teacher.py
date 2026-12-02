"""Real pinned DINO weights + synthetic inputs; forward/backward, ZERO updates.

This is connectivity/identity acceptance, not a real-data performance test.
No dataset, validation split, optimizer, or checkpoint selection is involved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import torch

from sdgm.coarse import StructuralRetriever, sample_support
from sdgm.context_descriptors import ContextDescriptorHead, orthogonal_projection
from sdgm.deferred_refinement import SharedTwoScaleLocator
from sdgm.four_branch_entry import FrozenFourBranchMatching
from sdgm.four_branch_evaluation import evaluate_four_branches
from sdgm.four_branch_geometry import control_grid, project
from sdgm.four_branch_loss import four_branch_loss
from sdgm.local_refinement import LocalEvidenceRefiner


def digest(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/four_branch_affine.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if config['training_authorized'] or not config['semantics']['enabled']:
        raise RuntimeError('Requires training disabled and real semantics enabled')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Choose a fresh acceptance output directory')
    torch.set_num_threads(1)
    torch.manual_seed(2026120302)
    calls = dict(optimizer_construction=0, teacher_forward=0, refinement=0, backend_or_competition=0)
    original_optimizer = torch.optim.Optimizer.__init__
    def forbidden_optimizer(*a, **kw):
        calls['optimizer_construction'] += 1
        raise RuntimeError('Optimizer forbidden in teacher acceptance')
    torch.optim.Optimizer.__init__ = forbidden_optimizer
    replaced = []
    try:
        foundation = json.loads(Path('configs/matching_foundation.json').read_text())
        locator_config = json.loads(Path('configs/deferred_refinement_review.json').read_text())
        model = StructuralRetriever(image_hw=(256,256), source_grid_hw=(4,4))
        context = ContextDescriptorHead()
        legacy_locator = LocalEvidenceRefiner(foundation['refiner'])
        locator = SharedTwoScaleLocator(legacy_locator, locator_config)
        wrapper = FrozenFourBranchMatching(model, context, locator, orthogonal_projection(1), foundation, config)
        wrapper.train()
        def teacher_hook(*a):
            calls['teacher_forward'] += 1
        handle = wrapper.semantics.teacher.register_forward_hook(teacher_hook)
        def forbidden(kind):
            def fail(*a, **kw):
                calls[kind] += 1
                raise RuntimeError('Forbidden '+kind+' call in teacher acceptance')
            return fail
        import sdgm.four_branch_entry as entry
        import sdgm.matching_foundation as original
        for owner, name, kind in [(locator,'project','refinement'),(locator,'refine_stage','refinement'),
                                  (locator,'finish','refinement'),(entry,'run_matching','backend_or_competition'),
                                  (original,'robust_affine','backend_or_competition'),
                                  (original,'choose_after_refinement','backend_or_competition'),
                                  (original,'diverse_hypotheses','backend_or_competition')]:
            replaced.append((owner,name,getattr(owner,name)))
            setattr(owner,name,forbidden(kind))
        groups = dict(frozen_structure=model, frozen_context=context, frozen_locator128_256=locator,
                      frozen_real_dino=wrapper.semantics.teacher, new_sar_adapter=wrapper.semantics.sar_adapter,
                      new_generator=wrapper.generator)
        before = {name:digest(module.state_dict()) for name,module in groups.items()}
        optical = (torch.rand(1,1,256,256)*2-1).requires_grad_(True)
        sar = optical.detach().clone().requires_grad_(True)
        source_support = torch.ones(1,1,256,256,dtype=torch.bool)
        target_support = source_support.clone()
        source_support[:,:,:16,:16] = False
        target_support[:,:,-16:,-16:] = False
        result = wrapper(optical,sar,source_support,target_support,method='A',sample_ids=['synthetic-real-teacher-acceptance'])
        fields = result['semantic_fields']
        assert fields['metadata']['synthetic_teacher'] is False
        assert not fields['optical']['feature'].requires_grad
        assert tuple(fields['optical']['feature'].shape) == (1,384,18,18)
        assert tuple(fields['sar']['feature'].shape) == (1,384,32,32)
        gt = torch.eye(3)[:2][None]
        controls = control_grid((256,256),result['inputs']['source_xy'],config['module']['control_grid'])
        # Caller explicitly constructs the fixed public control-domain protocol.
        truth_controls = project(gt[:,None],controls)[:,0]
        control_valid = sample_support(source_support,controls,(256,256)) & sample_support(target_support,truth_controls,(256,256))
        truth_queries = project(gt[:,None],result['inputs']['source_xy'])[:,0]
        query_supervised = result['inputs']['source_valid'] & sample_support(target_support,truth_queries,(256,256))
        # Synthetic images share pixel layout: this is a synthetic trust fixture,
        # never a claim about physical optical/SAR visibility.
        trusted = query_supervised.clone()
        total, detail = four_branch_loss(result,result['inputs'],gt,query_supervised,controls,control_valid,
                                        config['loss'],semantic_fields=fields,trusted_correspondence=trusted)
        assert detail['distillation_log']['samples'] > 0
        total.backward()
        after = {name:digest(module.state_dict()) for name,module in groups.items()}
        assert before == after, 'Parameter/buffer update during acceptance'
        gradient = {}
        for name,module in groups.items():
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            assert all(torch.isfinite(g).all() for g in grads)
            norm = sum(float(g.double().square().sum()) for g in grads)**.5
            gradient[name] = dict(parameters_with_gradient=len(grads),norm=norm)
            if name.startswith('frozen_'):
                assert not module.training and not grads
                assert all(not p.requires_grad for p in module.parameters())
            else:
                assert norm > 0, name+' has no expected gradient'
        assert optical.grad is None and sar.grad is None
        assert calls == dict(optimizer_construction=0, teacher_forward=1, refinement=0, backend_or_competition=0)
        evaluation = evaluate_four_branches(result,result['inputs'],gt,controls,control_valid,query_supervised,config['evaluation'])
        receipt = dict(status='passed', mode='REAL official DINOv2 ViT-S/14 weights; SYNTHETIC images; connectivity only',
            git_revision_at_execution=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [*sorted(Path('sdgm').glob('four_branch_*.py')),Path(args.config),Path(__file__)]},
            teacher_identity=wrapper.semantics.teacher.identity, calls=calls, optimizer_updates=0,
            real_training=False, validation_access=False,
            original_structure_and_locator_weights='random initialized fixtures, frozen; not production checkpoints',
            state_sha256_before=before,state_sha256_after=after,state_unchanged=True,
            gradients=gradient, input_gradients_absent=True, optical_teacher_shape=list(fields['optical']['feature'].shape),
            sar_adapter_shape=list(fields['sar']['feature'].shape),
            losses={name:float(detail[name].detach()) for name in ['distillation','auxiliary','initial_selection','final_selection','geometry']},
            distillation_log=detail['distillation_log'], caller_protocol=dict(control_grid=[17,17],
                valid_controls=int(control_valid.sum()),total_controls=controls.shape[1],
                definition='source native support AND GT-mapped target native support; same mask for all four branches'),
            limitations=['No real optical/SAR data or production structural checkpoint tested',
                         'Teacher forward is frozen/no_grad by design; backward must reach SAR adapter and new generator only',
                         'Synthetic trusted mask is not evidence of real cross-modal visibility'])
        output.mkdir(parents=True)
        (output/'teacher_acceptance.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        (output/'evaluation_format.json').write_text(json.dumps(evaluation,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(status='passed',output=str(output),calls=calls,optimizer_updates=0,
                              distillation_samples=detail['distillation_log']['samples'],gradients=gradient),ensure_ascii=False))
        handle.remove()
    finally:
        for owner,name,value in reversed(replaced):
            setattr(owner,name,value)
        torch.optim.Optimizer.__init__ = original_optimizer


if __name__ == '__main__':
    main()
