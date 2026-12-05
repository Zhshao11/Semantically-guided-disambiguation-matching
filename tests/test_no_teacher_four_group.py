"""Targeted scratch wiring tests. No optimizer, old/teacher weights or images."""
import copy
import io
import json
from pathlib import Path
import pytest
import torch
from sdgm.no_teacher_mechanism_scratch import NoTeacherMechanismScratch
from sdgm.candidate_mechanisms import review_candidates,review_candidates_scratch
from sdgm.four_branch_smoke_audit import object_digest


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    threads=torch.get_num_threads();torch.set_num_threads(1)
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',lambda *a,**k:pytest.fail('No optimizer in wiring tests'))
    with torch.random.fork_rng(devices=[]):yield
    torch.set_num_threads(threads)


def cfg(tag):return json.loads(Path(f'artifacts/no_teacher_four_group_20261205/{tag}.json').read_text())


def batch():
    g=torch.Generator().manual_seed(20261205)
    return dict(image0=torch.rand(1,1,256,256,generator=g),image1=torch.rand(1,1,256,256,generator=g),
        valid0=torch.ones(1,256,256,dtype=torch.bool),valid1=torch.ones(1,256,256,dtype=torch.bool),
        A=torch.eye(3)[:2][None],pair_names=['synthetic/p'])


def test_paired_initial_tensors_equal_and_independent_storage_public_rng():
    rng=torch.get_rng_state().clone();models=[NoTeacherMechanismScratch(cfg(t)) for t in ['B0','B1','B2','B3']]
    assert torch.equal(rng,torch.get_rng_state())
    a=models[0].common_state()
    for model in models[1:]:
        assert set(a)==set(model.common_state())
        for n,v in model.common_state().items():
            assert torch.equal(a[n],v) and a[n].data_ptr()!=v.data_ptr()
    assert all(not any('teacher' in n or 'semantic' in n for n,p in m.named_parameters()) for m in models)


@pytest.mark.parametrize('tag',['B0','B1','B2','B3'])
def test_direct_localization_and_complete_loss_gradients_roundtrip(tag):
    model=NoTeacherMechanismScratch(cfg(tag));b=batch();state=object_digest(model.state_dict())
    item=model.assemble(b)
    from sdgm.coarse import supervision_geometry
    gt=torch.eye(3)[None]
    geo=supervision_geometry(gt,model.structure.source_pixel_xy,model.structure.target_pixel_xy,8.,(256,256),item['source_support'],item['target_support'])
    local,log=model.direct_locator_loss(item,geo,0);local.backward()
    assert sum(float(p.grad.norm()) for p in model.locator.parameters() if p.grad is not None)>0
    assert log['policy'].startswith('pre-review')
    model.zero_grad(set_to_none=True)
    total,detail,item=model.loss(b,0);total.backward()
    for group in model.groups().values():
        assert any(p.grad is not None and p.grad.norm()>0 for p in group.parameters())
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in group.parameters())
    assert detail['method_components']['distillation']==0 and detail['teacher'] is False
    assert object_digest(model.state_dict())==state
    f=io.BytesIO();torch.save(model.state_dict(),f);f.seek(0)
    reloaded=NoTeacherMechanismScratch(cfg(tag));reloaded.load_state_dict(torch.load(f,weights_only=True))
    assert object_digest(reloaded.state_dict())==state


def test_B3_method_only_no_locator_or_input_grad_but_scoring_live():
    m=NoTeacherMechanismScratch(cfg('B3'));b=batch();b['image0'].requires_grad_();b['image1'].requires_grad_()
    item=m.assemble(b);before=object_digest(m.locator.state_dict());modes=[x.training for x in m.locator.modules()]
    pflags=[p.requires_grad for p in m.locator.parameters()];rng=torch.get_rng_state().clone()
    item=m.method(item)
    out=item['output'];objective=torch.where(torch.isfinite(out['final_logits']),out['final_logits'],0.).sum()
    objective.backward()
    assert all(p.grad is None for p in m.locator.parameters())
    assert b['image0'].grad is None and b['image1'].grad is None
    assert any(p.grad is not None and p.grad.norm()>0 for p in m.generator.score.parameters())
    assert any(p.grad is not None and p.grad.norm()>0 for p in m.generator.correction.parameters())
    assert all(not v.requires_grad for v in [item['local']['evidence'],item['active']['candidate_xy']])
    assert before==object_digest(m.locator.state_dict()) and modes==[x.training for x in m.locator.modules()]
    assert pflags==[p.requires_grad for p in m.locator.parameters()] and torch.equal(rng,torch.get_rng_state())


def test_direct_locator_supervision_does_not_read_review_or_winner():
    m=NoTeacherMechanismScratch(cfg('B3'));b=batch();i=m.assemble(b)
    from sdgm.coarse import supervision_geometry
    geo=supervision_geometry(torch.eye(3)[None],m.structure.source_pixel_xy,m.structure.target_pixel_xy,8.,(256,256),i['source_support'],i['target_support'])
    a,la=m.direct_locator_loss(i,geo,0)
    i['active']=dict(candidate_valid=torch.zeros(1,144,4,dtype=torch.bool));i['output']=dict(selected_valid=torch.zeros(1,1,144,dtype=torch.bool))
    b,lb=m.direct_locator_loss(i,geo,0)
    torch.testing.assert_close(a,b,atol=0,rtol=0);assert la==lb


def test_old_frozen_guard_and_scratch_mode_exception_restore(monkeypatch):
    m=NoTeacherMechanismScratch(cfg('B3'));i=m.assemble(batch())
    with pytest.raises(ValueError,match='frozen/eval'):
        review_candidates(m.locator,i['maps'],i['raw'],i['source_support'],i['target_support'],48)
    m.locator.residual.eval();modes=[x.training for x in m.locator.modules()];flags=[p.requires_grad for p in m.locator.parameters()]
    def boom(*a,**k):raise RuntimeError('probe failure')
    monkeypatch.setattr(m.locator,'forward',boom)
    rng=torch.get_rng_state().clone()
    with pytest.raises(RuntimeError,match='probe failure'):
        review_candidates_scratch(m.locator,i['maps'],i['raw'],i['source_support'],i['target_support'],48)
    assert modes==[x.training for x in m.locator.modules()] and flags==[p.requires_grad for p in m.locator.parameters()]
    assert torch.equal(rng,torch.get_rng_state())


def test_review_eval_prevents_BN_updates_restores_mixed_modes_and_rng(monkeypatch):
    m=NoTeacherMechanismScratch(cfg('B3'));i=m.assemble(batch())
    m.locator.probe=torch.nn.Sequential(torch.nn.BatchNorm2d(32),torch.nn.Dropout(.5))
    m.locator.probe[1].eval()
    original=m.locator.forward
    def observed(maps,*a,**k):
        m.locator.probe(maps['sar4'])
        torch.rand(3)  # Deliberately stochastic probe: public RNG must be restored.
        return original(maps,*a,**k)
    monkeypatch.setattr(m.locator,'forward',observed)
    before=object_digest(m.locator.state_dict());modes=[n.training for n in m.locator.modules()];rng=torch.get_rng_state().clone()
    review_candidates_scratch(m.locator,i['maps'],i['raw'],i['source_support'],i['target_support'],48)
    assert before==object_digest(m.locator.state_dict()) and modes==[n.training for n in m.locator.modules()]
    assert torch.equal(rng,torch.get_rng_state())


def test_full_resume_snapshot_roundtrip_at_saved_window_boundary():
    from scripts.run_no_teacher_four_group import checkpoint,restore
    from sdgm.module_protocol import ParentStream
    from sdgm.module_lifecycle import AccumulationLedger,SelectionState,REQUIRED_RESUME
    class StateHolder:
        def __init__(self):self.state={'constant':1}
        def state_dict(self):return copy.deepcopy(self.state)
        def load_state_dict(self,s):self.state=copy.deepcopy(s)
    m=NoTeacherMechanismScratch(cfg('B0'));opt,sched=StateHolder(),StateHolder()
    parent=[dict(pair_id=f'p{i}') for i in range(8)];ids={'p0','p2','p4','p6'}
    stream=ParentStream(parent,ids);stream.next_microbatch(4)
    ledger=AccumulationLedger();ledger.observe(2,True);ledger.observe(2,True)
    selection=SelectionState();identity={'same_run':'synthetic'}
    saved=checkpoint(m,opt,sched,stream,ledger,selection,identity,{i:1 for i in ids},1,{})
    assert REQUIRED_RESUME<=set(saved) and saved['accumulation_position']==0
    expected=object_digest(m.state_dict());torch.rand(7)
    restored=NoTeacherMechanismScratch(cfg('B0'));other=ParentStream(parent,ids);other_ledger=AccumulationLedger()
    restore(saved,restored,opt,sched,other,other_ledger,selection,identity)
    assert expected==object_digest(restored.state_dict()) and stream.state_dict()==other.state_dict()
    assert vars(ledger)==vars(other_ledger) and torch.equal(torch.get_rng_state(),saved['rng_torch_cpu'])
