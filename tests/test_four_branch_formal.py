"""Formal harness contracts; no optimizer updates and no real image reads."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sdgm.four_branch_formal_data import FullSampler,FullSplit,read_splits
from sdgm.os_family_data import OSFamilyDataset
from scripts.train_four_branch_formal import affine_errors,baseline_bank
from sdgm.deferred_contracts import CandidateBank
from sdgm.deferred_geometry import coverage_domain,uniform_hypothesis_pool

ROOT=Path(__file__).resolve().parents[1]


def test_full_sampler_no_replacement_and_exact_restore_across_epoch():
    s=FullSampler(7,2,19);seen=[]
    for _ in range(4):
        epoch,ids=s.next();assert epoch==1;seen+=ids
    assert sorted(seen)==list(range(7))
    state=copy.deepcopy(s.state_dict());restored=FullSampler(7,2,987);restored.load_state_dict(state)
    for _ in range(12):assert s.next()==restored.next()


def test_lazy_reader_reuses_original_preprocessing(monkeypatch):
    parent=json.loads((ROOT/'configs/os_family_baseline.json').read_text())
    records=[dict(sample_id='synthetic',family_id='f',split='train')]
    arrays=np.arange(2*256*256,dtype=np.uint8).reshape(1,2,256,256)
    calls=[]
    def load(row):calls.append(row['sample_id']);return arrays[0].copy()
    monkeypatch.setattr('sdgm.four_branch_formal_data._load_native',load)
    lazy=FullSplit(records,parent,'train',True);assert not calls
    original=OSFamilyDataset.__new__(OSFamilyDataset)
    original.records=copy.deepcopy(records);original.config=parent;original.split='train';original.training=True;original.arrays=arrays
    for epoch in [1,2]:
        lazy.set_epoch(epoch);original.set_epoch(epoch)
        assert lazy.transform_record(0)==original.transform_record(0)
        for key,value in original[0].items():
            actual=lazy[0][key]
            if isinstance(value,torch.Tensor):assert torch.equal(value,actual)
            else:assert value==actual
    with pytest.raises(AssertionError):FullSplit(records,parent,'val',True)


def test_train_development_reader_ignores_sealed_receipt_entries(tmp_path):
    receipt={'frozen_files':{'native256_test.jsonl':'not-opened'}};cfg={}
    for split,label in [('train','train'),('val','development')]:
        row=dict(sample_id=split,family_id=split,joint_pixel_sha256=split,split=split,native_size=256,optical_path=split+'o',sar_path=split+'s')
        path=tmp_path/('native256_'+split+'.jsonl');path.write_text(json.dumps(row)+'\n')
        digest=hashlib.sha256(path.read_bytes()).hexdigest();receipt['frozen_files'][path.name]=digest
        cfg.update({label+'_manifest_sha256':digest,label+'_pairs':1,label+'_families':1})
    (tmp_path/'freeze_receipt.json').write_text(json.dumps(receipt))
    splits,audit=read_splits(tmp_path,cfg)
    assert set(splits)=={'train','val'} and not any(audit['overlaps'].values())
    assert not (tmp_path/'native256_test.jsonl').exists()


def test_baseline_adapter_exact_original_pool_without_new_ranking():
    y,x=torch.meshgrid(torch.tensor([35.5,123.5,211.5]),torch.tensor([35.5,123.5,211.5]),indexing='ij')
    source=torch.stack([x,y],-1).reshape(1,9,2)
    offsets=torch.tensor([[0.,0.],[8.,0.],[0.,8.],[8.,8.]])
    xy=source[:,:,None]+offsets
    inputs=dict(source_xy=source,source_valid=torch.ones(1,9,dtype=torch.bool),candidate_xy=xy,
        candidate_logits=torch.zeros(1,9,4),candidate_valid=torch.ones(1,9,4,dtype=torch.bool))
    cfg=json.loads((ROOT/'configs/deferred_refinement_review.json').read_text())
    nums=json.loads((ROOT/'configs/candidate_relation_disambiguation.json').read_text())['hypotheses']
    support=torch.ones(1,1,256,256,dtype=torch.bool)
    actual=baseline_bank(inputs,support,cfg,['synthetic'])
    ids=((xy[...,1]-3.5)/8).long()*32+((xy[...,0]-3.5)/8).long()
    expected=CandidateBank(source,inputs['source_valid'],xy,inputs['candidate_logits'],inputs['candidate_valid'],ids,
        (256,256),(256,256),coverage_domain(support,cfg['coverage_grid']),('synthetic',))
    a=uniform_hypothesis_pool(actual,cfg,nums,cfg['sampling_context']);b=uniform_hypothesis_pool(expected,cfg,nums,cfg['sampling_context'])
    assert torch.equal(a.hypothesis_affine_coarse,b.hypothesis_affine_coarse)
    assert torch.equal(a.hypothesis_id,b.hypothesis_id) and a.diagnostics==b.diagnostics


def test_affine_metric_invalid_nonfinite_and_missing_domain_are_unavailable():
    m=torch.eye(3)[:2].expand(3,4,2,3).clone();v=torch.ones(3,4,dtype=torch.bool)
    m[0,0,0,2]=2.;m[0,1,0,0]=float('nan');v[0,2]=False
    controls=torch.tensor([[[1.,1.],[20.,20.]]]).expand(3,-1,-1)
    mask=torch.ones(3,2,dtype=torch.bool);mask[2]=False
    result=affine_errors(m,v,controls,mask,torch.eye(3).expand(3,3,3))
    assert result[0]==[2.,None,None,0.] and result[2]==[None]*4
    assert result[1]==[0.]*4


def test_nonfinite_json_is_explicitly_counted_not_silently_dropped():
    from scripts.train_four_branch_formal import finite_json
    fields=[]
    value=finite_json({'errors':[0.,float('inf'),float('nan')]},nonfinite=fields)
    assert value=={'errors':[0.,None,None]} and fields==['.errors[1]','.errors[2]']
    json.dumps(value,allow_nan=False)


def test_checkpoint_serialization_audits_sampler_optimizer_schedule_and_rng(tmp_path):
    from scripts.train_four_branch_formal import verified_save
    state=dict(model={'x':torch.tensor([1.])},optimizer={'state':{}},scheduler={'last_epoch':0},
        sampler=FullSampler(7,2,1).state_dict(),rng={'torch':torch.get_rng_state()},progress={'actual_updates':0})
    verified_save(tmp_path/'initial.pt',state)
    audit=json.loads((tmp_path/'checkpoint_audit.jsonl').read_text())
    assert audit['serialization_exact'] and audit['continuation_replay_updates']==0
